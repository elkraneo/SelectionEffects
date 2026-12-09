//
//  SelectionScratch.swift
//  SelectionEffects
//
//  Reusable GPU scratch textures, parameter buffers, and Metal 4 argument tables
//  kept across frames so steady-state encoding performs zero GPU allocations.
//

import Foundation
import Metal

/// Reusable per-frame GPU resources for `SelectionCompositor`.
///
/// Each pooled entry owns private intermediate textures sized to the mask
/// (`rg16Uint` edge map and, when needed for wide outlines, `rgba16Uint`
/// horizontal separable scratch) plus a shared parameter buffer.
///
/// Reusing one `SelectionScratch` per view (or sharing one across views) avoids
/// per-frame texture and buffer allocations, even across triple buffering or
/// alternating resolutions (for example, reduced interactive resolution vs
/// full settled resolution).
///
/// Thread-safe: calls may come from any thread or render queue.
@available(iOS 15.0, macOS 12.0, tvOS 26.0, visionOS 1.0, *)
public final class SelectionScratch: @unchecked Sendable {

	final class Frame: @unchecked Sendable {
		let maskWidth: Int
		let maskHeight: Int
		let edge: any MTLTexture
		var separableH: (any MTLTexture)?
		var parameters: any MTLBuffer

		#if os(macOS) || os(iOS)
		var metal4Storage: AnyObject?
		#endif

		init(
			maskWidth: Int,
			maskHeight: Int,
			edge: any MTLTexture,
			separableH: (any MTLTexture)?,
			parameters: any MTLBuffer
		) {
			self.maskWidth = maskWidth
			self.maskHeight = maskHeight
			self.edge = edge
			self.separableH = separableH
			self.parameters = parameters
		}
	}

	/// The Metal device this scratch pool allocates on.
	public let device: any MTLDevice

	private let lock = NSLock()
	private var frames: [Frame] = []
	private var unretainedCursor = 0
	private let maxKept = 4
	private var _allocations = 0
	private var _reuses = 0

	/// Number of frame entries allocated vs reused from the pool (for diagnostics).
	public var statistics: (allocations: Int, reuses: Int) {
		lock.withLock { (_allocations, _reuses) }
	}

	public init(device: any MTLDevice) {
		self.device = device
	}

	/// Releases all cached scratch textures and buffers (for example, on view
	/// detach or under memory pressure). Entries still in flight on the GPU are
	/// kept alive by their command buffer/lease until execution completes.
	public func discard() {
		lock.withLock {
			frames.removeAll()
			unretainedCursor = 0
		}
	}

	func acquireFrame(
		maskWidth: Int,
		maskHeight: Int,
		needsSeparableH: Bool,
		parameterLength: Int,
		unretainedCycle: Bool = false
	) throws -> Frame {
		try lock.withLock {
			if unretainedCycle {
				let matching = frames.indices.filter {
					frames[$0].maskWidth == maskWidth && frames[$0].maskHeight == maskHeight
				}
				if matching.count >= 3 {
					let index = matching[unretainedCursor % matching.count]
					unretainedCursor += 1
					let frame = frames[index]
					try ensureCapabilities(
						frame: frame,
						needsSeparableH: needsSeparableH,
						parameterLength: parameterLength
					)
					_reuses += 1
					return frame
				}
			} else {
				for index in frames.indices.reversed()
					where frames[index].maskWidth == maskWidth && frames[index].maskHeight == maskHeight
				{
					if isKnownUniquelyReferenced(&frames[index]) {
						let frame = frames.remove(at: index)
						try ensureCapabilities(
							frame: frame,
							needsSeparableH: needsSeparableH,
							parameterLength: parameterLength
						)
						frames.append(frame)
						_reuses += 1
						return frame
					}
				}
			}

			let edge = try makePrivateTexture(
				pixelFormat: .rg16Uint,
				width: maskWidth,
				height: maskHeight,
				label: "SelectionEffects edge"
			)
			let separableH: (any MTLTexture)? = needsSeparableH
				? try makePrivateTexture(
					pixelFormat: .rgba16Uint,
					width: maskWidth,
					height: maskHeight,
					label: "SelectionEffects separableH"
				)
				: nil
			let bufferLength = max(parameterLength, 4096)
			guard let parameters = device.makeBuffer(length: bufferLength, options: .storageModeShared) else {
				throw SelectionCompositor.CompositorError.textureAllocationFailed
			}
			parameters.label = "SelectionEffects parameters"

			let frame = Frame(
				maskWidth: maskWidth,
				maskHeight: maskHeight,
				edge: edge,
				separableH: separableH,
				parameters: parameters
			)
			frames.append(frame)
			if frames.count > maxKept {
				frames.removeFirst(frames.count - maxKept)
			}
			_allocations += 1
			return frame
		}
	}

	private func ensureCapabilities(
		frame: Frame,
		needsSeparableH: Bool,
		parameterLength: Int
	) throws {
		if needsSeparableH && frame.separableH == nil {
			frame.separableH = try makePrivateTexture(
				pixelFormat: .rgba16Uint,
				width: frame.maskWidth,
				height: frame.maskHeight,
				label: "SelectionEffects separableH"
			)
			#if os(macOS) || os(iOS)
			frame.metal4Storage = nil
			#endif
		}
		if frame.parameters.length < parameterLength {
			guard let resized = device.makeBuffer(length: parameterLength, options: .storageModeShared) else {
				throw SelectionCompositor.CompositorError.textureAllocationFailed
			}
			resized.label = "SelectionEffects parameters"
			frame.parameters = resized
		}
	}

	private func makePrivateTexture(
		pixelFormat: MTLPixelFormat,
		width: Int,
		height: Int,
		label: String
	) throws -> any MTLTexture {
		let desc = MTLTextureDescriptor.texture2DDescriptor(
			pixelFormat: pixelFormat,
			width: width,
			height: height,
			mipmapped: false
		)
		desc.usage = [.shaderRead, .shaderWrite]
		desc.storageMode = .private
		guard let texture = device.makeTexture(descriptor: desc) else {
			throw SelectionCompositor.CompositorError.textureAllocationFailed
		}
		texture.label = label
		return texture
	}
}
