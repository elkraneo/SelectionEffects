//
//  SelectionCompositor050Tests.swift
//  SelectionEffects
//
//  Tests for 0.5.0 features:
//   - Per-object ID boundary seams (full-res r16Uint/r32Uint, half-res overlay, merged same-ID)
//   - Dashed occluded outlines & animated visible marching-ants outlines
//   - Extended-sRGB / Display P3 preservation in SelectionCompositor.srgbComponents(of:)
//

import CoreGraphics
import Foundation
import Metal
import Testing
import simd

@testable import SelectionEffects

private let device050 = MTLCreateSystemDefaultDevice()
private let hasMetal050 = device050 != nil

private final class Harness050 {
	let device: any MTLDevice
	let queue: any MTLCommandQueue
	let compositor: SelectionCompositor
	let scratch: SelectionScratch

	init() throws {
		device = try #require(device050)
		queue = try #require(device.makeCommandQueue())
		compositor = try SelectionCompositor(device: device)
		scratch = SelectionScratch(device: device)
	}

	func makeTexture(width: Int, height: Int, format: MTLPixelFormat, usage: MTLTextureUsage) throws -> any MTLTexture {
		let desc = MTLTextureDescriptor.texture2DDescriptor(
			pixelFormat: format,
			width: width,
			height: height,
			mipmapped: false
		)
		desc.usage = usage
		desc.storageMode = .private
		return try #require(device.makeTexture(descriptor: desc))
	}

	func upload<T>(_ values: [T], to texture: any MTLTexture) throws {
		let rowBytes = MemoryLayout<T>.stride * texture.width
		let buffer = try values.withUnsafeBytes {
			try #require(device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared))
		}
		let cb = try #require(queue.makeCommandBuffer())
		let blit = try #require(cb.makeBlitCommandEncoder())
		blit.copy(
			from: buffer, sourceOffset: 0, sourceBytesPerRow: rowBytes,
			sourceBytesPerImage: rowBytes * texture.height,
			sourceSize: MTLSize(width: texture.width, height: texture.height, depth: 1),
			to: texture, destinationSlice: 0, destinationLevel: 0,
			destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
		)
		blit.endEncoding()
		cb.commit()
		cb.waitUntilCompleted()
		#expect(cb.status == .completed)
	}

	func readPixels<T>(_ texture: any MTLTexture, as type: T.Type, after cb: any MTLCommandBuffer) throws -> [T] {
		let count = texture.width * texture.height
		let rowBytes = MemoryLayout<T>.stride * texture.width
		let readback = try #require(device.makeBuffer(length: rowBytes * texture.height, options: .storageModeShared))
		let blit = try #require(cb.makeBlitCommandEncoder())
		blit.copy(
			from: texture, sourceSlice: 0, sourceLevel: 0,
			sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
			sourceSize: MTLSize(width: texture.width, height: texture.height, depth: 1),
			to: readback, destinationOffset: 0,
			destinationBytesPerRow: rowBytes, destinationBytesPerImage: rowBytes * texture.height
		)
		blit.endEncoding()
		cb.commit()
		cb.waitUntilCompleted()
		#expect(cb.status == .completed)
		let ptr = readback.contents().bindMemory(to: T.self, capacity: count)
		return Array(UnsafeBufferPointer(start: ptr, count: count))
	}
}

@Suite("SelectionCompositor 0.5.0", .enabled(if: hasMetal050, "Needs a Metal GPU"))
struct SelectionCompositor050Tests {

	@Test func perObjectIDDrawsSeamBetweenAdjacentSelectedObjectsAndMergesSameID() throws {
		let h = try Harness050()
		let w = 64, ht = 64
		let source = try h.makeTexture(width: w, height: ht, format: .bgra8Unorm, usage: .shaderRead)
		let target = try h.makeTexture(width: w, height: ht, format: .bgra8Unorm, usage: [.shaderRead, .shaderWrite])
		let mask = try h.makeTexture(width: w, height: ht, format: .r8Uint, usage: .shaderRead)
		let idsDistinct = try h.makeTexture(width: w, height: ht, format: .r16Uint, usage: .shaderRead)
		let idsMerged = try h.makeTexture(width: w, height: ht, format: .r16Uint, usage: .shaderRead)

		try h.upload([SIMD4<UInt8>](repeating: [0, 0, 0, 255], count: w * ht), to: source)

		// Two touching squares sharing the same style (1): left [16..<32], right [32..<48], y [16..<48].
		var maskBytes = [UInt8](repeating: 0, count: w * ht)
		var distinct = [UInt16](repeating: 0, count: w * ht)
		var merged = [UInt16](repeating: 0, count: w * ht)
		for y in 16..<48 {
			for x in 16..<48 {
				maskBytes[y * w + x] = 1
				distinct[y * w + x] = x < 32 ? 1 : 2
				merged[y * w + x] = 1
			}
		}
		try h.upload(maskBytes, to: mask)
		try h.upload(distinct, to: idsDistinct)
		try h.upload(merged, to: idsMerged)

		let styles: [SelectionCompositor.Style] = [
			.outline(color: [1, 0, 0, 1], width: 3, antialiased: false)
		]

		// 1) Distinct object IDs -> seam drawn on x=31 and x=32, interior x=24 stays black.
		let cb1 = try #require(h.queue.makeCommandBuffer())
		try h.compositor.encode(
			commandBuffer: cb1,
			source: source,
			target: target,
			mask: mask,
			objectIDs: idsDistinct,
			styles: styles,
			colorEncoding: .srgb,
			scratch: h.scratch
		)
		let outDistinct = try h.readPixels(target, as: SIMD4<UInt8>.self, after: cb1)
		// BGRA8: red is .z
		#expect(outDistinct[32 * w + 31].z == 255)
		#expect(outDistinct[32 * w + 32].z == 255)
		#expect(outDistinct[32 * w + 24].z == 0)
		#expect(outDistinct[32 * w + 40].z == 0)
		// Outer outline still drawn at x=14
		#expect(outDistinct[32 * w + 14].z == 255)

		// 2) Same object ID -> merged silhouette, no interior seam at x=31 or x=32.
		let cb2 = try #require(h.queue.makeCommandBuffer())
		try h.compositor.encode(
			commandBuffer: cb2,
			source: source,
			target: target,
			mask: mask,
			objectIDs: idsMerged,
			styles: styles,
			colorEncoding: .srgb,
			scratch: h.scratch
		)
		let outMerged = try h.readPixels(target, as: SIMD4<UInt8>.self, after: cb2)
		#expect(outMerged[32 * w + 31].z == 0)
		#expect(outMerged[32 * w + 32].z == 0)
		#expect(outMerged[32 * w + 14].z == 255)
	}

	@Test func halfResObjectIDsDrawCleanSeamInEncodeOverlay() throws {
		let h = try Harness050()
		let tw = 64, th = 64
		let mw = 32, mh = 32
		let targetRT = try h.makeTexture(width: tw, height: th, format: .bgra8Unorm, usage: [.renderTarget, .shaderRead])
		let maskHalf = try h.makeTexture(width: mw, height: mh, format: .r8Uint, usage: .shaderRead)
		let idsHalf = try h.makeTexture(width: mw, height: mh, format: .r16Uint, usage: .shaderRead)

		var maskBytes = [UInt8](repeating: 0, count: mw * mh)
		var idVals = [UInt16](repeating: 0, count: mw * mh)
		for y in 8..<24 {
			for x in 8..<24 {
				maskBytes[y * mw + x] = 1
				idVals[y * mw + x] = x < 16 ? 10 : 20
			}
		}
		try h.upload(maskBytes, to: maskHalf)
		try h.upload(idVals, to: idsHalf)

		let rpd = MTLRenderPassDescriptor()
		rpd.colorAttachments[0].texture = targetRT
		rpd.colorAttachments[0].loadAction = .clear
		rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
		rpd.colorAttachments[0].storeAction = .store

		let cb = try #require(h.queue.makeCommandBuffer())
		let overlay = try h.compositor.prepareOverlay(
			commandBuffer: cb,
			targetSize: (tw, th),
			mask: maskHalf,
			objectIDs: idsHalf,
			styles: [.outline(color: [0, 1, 0, 1], width: 4, antialiased: true)],
			colorAttachmentFormat: .bgra8Unorm,
			colorEncoding: .srgb,
			scratch: h.scratch
		)
		let enc = try #require(cb.makeRenderCommandEncoder(descriptor: rpd))
		try h.compositor.encodeOverlay(into: enc, overlay: overlay, colorAttachmentFormat: .bgra8Unorm)
		enc.endEncoding()

		let pixels = try h.readPixels(targetRT, as: SIMD4<UInt8>.self, after: cb)
		// Boundary between mask x=15 and x=16 maps to target x=31 and x=32 -> crisp 2px green seam
		#expect(pixels[32 * tw + 31].y == 255)
		#expect(pixels[32 * tw + 32].y == 255)
		// 2px away from seam inside each object -> black (no bloated 4px seam)
		#expect(pixels[32 * tw + 29].y == 0)
		#expect(pixels[32 * tw + 34].y == 0)
	}

	@Test func objectIDValidationRejectsBadFormatOrSize() throws {
		let h = try Harness050()
		let source = try h.makeTexture(width: 32, height: 32, format: .bgra8Unorm, usage: .shaderRead)
		let target = try h.makeTexture(width: 32, height: 32, format: .bgra8Unorm, usage: [.shaderRead, .shaderWrite])
		let mask = try h.makeTexture(width: 32, height: 32, format: .r8Uint, usage: .shaderRead)
		let badFmt = try h.makeTexture(width: 32, height: 32, format: .rgba8Unorm, usage: .shaderRead)
		let badSize = try h.makeTexture(width: 16, height: 16, format: .r16Uint, usage: .shaderRead)

		let cb = try #require(h.queue.makeCommandBuffer())
		#expect(throws: SelectionCompositor.CompositorError.unsupportedPixelFormat(texture: "objectIDs", format: .rgba8Unorm)) {
			try h.compositor.encode(
				commandBuffer: cb, source: source, target: target, mask: mask,
				objectIDs: badFmt, styles: [.outline(color: [1, 1, 1, 1], width: 2)]
			)
		}
		#expect(throws: SelectionCompositor.CompositorError.sizeMismatch(texture: "objectIDs")) {
			try h.compositor.encode(
				commandBuffer: cb, source: source, target: target, mask: mask,
				objectIDs: badSize, styles: [.outline(color: [1, 1, 1, 1], width: 2)]
			)
		}
	}

	@Test func occludedDashDrawsSolidWhenVisibleAndDashedWhenOccluded() throws {
		let h = try Harness050()
		let w = 64, ht = 64
		let source = try h.makeTexture(width: w, height: ht, format: .bgra8Unorm, usage: .shaderRead)
		let target = try h.makeTexture(width: w, height: ht, format: .bgra8Unorm, usage: [.shaderRead, .shaderWrite])
		let mask = try h.makeTexture(width: w, height: ht, format: .r8Uint, usage: .shaderRead)
		let maskDepth = try h.makeTexture(width: w, height: ht, format: .r32Float, usage: .shaderRead)
		let sceneDepth = try h.makeTexture(width: w, height: ht, format: .r32Float, usage: .shaderRead)

		try h.upload([SIMD4<UInt8>](repeating: [0, 0, 0, 255], count: w * ht), to: source)

		// One wide rectangle x [12..<52], y [16..<48]:
		// Top half (y < 32) is visible (maskDepth 2.0 < sceneDepth 5.0).
		// Bottom half (y >= 32) is occluded (maskDepth 8.0 > sceneDepth 5.0).
		var maskBytes = [UInt8](repeating: 0, count: w * ht)
		var mDepth = [Float](repeating: 100.0, count: w * ht)
		let sDepth = [Float](repeating: 5.0, count: w * ht)
		for y in 16..<48 {
			for x in 12..<52 {
				maskBytes[y * w + x] = 1
				mDepth[y * w + x] = y < 32 ? 2.0 : 8.0
			}
		}
		try h.upload(maskBytes, to: mask)
		try h.upload(mDepth, to: maskDepth)
		try h.upload(sDepth, to: sceneDepth)

		let style = SelectionCompositor.Style.outline(
			color: [1, 1, 0, 1],
			width: 3,
			occludedOpacity: 0.8,
			antialiased: false,
			dashLength: 0,
			occludedDashLength: 4,
			dashPhase: 0
		)

		let cb = try #require(h.queue.makeCommandBuffer())
		try h.compositor.encode(
			commandBuffer: cb,
			source: source,
			target: target,
			mask: mask,
			maskDepth: maskDepth,
			sceneDepth: sceneDepth,
			styles: [style],
			depth: .distance(),
			colorEncoding: .srgb,
			scratch: h.scratch
		)
		let pixels = try h.readPixels(target, as: SIMD4<UInt8>.self, after: cb)

		// Top outline row y = 14 (visible) across x = 16..<48 -> every pixel is solid yellow.
		for x in 16..<48 {
			#expect(pixels[14 * w + x].z == 255)
		}

		// Bottom outline row y = 49 (occluded) across x = 16..<48 -> alternates dash (on) & gap (off) every 4 px.
		var onCount = 0
		var offCount = 0
		for x in 16..<48 {
			if pixels[49 * w + x].z > 0 { onCount += 1 } else { offCount += 1 }
		}
		#expect(onCount == 16 && offCount == 16)

		// Shifting dashPhase by 4 inverts every pixel on the occluded row!
		var shifted = style
		shifted.dashPhase = 4
		let cb2 = try #require(h.queue.makeCommandBuffer())
		try h.compositor.encode(
			commandBuffer: cb2,
			source: source,
			target: target,
			mask: mask,
			maskDepth: maskDepth,
			sceneDepth: sceneDepth,
			styles: [shifted],
			depth: .distance(),
			colorEncoding: .srgb,
			scratch: h.scratch
		)
		let shiftedPixels = try h.readPixels(target, as: SIMD4<UInt8>.self, after: cb2)
		for x in 16..<48 {
			let aOn = pixels[49 * w + x].z > 0
			let bOn = shiftedPixels[49 * w + x].z > 0
			#expect(aOn != bOn)
		}
	}

	@Test func srgbComponentsPreservesDisplayP3ExtendedRange() throws {
		let p3 = try #require(CGColorSpace(name: CGColorSpace.displayP3))
		let p3Red = try #require(CGColor(colorSpace: p3, components: [1.0, 0.0, 0.0, 1.0]))
		let comps = try #require(SelectionCompositor.srgbComponents(of: p3Red))
		// Display P3 primary red exceeds standard sRGB [0, 1] gamut: R > 1.0, G < 0.0.
		#expect(comps.x > 1.05)
		#expect(comps.y < -0.1)
		#expect(abs(comps.w - 1.0) < 1e-4)
	}
}
