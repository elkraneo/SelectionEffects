//
//  SelectionCompositor.swift
//  SelectionEffects
//
//  The renderer-agnostic half of the selection effects: given a mask of style
//  indices and depths, draws outline rings and highlight fills over a frame.
//

import CoreGraphics
import Foundation
import Metal
import os
import simd

/// Composites selection outlines and highlights over a rendered frame, from a
/// selection mask your renderer draws.
///
/// You render the selected objects into a mask texture (and optionally a mask
/// depth texture), at full resolution or a lower resolution such as half-res:
///
/// - a **mask**, `r8Uint` or `r16Uint`, holding at each texel the 1-based index
///   of the object's style in `styles` (0 where nothing is selected);
/// - optionally a **mask depth**, the nearest selected surface's depth at each
///   masked texel (matching the size of `mask`).
///
/// `encode(...)` dilates each outline style by its width in target pixels using
/// tile-skipped `O(R)` separable / threadgroup-tiled compute passes, fills
/// highlight styles, and blends the result into `target` or directly into a
/// render pass / `CAMetalDrawable`.
///
/// Depths can be depth textures (`depth32Float`, `depth32Float_stencil8`) or
/// float color textures (`r32Float`, `r16Float`, read from the red channel), so
/// a ray marcher can pass its hit distances directly. Both depths must use the
/// same convention, described by `DepthComparison`.
///
/// The compositor is safe to call from any thread and can serve several views.
@available(iOS 15.0, macOS 12.0, tvOS 26.0, visionOS 1.0, *)
public final class SelectionCompositor: @unchecked Sendable {

	// MARK: - Styles

	/// How the pixels of one mask index are drawn.
	public struct Style: Hashable, Sendable {
		/// The kind of effect.
		public enum Kind: UInt32, Hashable, Sendable {
			/// A ring of `width` pixels around the silhouette.
			case outline = 0
			/// A translucent fill over the silhouette (for example, hover).
			case highlight = 1
			/// Both an outline ring outside the silhouette and a translucent fill inside.
			case outlineAndHighlight = 2
		}

		public var kind: Kind
		/// sRGB-encoded RGBA, nominally in 0…1 (extended-range values are kept).
		/// Alpha is the blend opacity.
		public var color: SIMD4<Float>
		/// Outline width in target frame pixels, clamped to
		/// `0...Float(SelectionCompositor.maxWidth)`.
		/// Fractional values are supported and remain resolution-independent when
		/// using half-res masks. Keep 0 for pure highlights.
		public var width: Float
		/// Highlight coverage in 0…1; multiplies the fill color's alpha.
		public var strength: Float
		/// Alpha multiplier, 0…1, where the selection is hidden behind other
		/// geometry: `1` draws it like the rest (X-ray), `0` hides it. Needs a
		/// mask depth and a scene depth.
		public var occludedOpacity: Float
		/// Smoothly anti-aliases the outer edge of the outline ring across a
		/// 1-pixel band. Defaults to `false` on `.outline(...)` for crisp
		/// pixel-exact parity, and `true` on point-sized or combined factories.
		public var antialiased: Bool
		/// Optional separate fill color (sRGB RGBA) for `.outlineAndHighlight`.
		/// When `nil`, `color` is used for both ring and fill.
		public var fillColor: SIMD4<Float>?
		/// Visible outline dash length in target pixels (`0` = solid).
		/// Draws alternating `dashLength` dash / `dashLength` gap segments.
		public var dashLength: Float
		/// Occluded outline dash length in target pixels (`0` = solid, or inherits
		/// `dashLength` when set). Useful for drawing solid visible outlines and
		/// dashed hidden outlines behind scene geometry.
		public var occludedDashLength: Float
		/// Animated phase offset in target pixels for dashed outlines.
		public var dashPhase: Float

		public init(
			kind: Kind,
			color: SIMD4<Float>,
			width: Float,
			strength: Float,
			occludedOpacity: Float,
			antialiased: Bool = false,
			fillColor: SIMD4<Float>? = nil,
			dashLength: Float = 0,
			occludedDashLength: Float = 0,
			dashPhase: Float = 0
		) {
			self.kind = kind
			self.color = color
			self.width = width
			self.strength = strength
			self.occludedOpacity = occludedOpacity
			self.antialiased = antialiased
			self.fillColor = fillColor
			self.dashLength = dashLength
			self.occludedDashLength = occludedDashLength
			self.dashPhase = dashPhase
		}

		public init(
			kind: Kind,
			color: SIMD4<Float>,
			width: Int,
			strength: Float,
			occludedOpacity: Float
		) {
			self.init(
				kind: kind,
				color: color,
				width: Float(width),
				strength: strength,
				occludedOpacity: occludedOpacity
			)
		}

		/// A ring of `width` target pixels around the silhouette.
		public static func outline(
			color: SIMD4<Float>,
			width: Float = 3,
			occludedOpacity: Float = 1,
			antialiased: Bool = false,
			dashLength: Float = 0,
			occludedDashLength: Float = 0,
			dashPhase: Float = 0
		) -> Style {
			Style(
				kind: .outline,
				color: color,
				width: width,
				strength: 1,
				occludedOpacity: occludedOpacity,
				antialiased: antialiased,
				dashLength: dashLength,
				occludedDashLength: occludedDashLength,
				dashPhase: dashPhase
			)
		}

		/// A ring of `width` integer target pixels around the silhouette.
		public static func outline(
			color: SIMD4<Float>,
			width: Int,
			occludedOpacity: Float = 1,
			antialiased: Bool = false,
			dashLength: Float = 0,
			occludedDashLength: Float = 0,
			dashPhase: Float = 0
		) -> Style {
			outline(
				color: color,
				width: Float(width),
				occludedOpacity: occludedOpacity,
				antialiased: antialiased,
				dashLength: dashLength,
				occludedDashLength: occludedDashLength,
				dashPhase: dashPhase
			)
		}

		/// Converts `points` to target frame pixels using `displayScale`
		/// (for example `contentsScale` or `pixelsPerPoint`).
		public static func pixels(forPoints points: Float, displayScale: Float) -> Float {
			guard points.isFinite, displayScale.isFinite, points > 0, displayScale > 0 else { return 0 }
			return points * displayScale
		}

		/// A resolution-independent ring sized in `points` at `displayScale`,
		/// anti-aliased by default for smooth Retina curves even from half-res masks.
		public static func outline(
			color: SIMD4<Float>,
			points: Float,
			displayScale: Float,
			occludedOpacity: Float = 1,
			antialiased: Bool = true,
			dashLength: Float = 0,
			occludedDashLength: Float = 0,
			dashPhase: Float = 0
		) -> Style {
			Style(
				kind: .outline,
				color: color,
				width: pixels(forPoints: points, displayScale: displayScale),
				strength: 1,
				occludedOpacity: occludedOpacity,
				antialiased: antialiased,
				dashLength: dashLength,
				occludedDashLength: occludedDashLength,
				dashPhase: dashPhase
			)
		}

		/// A translucent fill over the silhouette, covering it by
		/// `strength × color.a`.
		public static func highlight(
			color: SIMD4<Float>,
			strength: Float = 0.4,
			occludedOpacity: Float = 0
		) -> Style {
			Style(kind: .highlight, color: color, width: 0, strength: strength, occludedOpacity: occludedOpacity)
		}

		/// Draws both an outline ring around the silhouette and a translucent
		/// fill inside it in one pass.
		public static func outlineAndHighlight(
			outlineColor: SIMD4<Float>,
			width: Float = 3,
			fillColor: SIMD4<Float>? = nil,
			fillStrength: Float = 0.2,
			occludedOpacity: Float = 1,
			antialiased: Bool = true,
			dashLength: Float = 0,
			occludedDashLength: Float = 0,
			dashPhase: Float = 0
		) -> Style {
			Style(
				kind: .outlineAndHighlight,
				color: outlineColor,
				width: width,
				strength: fillStrength,
				occludedOpacity: occludedOpacity,
				antialiased: antialiased,
				fillColor: fillColor,
				dashLength: dashLength,
				occludedDashLength: occludedDashLength,
				dashPhase: dashPhase
			)
		}
	}

	/// How the mask depth and the scene depth compare.
	public struct DepthComparison: Equatable, Sendable {
		/// True when nearer surfaces have larger values (reversed Z).
		public var nearerIsLarger: Bool
		/// Tolerance: the selection counts as hidden only when it's farther than
		/// the scene by more than this, in the depths' own units.
		public var epsilon: Float

		public init(nearerIsLarger: Bool, epsilon: Float) {
			self.nearerIsLarger = nearerIsLarger
			self.epsilon = epsilon
		}

		/// Normalized device depth, 0 near and 1 far.
		public static let standard = DepthComparison(nearerIsLarger: false, epsilon: 1e-4)
		/// Reversed normalized device depth, 1 near and 0 far.
		public static let reversed = DepthComparison(nearerIsLarger: true, epsilon: 1e-5)

		/// Distances along the view ray (a ray marcher's hit distance), in scene
		/// units. Store a miss as a large value (or infinity) in the scene depth.
		public static func distance(epsilon: Float = 1e-3) -> DepthComparison {
			DepthComparison(nearerIsLarger: false, epsilon: epsilon)
		}

		/// The convention of the depth buffer `projection` renders into.
		public init(projection: simd_float4x4) {
			self = SelectionCompositor.isReversedZ(projection) ? .reversed : .standard
		}
	}

	/// Controls sRGB color handling during compositing.
	public enum ColorEncoding: Hashable, Sendable {
		/// Uses hardware sRGB semantics when the target pixel format is `_srgb`
		/// (or compute linear→sRGB fallback on GPUs without `.apple2`), and
		/// passes linear light through on non-sRGB formats.
		case automatic
		/// Keeps all color reads, blends, and writes in linear space.
		case linear
		/// Decodes sRGB values from non-`_srgb` unorm textures (such as a
		/// `.bgra8Unorm` `CAMetalDrawable`), blends in linear light, and
		/// encodes sRGB on output. Has no extra effect when the target format
		/// is already `_srgb`.
		case srgb
	}

	/// Opaque prepared state produced by `prepareOverlay(...)` for drawing
	/// inside an active `MTLRenderCommandEncoder` or `MTL4RenderCommandEncoder`.
	public struct PreparedOverlay: @unchecked Sendable {
		let targetWidth: Int
		let targetHeight: Int
		let mask: any MTLTexture
		let objectIDs: any MTLTexture
		let maskDepth: any MTLTexture
		let sceneDepth: any MTLTexture
		let depthKinds: DepthKinds
		let hasEdge: Bool
		let hasAnyEffect: Bool
		let styleCount: Int
		let directRadiusX: Int
		let directRadiusY: Int
		let compositeParamsOffset: Int
		let depthParams: DepthParams
		let scratchFrame: SelectionScratch.Frame
	}

	/// Why encoding failed.
	public enum CompositorError: Error, Equatable, Sendable {
		/// The package's shader library couldn't be loaded.
		case libraryUnavailable
		/// A pipeline couldn't be built.
		case pipelineUnavailable(String)
		/// A texture has a pixel format the compositor can't read or write.
		case unsupportedPixelFormat(texture: String, format: MTLPixelFormat)
		/// A texture's size doesn't match the frame's or mask's requirements.
		case sizeMismatch(texture: String)
		/// An intermediate texture or buffer couldn't be allocated.
		case textureAllocationFailed
		/// The command buffer didn't provide an encoder.
		case encoderUnavailable
		/// Metal 4 APIs were invoked on a device that does not support `.metal4`.
		case metal4Unavailable
	}

	/// Number of distinct styles an `r8Uint` mask can address (indices 1…255).
	public static let maxStyles = 255

	/// Number of distinct styles an `r16Uint` mask can address (indices 1…4095).
	public static let max16BitStyles = 4095

	/// Largest outline width in target pixels.
	public static let maxWidth = 64

	/// The device the pipelines are built for.
	public let device: any MTLDevice

	// MARK: - Internal state

	// Also holds the RealityKit mask pass (`SelectionRenderer`).
	let library: any MTLLibrary
	// 1×1 float texture bound when no depth is given (never read then).
	let placeholderDepth: any MTLTexture
	// 1×1 uint texture bound when no objectIDs texture is given (never read then).
	let placeholderObjectIDs: any MTLTexture

	struct DepthKinds: Hashable {
		let maskIsFloat: Bool
		let sceneIsFloat: Bool
	}

	struct DepthParams {
		var useSceneDepth: UInt32
		var reversedZ: UInt32
		var epsilon: Float
	}

	struct ComputePipelines {
		let dilateFast2D: any MTLComputePipelineState
		let dilateV: any MTLComputePipelineState
		let dilateTiled2D: any MTLComputePipelineState
		let composite: any MTLComputePipelineState
	}

	enum RenderMode: Hashable {
		case compositeFromSource
		case alphaBlendedOverlay
		case directAlphaBlendedOverlay
	}

	struct RenderKey: Hashable {
		let maskIsFloat: Bool
		let sceneIsFloat: Bool
		let colorFormat: MTLPixelFormat
		let mode: RenderMode
	}

	private let lock = NSLock()
	private var dilateHPipeline: (any MTLComputePipelineState)?
	private var computePipelines: [DepthKinds: ComputePipelines] = [:]
	private var renderPipelines: [RenderKey: any MTLRenderPipelineState] = [:]
	private var queueScratches: [ObjectIdentifier: QueueScratch] = [:]
	lazy var sharedFallbackScratch = SelectionScratch(device: device)
	private var loggedSRGBViewFailure = false

	private final class QueueScratch {
		weak var queue: (any MTLCommandQueue)?
		let scratch: SelectionScratch
		init(queue: any MTLCommandQueue, scratch: SelectionScratch) {
			self.queue = queue
			self.scratch = scratch
		}
	}

	static let logger = Logger(subsystem: "SelectionEffects", category: "SelectionCompositor")

	// MARK: - Init & Preparation

	/// Loads the shaders for `device`. Pipelines are built on first use, or
	/// ahead of time with `prepare(...)`.
	public init(device: any MTLDevice) throws {
		self.device = device
		guard let library = Self.makeLibrary(device: device) else { throw CompositorError.libraryUnavailable }
		self.library = library
		let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: 1, height: 1, mipmapped: false)
		desc.usage = .shaderRead
		desc.storageMode = .private
		guard let placeholder = device.makeTexture(descriptor: desc) else { throw CompositorError.textureAllocationFailed }
		placeholder.label = "SelectionEffects placeholder depth"
		self.placeholderDepth = placeholder
		self.placeholderObjectIDs = try Self.makePlaceholderObjectIDs(device: device)
	}

	/// Creates a compositor using a caller-supplied compiled `MTLLibrary`
	/// (containing SelectionEffects' shaders).
	public init(device: any MTLDevice, library: any MTLLibrary) throws {
		guard library.device === device else { throw CompositorError.libraryUnavailable }
		self.device = device
		self.library = library
		let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: 1, height: 1, mipmapped: false)
		desc.usage = .shaderRead
		desc.storageMode = .private
		guard let placeholder = device.makeTexture(descriptor: desc) else { throw CompositorError.textureAllocationFailed }
		placeholder.label = "SelectionEffects placeholder depth"
		self.placeholderDepth = placeholder
		self.placeholderObjectIDs = try Self.makePlaceholderObjectIDs(device: device)
	}

	private static func makePlaceholderObjectIDs(device: any MTLDevice) throws -> any MTLTexture {
		let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Uint, width: 1, height: 1, mipmapped: false)
		desc.usage = .shaderRead
		desc.storageMode = .private
		guard let tex = device.makeTexture(descriptor: desc) else { throw CompositorError.textureAllocationFailed }
		tex.label = "SelectionEffects placeholder objectIDs"
		return tex
	}

	/// Builds the compute (and optional render) pipelines for these formats now,
	/// so the first frame doesn't compile them. `nil` stands for no depth texture.
	public func prepare(
		maskDepthFormat: MTLPixelFormat?,
		sceneDepthFormat: MTLPixelFormat?,
		colorAttachmentFormat: MTLPixelFormat? = nil
	) throws {
		let mask = try maskDepthFormat.map { try Self.depthKind($0, name: "maskDepth") } ?? true
		let scene = try sceneDepthFormat.map { try Self.depthKind($0, name: "sceneDepth") } ?? mask
		let kinds = DepthKinds(maskIsFloat: mask, sceneIsFloat: scene)
		_ = try computePipelines(for: kinds)
		if let colorAttachmentFormat {
			for mode in [RenderMode.compositeFromSource, .alphaBlendedOverlay, .directAlphaBlendedOverlay] {
				_ = try renderPipeline(for: RenderKey(
					maskIsFloat: mask,
					sceneIsFloat: scene,
					colorFormat: colorAttachmentFormat,
					mode: mode
				))
			}
		}
	}

	/// Whether `texture` can be passed as a mask depth or scene depth.
	public static func canReadDepth(_ texture: any MTLTexture) -> Bool {
		texture.textureType == .type2D && (try? depthKind(texture.pixelFormat, name: "")) != nil
	}

	// MARK: - Encoding (Compute)

	/// Encodes the outline and highlight passes, reading `source` and writing
	/// every pixel of `target`.
	///
	/// Supports full-resolution and mismatched-resolution masks (`mask` can be
	/// smaller than `source`, such as `0.5×`, with `Style.width` always measured
	/// in `target` pixels), as well as `.r8Uint` and `.r16Uint` masks.
	public func encode(
		commandBuffer: any MTLCommandBuffer,
		source: any MTLTexture,
		target: any MTLTexture,
		mask: any MTLTexture,
		maskDepth: (any MTLTexture)? = nil,
		sceneDepth: (any MTLTexture)? = nil,
		objectIDs: (any MTLTexture)? = nil,
		styles: [Style],
		depth: DepthComparison = .standard,
		colorEncoding: ColorEncoding = .automatic,
		scratch: SelectionScratch? = nil
	) throws {
		let validated = try validateInputs(
			targetWidth: source.width,
			targetHeight: source.height,
			source: source,
			target: target,
			mask: mask,
			maskDepth: maskDepth,
			sceneDepth: sceneDepth,
			objectIDs: objectIDs
		)

		let scratchPool = scratch ?? defaultScratch(for: commandBuffer.commandQueue)
		let output = try writableTarget(target)

		let plan = try preparePlan(
			scratch: scratchPool,
			targetWidth: target.width,
			targetHeight: target.height,
			mask: mask,
			maskDepth: validated.maskDepth,
			sceneDepth: validated.sceneDepth,
			useDepth: validated.useDepth,
			hasObjectIDs: validated.hasObjectIDs,
			depthKinds: validated.depthKinds,
			styles: styles,
			depth: depth,
			colorMode: Self.resolveColorMode(
				encoding: colorEncoding,
				targetFormat: target.pixelFormat,
				needsComputeSRGBEncode: output.encodeSRGB
			),
			unretainedCycle: false
		)

		let pipelines = try computePipelines(for: validated.depthKinds)

		if plan.dilateStrategy != .none {
			try encodeComputeDilation(
				commandBuffer: commandBuffer,
				plan: plan,
				pipelines: pipelines,
				mask: mask,
				maskDepth: validated.maskDepth,
				sceneDepth: validated.sceneDepth
			)
		}

		guard let composite = commandBuffer.makeComputeCommandEncoder() else {
			throw CompositorError.encoderUnavailable
		}
		composite.label = "SelectionEffects composite"
		composite.setComputePipelineState(pipelines.composite)
		composite.setTexture(source, index: 0)
		composite.setTexture(plan.frame.edge, index: 1)
		composite.setTexture(output.texture, index: 2)
		composite.setTexture(mask, index: 3)
		composite.setTexture(validated.maskDepth, index: validated.depthKinds.maskIsFloat ? 6 : 4)
		composite.setTexture(validated.sceneDepth, index: validated.depthKinds.sceneIsFloat ? 7 : 5)
		composite.setTexture(validated.objectIDs, index: 8)
		composite.setBuffer(plan.frame.parameters, offset: 0, index: 0)
		composite.setBuffer(plan.frame.parameters, offset: plan.compositeParamsOffset, index: 1)
		Self.dispatch16x16(composite, w: target.width, h: target.height, pipeline: pipelines.composite)
		composite.endEncoding()

		let retainedFrame = plan.frame
		commandBuffer.addCompletedHandler { _ in _ = retainedFrame }
	}

	// MARK: - Encoding (Zero-Copy Render Pass)

	/// Encodes dilation (when needed) and a full-screen fragment composite from
	/// `source` directly into `renderPassDescriptor`'s color attachment 0
	/// (for example a `CAMetalDrawable.texture`, without requiring `.shaderWrite`
	/// or a trailing copy pass).
	public func encode(
		commandBuffer: any MTLCommandBuffer,
		source: any MTLTexture,
		renderPassDescriptor: MTLRenderPassDescriptor,
		mask: any MTLTexture,
		maskDepth: (any MTLTexture)? = nil,
		sceneDepth: (any MTLTexture)? = nil,
		objectIDs: (any MTLTexture)? = nil,
		styles: [Style],
		depth: DepthComparison = .standard,
		colorEncoding: ColorEncoding = .automatic,
		scratch: SelectionScratch? = nil
	) throws {
		guard let attachment = renderPassDescriptor.colorAttachments[0],
			let targetTexture = attachment.texture else {
			throw CompositorError.sizeMismatch(texture: "renderPassDescriptor.colorAttachments[0]")
		}
		let validated = try validateInputs(
			targetWidth: targetTexture.width,
			targetHeight: targetTexture.height,
			source: source,
			target: nil,
			mask: mask,
			maskDepth: maskDepth,
			sceneDepth: sceneDepth,
			objectIDs: objectIDs
		)

		let scratchPool = scratch ?? defaultScratch(for: commandBuffer.commandQueue)
		let plan = try preparePlan(
			scratch: scratchPool,
			targetWidth: targetTexture.width,
			targetHeight: targetTexture.height,
			mask: mask,
			maskDepth: validated.maskDepth,
			sceneDepth: validated.sceneDepth,
			useDepth: validated.useDepth,
			hasObjectIDs: validated.hasObjectIDs,
			depthKinds: validated.depthKinds,
			styles: styles,
			depth: depth,
			colorMode: Self.resolveColorMode(
				encoding: colorEncoding,
				targetFormat: targetTexture.pixelFormat,
				needsComputeSRGBEncode: false
			),
			unretainedCycle: false
		)

		if plan.dilateStrategy != .none {
			let pipelines = try computePipelines(for: validated.depthKinds)
			try encodeComputeDilation(
				commandBuffer: commandBuffer,
				plan: plan,
				pipelines: pipelines,
				mask: mask,
				maskDepth: validated.maskDepth,
				sceneDepth: validated.sceneDepth
			)
		}

		let renderPipeline = try renderPipeline(for: RenderKey(
			maskIsFloat: validated.depthKinds.maskIsFloat,
			sceneIsFloat: validated.depthKinds.sceneIsFloat,
			colorFormat: targetTexture.pixelFormat,
			mode: .compositeFromSource
		))

		guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPassDescriptor) else {
			throw CompositorError.encoderUnavailable
		}
		encoder.label = "SelectionEffects composite pass"
		encoder.setRenderPipelineState(renderPipeline)
		encoder.setFragmentTexture(source, index: 0)
		encoder.setFragmentTexture(plan.frame.edge, index: 1)
		encoder.setFragmentTexture(mask, index: 3)
		encoder.setFragmentTexture(validated.maskDepth, index: validated.depthKinds.maskIsFloat ? 6 : 4)
		encoder.setFragmentTexture(validated.sceneDepth, index: validated.depthKinds.sceneIsFloat ? 7 : 5)
		encoder.setFragmentTexture(validated.objectIDs, index: 8)
		encoder.setFragmentBuffer(plan.frame.parameters, offset: 0, index: 0)
		encoder.setFragmentBuffer(plan.frame.parameters, offset: plan.compositeParamsOffset, index: 1)
		encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
		encoder.endEncoding()

		let retainedFrame = plan.frame
		commandBuffer.addCompletedHandler { _ in _ = retainedFrame }
	}

	/// Step 1 for in-pass rendering: encodes the fast mask-resolution dilation
	/// into `commandBuffer` before you begin your render pass. Pass the returned
	/// `PreparedOverlay` to `encodeOverlay(into:overlay:...)` inside your active
	/// `MTLRenderCommandEncoder`.
	public func prepareOverlay(
		commandBuffer: any MTLCommandBuffer,
		targetSize: (width: Int, height: Int),
		mask: any MTLTexture,
		maskDepth: (any MTLTexture)? = nil,
		sceneDepth: (any MTLTexture)? = nil,
		objectIDs: (any MTLTexture)? = nil,
		styles: [Style],
		depth: DepthComparison = .standard,
		colorAttachmentFormat: MTLPixelFormat = .bgra8Unorm,
		colorEncoding: ColorEncoding = .automatic,
		scratch: SelectionScratch? = nil
	) throws -> PreparedOverlay {
		let validated = try validateInputs(
			targetWidth: targetSize.width,
			targetHeight: targetSize.height,
			source: nil,
			target: nil,
			mask: mask,
			maskDepth: maskDepth,
			sceneDepth: sceneDepth,
			objectIDs: objectIDs
		)

		let scratchPool = scratch ?? defaultScratch(for: commandBuffer.commandQueue)
		let plan = try preparePlan(
			scratch: scratchPool,
			targetWidth: targetSize.width,
			targetHeight: targetSize.height,
			mask: mask,
			maskDepth: validated.maskDepth,
			sceneDepth: validated.sceneDepth,
			useDepth: validated.useDepth,
			hasObjectIDs: validated.hasObjectIDs,
			depthKinds: validated.depthKinds,
			styles: styles,
			depth: depth,
			colorMode: Self.resolveOverlayColorMode(
				encoding: colorEncoding,
				targetFormat: colorAttachmentFormat
			),
			unretainedCycle: false
		)

		if plan.dilateStrategy != .none {
			let pipelines = try computePipelines(for: validated.depthKinds)
			try encodeComputeDilation(
				commandBuffer: commandBuffer,
				plan: plan,
				pipelines: pipelines,
				mask: mask,
				maskDepth: validated.maskDepth,
				sceneDepth: validated.sceneDepth
			)
		}

		let retainedFrame = plan.frame
		commandBuffer.addCompletedHandler { _ in _ = retainedFrame }

		return PreparedOverlay(
			targetWidth: targetSize.width,
			targetHeight: targetSize.height,
			mask: mask,
			objectIDs: validated.objectIDs,
			maskDepth: validated.maskDepth,
			sceneDepth: validated.sceneDepth,
			depthKinds: validated.depthKinds,
			hasEdge: plan.dilateStrategy != .none,
			hasAnyEffect: plan.hasAnyEffect,
			styleCount: plan.styleCount,
			directRadiusX: plan.rx,
			directRadiusY: plan.ry,
			compositeParamsOffset: plan.compositeParamsOffset,
			depthParams: plan.depthParams,
			scratchFrame: plan.frame
		)
	}

	/// Step 2 for in-pass rendering: draws the prepared selection overlay directly
	/// onto the active render encoder's color attachment using hardware alpha
	/// blending (discarding non-effect pixels in tile memory).
	public func encodeOverlay(
		into encoder: any MTLRenderCommandEncoder,
		overlay: PreparedOverlay,
		colorAttachmentFormat: MTLPixelFormat
	) throws {
		guard overlay.hasAnyEffect else { return }
		let pipeline = try renderPipeline(for: RenderKey(
			maskIsFloat: overlay.depthKinds.maskIsFloat,
			sceneIsFloat: overlay.depthKinds.sceneIsFloat,
			colorFormat: colorAttachmentFormat,
			mode: .alphaBlendedOverlay
		))
		encoder.setRenderPipelineState(pipeline)
		encoder.setFragmentTexture(overlay.scratchFrame.edge, index: 1)
		encoder.setFragmentTexture(overlay.mask, index: 3)
		encoder.setFragmentTexture(overlay.maskDepth, index: overlay.depthKinds.maskIsFloat ? 6 : 4)
		encoder.setFragmentTexture(overlay.sceneDepth, index: overlay.depthKinds.sceneIsFloat ? 7 : 5)
		encoder.setFragmentTexture(overlay.objectIDs, index: 8)
		encoder.setFragmentBuffer(overlay.scratchFrame.parameters, offset: 0, index: 0)
		encoder.setFragmentBuffer(overlay.scratchFrame.parameters, offset: overlay.compositeParamsOffset, index: 1)
		encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
	}

	/// Encodes a single-pass alpha-blended overlay directly inside an already-open
	/// `MTLRenderCommandEncoder` without a prior compute dilation pass.
	/// Ideal for thin half-res masks (`width <= 6` target pixels).
	public func encodeDirectOverlay(
		into encoder: any MTLRenderCommandEncoder,
		targetSize: (width: Int, height: Int),
		mask: any MTLTexture,
		maskDepth: (any MTLTexture)? = nil,
		sceneDepth: (any MTLTexture)? = nil,
		objectIDs: (any MTLTexture)? = nil,
		styles: [Style],
		depth: DepthComparison = .standard,
		colorAttachmentFormat: MTLPixelFormat,
		colorEncoding: ColorEncoding = .automatic,
		scratch: SelectionScratch? = nil
	) throws {
		let validated = try validateInputs(
			targetWidth: targetSize.width,
			targetHeight: targetSize.height,
			source: nil,
			target: nil,
			mask: mask,
			maskDepth: maskDepth,
			sceneDepth: sceneDepth,
			objectIDs: objectIDs
		)

		let scratchPool = scratch ?? sharedFallbackScratch
		let plan = try preparePlan(
			scratch: scratchPool,
			targetWidth: targetSize.width,
			targetHeight: targetSize.height,
			mask: mask,
			maskDepth: validated.maskDepth,
			sceneDepth: validated.sceneDepth,
			useDepth: validated.useDepth,
			hasObjectIDs: validated.hasObjectIDs,
			depthKinds: validated.depthKinds,
			styles: styles,
			depth: depth,
			colorMode: Self.resolveOverlayColorMode(
				encoding: colorEncoding,
				targetFormat: colorAttachmentFormat
			),
			unretainedCycle: scratch == nil,
			skipDilationAllocation: true
		)
		guard plan.hasAnyEffect else { return }

		let pipeline = try renderPipeline(for: RenderKey(
			maskIsFloat: validated.depthKinds.maskIsFloat,
			sceneIsFloat: validated.depthKinds.sceneIsFloat,
			colorFormat: colorAttachmentFormat,
			mode: .directAlphaBlendedOverlay
		))
		encoder.setRenderPipelineState(pipeline)
		encoder.setFragmentTexture(mask, index: 3)
		encoder.setFragmentTexture(validated.maskDepth, index: validated.depthKinds.maskIsFloat ? 6 : 4)
		encoder.setFragmentTexture(validated.sceneDepth, index: validated.depthKinds.sceneIsFloat ? 7 : 5)
		encoder.setFragmentTexture(validated.objectIDs, index: 8)
		encoder.setFragmentBuffer(plan.frame.parameters, offset: 0, index: 0)
		encoder.setFragmentBuffer(plan.frame.parameters, offset: plan.compositeParamsOffset, index: 1)
		encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
	}

	// MARK: - Internal Planning & Dispatch

	enum DilateStrategy {
		case none
		case fast2D
		case separableHV
		case tiled2D
	}

	struct ValidatedInputs {
		let maskDepth: any MTLTexture
		let sceneDepth: any MTLTexture
		let objectIDs: any MTLTexture
		let useDepth: Bool
		let hasObjectIDs: Bool
		let depthKinds: DepthKinds
	}

	struct ExecutionPlan {
		let frame: SelectionScratch.Frame
		let dilateStrategy: DilateStrategy
		let rx: Int
		let ry: Int
		let styleCount: Int
		let hasAnyEffect: Bool
		let dilateParamsOffset: Int
		let compositeParamsOffset: Int
		let depthParams: DepthParams
	}

	func validateInputs(
		targetWidth: Int,
		targetHeight: Int,
		source: (any MTLTexture)?,
		target: (any MTLTexture)?,
		mask: any MTLTexture,
		maskDepth: (any MTLTexture)?,
		sceneDepth: (any MTLTexture)?,
		objectIDs: (any MTLTexture)? = nil
	) throws -> ValidatedInputs {
		guard targetWidth > 0, targetHeight > 0 else {
			throw CompositorError.sizeMismatch(texture: "target")
		}
		if let source {
			guard source !== target else {
				throw CompositorError.sizeMismatch(texture: "target")
			}
			guard source.width == targetWidth, source.height == targetHeight else {
				throw CompositorError.sizeMismatch(texture: "source")
			}
		}
		if let target {
			guard target.width == targetWidth, target.height == targetHeight else {
				throw CompositorError.sizeMismatch(texture: "target")
			}
		}
		guard mask.pixelFormat == .r8Uint || mask.pixelFormat == .r16Uint else {
			throw CompositorError.unsupportedPixelFormat(texture: "mask", format: mask.pixelFormat)
		}
		guard mask.width > 0, mask.height > 0 else {
			throw CompositorError.sizeMismatch(texture: "mask")
		}
		if let maskDepth, maskDepth.width != mask.width || maskDepth.height != mask.height {
			throw CompositorError.sizeMismatch(texture: "maskDepth")
		}
		if let sceneDepth, sceneDepth.width <= 0 || sceneDepth.height <= 0 {
			throw CompositorError.sizeMismatch(texture: "sceneDepth")
		}
		if let objectIDs {
			guard objectIDs.pixelFormat == .r8Uint || objectIDs.pixelFormat == .r16Uint || objectIDs.pixelFormat == .r32Uint else {
				throw CompositorError.unsupportedPixelFormat(texture: "objectIDs", format: objectIDs.pixelFormat)
			}
			guard objectIDs.width == mask.width && objectIDs.height == mask.height else {
				throw CompositorError.sizeMismatch(texture: "objectIDs")
			}
		}

		let useDepth = maskDepth != nil && sceneDepth != nil
		let maskDepthTexture = maskDepth ?? placeholderDepth
		let sceneDepthTexture = (useDepth ? sceneDepth : nil) ?? maskDepthTexture
		let kinds = DepthKinds(
			maskIsFloat: try Self.depthKind(maskDepthTexture.pixelFormat, name: "maskDepth"),
			sceneIsFloat: try Self.depthKind(sceneDepthTexture.pixelFormat, name: "sceneDepth")
		)
		return ValidatedInputs(
			maskDepth: maskDepthTexture,
			sceneDepth: sceneDepthTexture,
			objectIDs: objectIDs ?? placeholderObjectIDs,
			useDepth: useDepth,
			hasObjectIDs: objectIDs != nil,
			depthKinds: kinds
		)
	}

	func preparePlan(
		scratch: SelectionScratch,
		targetWidth: Int,
		targetHeight: Int,
		mask: any MTLTexture,
		maskDepth: any MTLTexture,
		sceneDepth: any MTLTexture,
		useDepth: Bool,
		hasObjectIDs: Bool = false,
		depthKinds: DepthKinds,
		styles: [Style],
		depth: DepthComparison,
		colorMode: UInt32,
		unretainedCycle: Bool,
		skipDilationAllocation: Bool = false
	) throws -> ExecutionPlan {
		let maxAllowedStyles = mask.pixelFormat == .r16Uint ? Self.max16BitStyles : Self.maxStyles
		let clampedStyles = Array(styles.prefix(maxAllowedStyles))
		let gpuStyles = Self.gpuStyles(clampedStyles)

		let scaleX = Float(targetWidth) / Float(mask.width)
		let scaleY = Float(targetHeight) / Float(mask.height)
		let isFullRes = mask.width == targetWidth && mask.height == targetHeight
		let margin: Float = isFullRes ? 0.0 : 0.75 * max(scaleX, scaleY)

		var effectiveWidths: [Float] = []
		var maxEffectiveWidth: Float = 0
		var hasAnyEffect = false

		for style in gpuStyles.dropFirst() {
			if style.kind != 1 && style.width > 0 && style.color.w > 0 {
				hasAnyEffect = true
			}
			if style.kind != 0 && style.strength > 0 {
				let fc = style.kind == 2 ? style.fillColor : style.color
				if fc.w > 0 { hasAnyEffect = true }
			}
			if style.kind != 1 && style.width > 0 {
				let eff = style.width + (style.antialiased != 0 ? 0.5 : 0.0)
				maxEffectiveWidth = max(maxEffectiveWidth, eff)
				if !effectiveWidths.contains(where: { abs($0 - eff) < 1e-4 }) {
					effectiveWidths.append(eff)
				}
			}
		}

		let rx: Int
		let ry: Int
		if maxEffectiveWidth > 0 {
			if isFullRes {
				rx = Int(ceil(maxEffectiveWidth))
				ry = Int(ceil(maxEffectiveWidth))
			} else {
				let totalX = maxEffectiveWidth + margin
				let totalY = maxEffectiveWidth + margin
				rx = max(1, Int(ceil(max(0, totalX - 0.5) / max(scaleX, 0.01) + 0.5)))
				ry = max(1, Int(ceil(max(0, totalY - 0.5) / max(scaleY, 0.01) + 0.5)))
			}
		} else {
			rx = 0
			ry = 0
		}

		let maxR = max(rx, ry)
		let strategy: DilateStrategy
		if skipDilationAllocation || maxR == 0 {
			strategy = .none
		} else if maxR <= 4 {
			strategy = .fast2D
		} else if effectiveWidths.count <= 2 && maxR <= 64 {
			strategy = .separableHV
		} else {
			strategy = .tiled2D
		}

		let sortedEff = effectiveWidths.sorted()
		let slotWidths = SIMD2<Float>(
			sortedEff.first ?? 0,
			sortedEff.count > 1 ? sortedEff[1] : 0
		)

		let stylesBytes = gpuStyles.count * MemoryLayout<GPUStyle>.stride
		let dilateOffset = Self.align256(stylesBytes)
		let compositeOffset = dilateOffset + Self.align256(MemoryLayout<DilateParams>.stride)
		let totalParamBytes = compositeOffset + Self.align256(MemoryLayout<CompositeParams>.stride)

		let frame = try scratch.acquireFrame(
			maskWidth: mask.width,
			maskHeight: mask.height,
			needsSeparableH: strategy == .separableHV,
			parameterLength: totalParamBytes,
			unretainedCycle: unretainedCycle
		)

		let contents = frame.parameters.contents()
		gpuStyles.withUnsafeBytes { bytes in
			contents.copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
		}

		var dilateParams = DilateParams(
			maskSize: SIMD2(UInt32(mask.width), UInt32(mask.height)),
			targetSize: SIMD2(UInt32(targetWidth), UInt32(targetHeight)),
			slotWidths: slotWidths,
			rx: Int32(rx),
			ry: Int32(ry),
			styleCount: UInt32(gpuStyles.count),
			useSceneDepth: useDepth ? 1 : 0,
			reversedZ: depth.nearerIsLarger ? 1 : 0,
			epsilon: depth.epsilon
		)
		withUnsafeBytes(of: &dilateParams) { bytes in
			contents.advanced(by: dilateOffset).copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
		}

		var compositeParams = CompositeParams(
			targetSize: SIMD2(UInt32(targetWidth), UInt32(targetHeight)),
			maskSize: SIMD2(UInt32(mask.width), UInt32(mask.height)),
			styleCount: UInt32(gpuStyles.count),
			hasEdge: strategy == .none ? 0 : 1,
			colorMode: colorMode,
			useSceneDepth: useDepth ? 1 : 0,
			reversedZ: depth.nearerIsLarger ? 1 : 0,
			epsilon: depth.epsilon,
			directRadiusX: Int32(rx),
			directRadiusY: Int32(ry),
			hasObjectIDs: hasObjectIDs ? 1 : 0
		)
		withUnsafeBytes(of: &compositeParams) { bytes in
			contents.advanced(by: compositeOffset).copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
		}

		return ExecutionPlan(
			frame: frame,
			dilateStrategy: strategy,
			rx: rx,
			ry: ry,
			styleCount: gpuStyles.count,
			hasAnyEffect: hasAnyEffect,
			dilateParamsOffset: dilateOffset,
			compositeParamsOffset: compositeOffset,
			depthParams: DepthParams(
				useSceneDepth: useDepth ? 1 : 0,
				reversedZ: depth.nearerIsLarger ? 1 : 0,
				epsilon: depth.epsilon
			)
		)
	}

	private func encodeComputeDilation(
		commandBuffer: any MTLCommandBuffer,
		plan: ExecutionPlan,
		pipelines: ComputePipelines,
		mask: any MTLTexture,
		maskDepth: any MTLTexture,
		sceneDepth: any MTLTexture
	) throws {
		let mw = mask.width
		let mh = mask.height
		let depthKinds = DepthKinds(
			maskIsFloat: try Self.depthKind(maskDepth.pixelFormat, name: "maskDepth"),
			sceneIsFloat: try Self.depthKind(sceneDepth.pixelFormat, name: "sceneDepth")
		)

		switch plan.dilateStrategy {
		case .none:
			return

		case .fast2D, .tiled2D:
			let pipeline = plan.dilateStrategy == .fast2D ? pipelines.dilateFast2D : pipelines.dilateTiled2D
			guard let enc = commandBuffer.makeComputeCommandEncoder() else {
				throw CompositorError.encoderUnavailable
			}
			enc.label = plan.dilateStrategy == .fast2D ? "SelectionEffects dilateFast2D" : "SelectionEffects dilateTiled2D"
			enc.setComputePipelineState(pipeline)
			enc.setTexture(mask, index: 0)
			enc.setTexture(plan.frame.edge, index: 1)
			enc.setTexture(maskDepth, index: depthKinds.maskIsFloat ? 6 : 2)
			enc.setTexture(sceneDepth, index: depthKinds.sceneIsFloat ? 7 : 3)
			enc.setBuffer(plan.frame.parameters, offset: plan.dilateParamsOffset, index: 0)
			enc.setBuffer(plan.frame.parameters, offset: 0, index: 1)
			Self.dispatch16x16(enc, w: mw, h: mh, pipeline: pipeline)
			enc.endEncoding()

		case .separableHV:
			guard let edgeH = plan.frame.separableH else {
				throw CompositorError.textureAllocationFailed
			}
			let dilateH = try dilateHPipelineState()
			guard let encH = commandBuffer.makeComputeCommandEncoder() else {
				throw CompositorError.encoderUnavailable
			}
			encH.label = "SelectionEffects dilateH"
			encH.setComputePipelineState(dilateH)
			encH.setTexture(mask, index: 0)
			encH.setTexture(edgeH, index: 1)
			encH.setBuffer(plan.frame.parameters, offset: plan.dilateParamsOffset, index: 0)
			encH.setBuffer(plan.frame.parameters, offset: 0, index: 1)
			Self.dispatch16x16(encH, w: mw, h: mh, pipeline: dilateH)
			encH.endEncoding()

			guard let encV = commandBuffer.makeComputeCommandEncoder() else {
				throw CompositorError.encoderUnavailable
			}
			encV.label = "SelectionEffects dilateV"
			encV.setComputePipelineState(pipelines.dilateV)
			encV.setTexture(mask, index: 0)
			encV.setTexture(edgeH, index: 1)
			encV.setTexture(plan.frame.edge, index: 4)
			encV.setTexture(maskDepth, index: depthKinds.maskIsFloat ? 6 : 2)
			encV.setTexture(sceneDepth, index: depthKinds.sceneIsFloat ? 7 : 3)
			encV.setBuffer(plan.frame.parameters, offset: plan.dilateParamsOffset, index: 0)
			encV.setBuffer(plan.frame.parameters, offset: 0, index: 1)
			Self.dispatch8x16(encV, w: mw, h: mh)
			encV.endEncoding()
		}
	}

	// MARK: - Shader-side types

	/// Shader-side style, matching `SelectionStyle` in OutlineShaders.metal (64 bytes).
	struct GPUStyle: Equatable {
		var color: SIMD4<Float>
		var fillColor: SIMD4<Float>
		var occludedOpacity: Float
		var strength: Float
		var width: Float
		var kind: UInt32
		var antialiased: UInt32
		var dashLength: Float = 0
		var occludedDashLength: Float = 0
		var dashPhase: Float = 0
	}

	/// Matches `DilateParams` in OutlineShaders.metal (48 bytes).
	struct DilateParams {
		var maskSize: SIMD2<UInt32>
		var targetSize: SIMD2<UInt32>
		var slotWidths: SIMD2<Float>
		var rx: Int32
		var ry: Int32
		var styleCount: UInt32
		var useSceneDepth: UInt32
		var reversedZ: UInt32
		var epsilon: Float
	}

	/// Matches `CompositeParams` in OutlineShaders.metal (64 bytes).
	struct CompositeParams {
		var targetSize: SIMD2<UInt32>
		var maskSize: SIMD2<UInt32>
		var styleCount: UInt32
		var hasEdge: UInt32
		var colorMode: UInt32
		var useSceneDepth: UInt32
		var reversedZ: UInt32
		var epsilon: Float
		var directRadiusX: Int32
		var directRadiusY: Int32
		var hasObjectIDs: UInt32 = 0
		var _pad0: UInt32 = 0
		var _pad1: UInt32 = 0
		var _pad2: UInt32 = 0
	}

	static let emptyStyle = GPUStyle(
		color: .zero,
		fillColor: .zero,
		occludedOpacity: 1,
		strength: 0,
		width: 0,
		kind: 0,
		antialiased: 0
	)

	/// Per-style shader inputs, indexed by style (index 0 is unused), with
	/// colors converted to linear and widths clamped.
	static func gpuStyles(_ styles: [Style]) -> [GPUStyle] {
		[emptyStyle]
			+ styles.map { style in
				let linearColor = linear(fromSRGB: style.color)
				let linearFill = style.fillColor.map { linear(fromSRGB: $0) } ?? linearColor
				let dash = style.dashLength.isFinite ? max(style.dashLength, 0) : 0
				let occDash = style.occludedDashLength.isFinite ? max(style.occludedDashLength, 0) : 0
				let phase = style.dashPhase.isFinite ? style.dashPhase : 0
				return GPUStyle(
					color: linearColor,
					fillColor: linearFill,
					occludedOpacity: min(max(style.occludedOpacity, 0), 1),
					strength: min(max(style.strength, 0), 1),
					width: clampWidth(style.width),
					kind: style.kind.rawValue,
					antialiased: style.antialiased ? 1 : 0,
					dashLength: dash,
					occludedDashLength: occDash,
					dashPhase: phase
				)
			}
	}

	static func clampWidth(_ width: Float) -> Float {
		guard width.isFinite else { return 0 }
		return min(max(width, 0), Float(maxWidth))
	}

	/// sRGB-encoded RGBA → linear RGB (alpha unchanged). Extended-range
	/// components (below 0 or above 1, from wide-gamut colors) are kept, using
	/// the sign-mirrored transfer function of extended sRGB.
	static func linear(fromSRGB c: SIMD4<Float>) -> SIMD4<Float> {
		func channel(_ v: Float) -> Float {
			let a = abs(v)
			let l = a <= 0.04045 ? a / 12.92 : pow((a + 0.055) / 1.055, 2.4)
			return v < 0 ? -l : l
		}
		return SIMD4(channel(c.x), channel(c.y), channel(c.z), c.w)
	}

	/// Whether `projection` maps nearer points to larger depth (reversed Z).
	static func isReversedZ(_ projection: simd_float4x4) -> Bool {
		func depth(at z: Float) -> Float {
			let clip = projection * SIMD4<Float>(0, 0, z, 1)
			return clip.z / clip.w
		}
		return depth(at: -1) > depth(at: -10)
	}

	/// A `CGColor` as extended sRGB-encoded RGBA components, for `Style.color`.
	/// Preserves wide-gamut (Display P3) and EDR (> 1.0) values via
	/// `CGColorSpace.extendedSRGB`, falling back to `.sRGB` if unavailable.
	/// `nil` if it can't be converted.
	public static func srgbComponents(of color: CGColor) -> SIMD4<Float>? {
		guard
			let srgb = CGColorSpace(name: CGColorSpace.extendedSRGB) ?? CGColorSpace(name: CGColorSpace.sRGB),
			let converted = color.converted(to: srgb, intent: .defaultIntent, options: nil),
			let c = converted.components, c.count >= 4
		else { return nil }
		return SIMD4(Float(c[0]), Float(c[1]), Float(c[2]), Float(c[3]))
	}

	// MARK: - Helpers

	private static func align256(_ bytes: Int) -> Int {
		(bytes + 255) & ~255
	}

	static func isSRGBFormat(_ format: MTLPixelFormat) -> Bool {
		format == .bgra8Unorm_srgb || format == .rgba8Unorm_srgb
	}

	static func resolveColorMode(
		encoding: ColorEncoding,
		targetFormat: MTLPixelFormat,
		needsComputeSRGBEncode: Bool
	) -> UInt32 {
		switch encoding {
		case .linear:
			return 0
		case .automatic:
			return needsComputeSRGBEncode ? 1 : 0
		case .srgb:
			if isSRGBFormat(targetFormat) {
				return needsComputeSRGBEncode ? 1 : 0
			}
			// Non-sRGB unorm format holding sRGB-encoded pixels: decode source, blend in linear, encode sRGB.
			if targetFormat == .bgra8Unorm || targetFormat == .rgba8Unorm {
				return 2
			}
			return 0
		}
	}

	static func resolveOverlayColorMode(
		encoding: ColorEncoding,
		targetFormat: MTLPixelFormat
	) -> UInt32 {
		switch encoding {
		case .linear, .automatic:
			return 0
		case .srgb:
			if targetFormat == .bgra8Unorm || targetFormat == .rgba8Unorm {
				return 1
			}
			return 0
		}
	}

	static func depthKind(_ format: MTLPixelFormat, name: String) throws -> Bool {
		switch format {
		case .depth32Float, .depth32Float_stencil8: return false
		case .r32Float, .r16Float: return true
		default: throw CompositorError.unsupportedPixelFormat(texture: name, format: format)
		}
	}

	func cachedDilateHPipeline() -> (any MTLComputePipelineState)? {
		lock.withLock { dilateHPipeline }
	}

	func storeDilateHPipeline(_ pipeline: any MTLComputePipelineState) -> any MTLComputePipelineState {
		lock.withLock {
			if let existing = dilateHPipeline { return existing }
			dilateHPipeline = pipeline
			return pipeline
		}
	}

	func cachedComputePipelines(for kinds: DepthKinds) -> ComputePipelines? {
		lock.withLock { computePipelines[kinds] }
	}

	func storeComputePipelines(_ built: ComputePipelines, for kinds: DepthKinds) -> ComputePipelines {
		lock.withLock {
			if let existing = computePipelines[kinds] { return existing }
			computePipelines[kinds] = built
			return built
		}
	}

	func cachedRenderPipeline(for key: RenderKey) -> (any MTLRenderPipelineState)? {
		lock.withLock { renderPipelines[key] }
	}

	func storeRenderPipeline(_ built: any MTLRenderPipelineState, for key: RenderKey) -> any MTLRenderPipelineState {
		lock.withLock {
			if let existing = renderPipelines[key] { return existing }
			renderPipelines[key] = built
			return built
		}
	}

	func dilateHPipelineState() throws -> any MTLComputePipelineState {
		try lock.withLock {
			if let dilateHPipeline { return dilateHPipeline }
			guard let fn = library.makeFunction(name: "outlineDilateH") else {
				throw CompositorError.pipelineUnavailable("outlineDilateH")
			}
			let pipeline = try device.makeComputePipelineState(function: fn)
			dilateHPipeline = pipeline
			return pipeline
		}
	}

	func computePipelines(for kinds: DepthKinds) throws -> ComputePipelines {
		try lock.withLock {
			if let cached = computePipelines[kinds] { return cached }
			let constants = MTLFunctionConstantValues()
			var maskIsFloat = kinds.maskIsFloat, sceneIsFloat = kinds.sceneIsFloat
			constants.setConstantValue(&maskIsFloat, type: .bool, index: 0)
			constants.setConstantValue(&sceneIsFloat, type: .bool, index: 1)
			func make(_ name: String) throws -> any MTLComputePipelineState {
				do {
					let function = try library.makeFunction(name: name, constantValues: constants)
					return try device.makeComputePipelineState(function: function)
				} catch {
					Self.logger.error("Failed to build \(name, privacy: .public) pipeline: \(error.localizedDescription, privacy: .public)")
					throw CompositorError.pipelineUnavailable(name)
				}
			}
			let built = ComputePipelines(
				dilateFast2D: try make("outlineDilateFast2D"),
				dilateV: try make("outlineDilateV"),
				dilateTiled2D: try make("outlineDilateTiled2D"),
				composite: try make("outlineComposite")
			)
			computePipelines[kinds] = built
			return built
		}
	}

	func renderPipeline(for key: RenderKey) throws -> any MTLRenderPipelineState {
		try lock.withLock {
			if let cached = renderPipelines[key] { return cached }
			let constants = MTLFunctionConstantValues()
			var maskIsFloat = key.maskIsFloat, sceneIsFloat = key.sceneIsFloat
			constants.setConstantValue(&maskIsFloat, type: .bool, index: 0)
			constants.setConstantValue(&sceneIsFloat, type: .bool, index: 1)

			guard let vertexFn = library.makeFunction(name: "outlineFullscreenVertex") else {
				throw CompositorError.pipelineUnavailable("outlineFullscreenVertex")
			}
			let fragmentName: String
			switch key.mode {
			case .compositeFromSource: fragmentName = "outlineCompositeFragment"
			case .alphaBlendedOverlay: fragmentName = "outlineOverlayFragment"
			case .directAlphaBlendedOverlay: fragmentName = "outlineDirectOverlayFragment"
			}
			let fragmentFn: any MTLFunction
			do {
				fragmentFn = try library.makeFunction(name: fragmentName, constantValues: constants)
			} catch {
				Self.logger.error("Failed to specialize \(fragmentName, privacy: .public): \(error.localizedDescription, privacy: .public)")
				throw CompositorError.pipelineUnavailable(fragmentName)
			}

			let desc = MTLRenderPipelineDescriptor()
			desc.vertexFunction = vertexFn
			desc.fragmentFunction = fragmentFn
			desc.colorAttachments[0].pixelFormat = key.colorFormat
			if key.mode != .compositeFromSource {
				desc.colorAttachments[0].isBlendingEnabled = true
				desc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
				desc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
				desc.colorAttachments[0].rgbBlendOperation = .add
				desc.colorAttachments[0].sourceAlphaBlendFactor = .one
				desc.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
				desc.colorAttachments[0].alphaBlendOperation = .add
			}
			do {
				let pipeline = try device.makeRenderPipelineState(descriptor: desc)
				renderPipelines[key] = pipeline
				return pipeline
			} catch {
				Self.logger.error("Failed to build \(fragmentName, privacy: .public) render pipeline: \(error.localizedDescription, privacy: .public)")
				throw CompositorError.pipelineUnavailable(fragmentName)
			}
		}
	}

	/// Loads the package's compiled shaders, falling back to the main bundle's default library.
	private static func makeLibrary(device: any MTLDevice) -> (any MTLLibrary)? {
		do {
			return try device.makeDefaultLibrary(bundle: .module)
		} catch {
			logger.error("Failed to load shader library from package bundle: \(error.localizedDescription, privacy: .public). Falling back to the default library.")
		}
		if let library = device.makeDefaultLibrary(), library.functionNames.contains("outlineComposite") {
			return library
		}
		logger.error("No Metal library containing the outline shaders was found. Selection effects are disabled.")
		return nil
	}

	func defaultScratch(for queue: any MTLCommandQueue) -> SelectionScratch {
		lock.withLock {
			let key = ObjectIdentifier(queue)
			if let existing = queueScratches[key], existing.queue === queue {
				return existing.scratch
			}
			queueScratches = queueScratches.filter { $0.value.queue != nil }
			let created = SelectionScratch(device: device)
			queueScratches[key] = QueueScratch(queue: queue, scratch: created)
			return created
		}
	}

	func writableTarget(_ target: any MTLTexture) throws -> (texture: any MTLTexture, encodeSRGB: Bool) {
		if device.supportsFamily(.apple2) { return (target, false) }

		let viewFormat: MTLPixelFormat
		switch target.pixelFormat {
		case .bgra8Unorm_srgb: viewFormat = .bgra8Unorm
		case .rgba8Unorm_srgb: viewFormat = .rgba8Unorm
		default: return (target, false)
		}
		guard let view = target.makeTextureView(pixelFormat: viewFormat) else {
			let first = lock.withLock {
				defer { loggedSRGBViewFailure = true }
				return !loggedSRGBViewFailure
			}
			if first { Self.logger.error("Can't write the sRGB output texture on this GPU; selection effects skipped.") }
			throw CompositorError.unsupportedPixelFormat(texture: "target", format: target.pixelFormat)
		}
		return (view, true)
	}

	static func dispatch16x16(_ encoder: any MTLComputeCommandEncoder, w: Int, h: Int, pipeline: any MTLComputePipelineState? = nil) {
		let tg = MTLSize(width: 16, height: 16, depth: 1)
		let grid = MTLSize(width: (w + 15) / 16, height: (h + 15) / 16, depth: 1)
		encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
	}

	static func dispatch8x16(_ encoder: any MTLComputeCommandEncoder, w: Int, h: Int) {
		let tg = MTLSize(width: 8, height: 16, depth: 1)
		let grid = MTLSize(width: (w + 7) / 8, height: (h + 15) / 16, depth: 1)
		encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
	}
}
