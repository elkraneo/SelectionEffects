//
//  SelectionCompositor+Metal4.swift
//  SelectionEffects
//
//  Native Metal 4 encoding (MTL4CommandBuffer, MTL4ComputeCommandEncoder,
//  MTL4RenderCommandEncoder, MTL4ArgumentTable, MTL4Compiler).
//

#if os(macOS) || os(iOS)

import Foundation
import Metal

/// Host resource & residency bridge for native Metal 4 encoding.
///
/// Types like a frame lease that manage `MTLResidencySet` lifetime, object
/// retention until GPU feedback arrives, and `MTL4ArgumentTable` creation can
/// conform directly to this protocol.
@available(iOS 26.0, macOS 26.0, *)
public protocol Metal4ResourceContext {
	var commandBuffer: any MTL4CommandBuffer { get }
	func useAllocation(_ allocation: any MTLAllocation) throws
	func retainObject(_ object: AnyObject) throws
	func makeArgumentTable(descriptor: MTL4ArgumentTableDescriptor) throws -> any MTL4ArgumentTable
}

@available(iOS 26.0, macOS 26.0, *)
private final class Metal4FrameStorage: @unchecked Sendable {
	let dilateTable: any MTL4ArgumentTable
	let dilateVTable: any MTL4ArgumentTable
	let compositeTable: any MTL4ArgumentTable
	var residencySet: (any MTLResidencySet)?

	init(device: any MTLDevice) throws {
		let desc = MTL4ArgumentTableDescriptor()
		desc.maxBufferBindCount = 2
		desc.maxTextureBindCount = 9
		desc.initializeBindings = true
		desc.label = "SelectionEffects Metal 4"
		self.dilateTable = try device.makeArgumentTable(descriptor: desc)
		self.dilateVTable = try device.makeArgumentTable(descriptor: desc)
		self.compositeTable = try device.makeArgumentTable(descriptor: desc)
	}
}

@available(iOS 26.0, macOS 26.0, *)
private struct StandaloneMetal4Context: Metal4ResourceContext {
	let commandBuffer: any MTL4CommandBuffer
	let residencySet: any MTLResidencySet

	func useAllocation(_ allocation: any MTLAllocation) throws {
		residencySet.addAllocation(allocation)
	}

	func retainObject(_ object: AnyObject) throws {}

	func makeArgumentTable(descriptor: MTL4ArgumentTableDescriptor) throws -> any MTL4ArgumentTable {
		try commandBuffer.device.makeArgumentTable(descriptor: descriptor)
	}
}

@available(iOS 26.0, macOS 26.0, *)
extension SelectionScratch.Frame {
	fileprivate func metal4StorageObject(device: any MTLDevice) throws -> Metal4FrameStorage {
		if let existing = metal4Storage as? Metal4FrameStorage {
			return existing
		}
		let created = try Metal4FrameStorage(device: device)
		metal4Storage = created
		return created
	}
}

@available(iOS 26.0, macOS 26.0, *)
extension SelectionCompositor {

	// MARK: - Metal 4 Pipeline Preparation

	/// Compiles the Metal 4 compute (and optional render) pipelines off the
	/// frame path using `compiler`.
	public func prepare(
		maskDepthFormat: MTLPixelFormat?,
		sceneDepthFormat: MTLPixelFormat?,
		colorAttachmentFormat: MTLPixelFormat? = nil,
		compiler: any MTL4Compiler
	) async throws {
		guard device.supportsFamily(.metal4) else { throw CompositorError.metal4Unavailable }
		let mask = try maskDepthFormat.map { try Self.depthKind($0, name: "maskDepth") } ?? true
		let scene = try sceneDepthFormat.map { try Self.depthKind($0, name: "sceneDepth") } ?? mask
		let kinds = DepthKinds(maskIsFloat: mask, sceneIsFloat: scene)
		_ = try await metal4ComputePipelines(for: kinds, compiler: compiler)
		_ = try await metal4DilateHPipeline(compiler: compiler)
		if let colorAttachmentFormat {
			for mode in [RenderMode.compositeFromSource, .alphaBlendedOverlay, .directAlphaBlendedOverlay] {
				_ = try await metal4RenderPipeline(
					for: RenderKey(
						maskIsFloat: mask,
						sceneIsFloat: scene,
						colorFormat: colorAttachmentFormat,
						mode: mode
					),
					compiler: compiler
				)
			}
		}
	}

	// MARK: - Metal 4 Compute Encoding (source -> target)

	/// Encodes selection dilation and compositing onto `context.commandBuffer`.
	public func encode(
		context: any Metal4ResourceContext,
		scratch: SelectionScratch,
		source: any MTLTexture,
		target: any MTLTexture,
		mask: any MTLTexture,
		maskDepth: (any MTLTexture)? = nil,
		sceneDepth: (any MTLTexture)? = nil,
		objectIDs: (any MTLTexture)? = nil,
		styles: [Style],
		depth: DepthComparison = .standard,
		colorEncoding: ColorEncoding = .automatic
	) throws {
		try encodeCompute(
			context: context,
			scratch: scratch,
			source: source,
			target: target,
			mask: mask,
			maskDepth: maskDepth,
			sceneDepth: sceneDepth,
			objectIDs: objectIDs,
			styles: styles,
			depth: depth,
			colorEncoding: colorEncoding,
			unretainedCycle: false
		)
	}

	private func encodeCompute(
		context: any Metal4ResourceContext,
		scratch: SelectionScratch,
		source: any MTLTexture,
		target: any MTLTexture,
		mask: any MTLTexture,
		maskDepth: (any MTLTexture)?,
		sceneDepth: (any MTLTexture)?,
		objectIDs: (any MTLTexture)?,
		styles: [Style],
		depth: DepthComparison,
		colorEncoding: ColorEncoding,
		unretainedCycle: Bool
	) throws {
		guard device.supportsFamily(.metal4) else { throw CompositorError.metal4Unavailable }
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

		let output = try writableTarget(target)
		let plan = try preparePlan(
			scratch: scratch,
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
			unretainedCycle: unretainedCycle
		)

		let pipelines = try computePipelines(for: validated.depthKinds)
		let storage = try plan.frame.metal4StorageObject(device: device)

		try registerAllocations(
			context: context,
			plan: plan,
			mask: mask,
			maskDepth: validated.maskDepth,
			sceneDepth: validated.sceneDepth,
			objectIDs: validated.objectIDs,
			source: source,
			target: target
		)
		try context.retainObject(pipelines.composite)

		guard let encoder = context.commandBuffer.makeComputeCommandEncoder() else {
			throw CompositorError.encoderUnavailable
		}
		encoder.label = "SelectionEffects Metal 4"
		encoder.barrier(afterQueueStages: [.dispatch, .fragment, .blit], beforeStages: .dispatch, visibilityOptions: .device)

		if plan.dilateStrategy != .none {
			try encodeMetal4Dilation(
				into: encoder,
				context: context,
				storage: storage,
				plan: plan,
				pipelines: pipelines,
				mask: mask,
				maskDepth: validated.maskDepth,
				sceneDepth: validated.sceneDepth
			)
			encoder.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
		}

		let compTable = storage.compositeTable
		let baseAddress = plan.frame.parameters.gpuAddress
		compTable.setTexture(source.gpuResourceID, index: 0)
		compTable.setTexture(plan.frame.edge.gpuResourceID, index: 1)
		compTable.setTexture(output.texture.gpuResourceID, index: 2)
		compTable.setTexture(mask.gpuResourceID, index: 3)
		compTable.setTexture(validated.maskDepth.gpuResourceID, index: validated.depthKinds.maskIsFloat ? 6 : 4)
		compTable.setTexture(validated.sceneDepth.gpuResourceID, index: validated.depthKinds.sceneIsFloat ? 7 : 5)
		compTable.setTexture(validated.objectIDs.gpuResourceID, index: 8)
		compTable.setAddress(baseAddress, index: 0)
		compTable.setAddress(baseAddress + UInt64(plan.compositeParamsOffset), index: 1)

		encoder.setComputePipelineState(pipelines.composite)
		encoder.setArgumentTable(compTable)
		let compTG = MTLSize(width: 16, height: 16, depth: 1)
		let compGrid = MTLSize(width: (target.width + 15) / 16, height: (target.height + 15) / 16, depth: 1)
		encoder.dispatchThreadgroups(threadgroupsPerGrid: compGrid, threadsPerThreadgroup: compTG)
		encoder.barrier(afterStages: .dispatch, beforeQueueStages: [.dispatch, .fragment, .blit], visibilityOptions: .device)
		encoder.endEncoding()
	}

	/// Convenience overload for standalone `MTL4CommandBuffer` callers without a custom lease.
	public func encode(
		commandBuffer: any MTL4CommandBuffer,
		scratch: SelectionScratch,
		source: any MTLTexture,
		target: any MTLTexture,
		mask: any MTLTexture,
		maskDepth: (any MTLTexture)? = nil,
		sceneDepth: (any MTLTexture)? = nil,
		objectIDs: (any MTLTexture)? = nil,
		styles: [Style],
		depth: DepthComparison = .standard,
		colorEncoding: ColorEncoding = .automatic
	) throws {
		guard device.supportsFamily(.metal4) else { throw CompositorError.metal4Unavailable }
		let residency = try device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
		let ctx = StandaloneMetal4Context(commandBuffer: commandBuffer, residencySet: residency)
		try encodeCompute(
			context: ctx,
			scratch: scratch,
			source: source,
			target: target,
			mask: mask,
			maskDepth: maskDepth,
			sceneDepth: sceneDepth,
			objectIDs: objectIDs,
			styles: styles,
			depth: depth,
			colorEncoding: colorEncoding,
			unretainedCycle: true
		)
		residency.commit()
		commandBuffer.useResidencySet(residency)
	}

	// MARK: - Metal 4 Zero-Copy Render Pass

	/// Encodes dilation (when needed) and a full-screen fragment composite from
	/// `source` directly into `renderPassDescriptor`'s color attachment 0
	/// (for example a `CAMetalDrawable.texture`, eliminating `.shaderWrite` and
	/// trailing copy passes).
	public func encode(
		context: any Metal4ResourceContext,
		scratch: SelectionScratch,
		source: any MTLTexture,
		renderPassDescriptor: MTL4RenderPassDescriptor,
		mask: any MTLTexture,
		maskDepth: (any MTLTexture)? = nil,
		sceneDepth: (any MTLTexture)? = nil,
		objectIDs: (any MTLTexture)? = nil,
		styles: [Style],
		depth: DepthComparison = .standard,
		colorEncoding: ColorEncoding = .automatic
	) throws {
		try encodeRenderPass(
			context: context,
			scratch: scratch,
			source: source,
			renderPassDescriptor: renderPassDescriptor,
			mask: mask,
			maskDepth: maskDepth,
			sceneDepth: sceneDepth,
			objectIDs: objectIDs,
			styles: styles,
			depth: depth,
			colorEncoding: colorEncoding,
			unretainedCycle: false
		)
	}

	private func encodeRenderPass(
		context: any Metal4ResourceContext,
		scratch: SelectionScratch,
		source: any MTLTexture,
		renderPassDescriptor: MTL4RenderPassDescriptor,
		mask: any MTLTexture,
		maskDepth: (any MTLTexture)?,
		sceneDepth: (any MTLTexture)?,
		objectIDs: (any MTLTexture)?,
		styles: [Style],
		depth: DepthComparison,
		colorEncoding: ColorEncoding,
		unretainedCycle: Bool
	) throws {
		guard device.supportsFamily(.metal4) else { throw CompositorError.metal4Unavailable }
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

		let plan = try preparePlan(
			scratch: scratch,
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
			unretainedCycle: unretainedCycle
		)

		let storage = try plan.frame.metal4StorageObject(device: device)
		let renderPipeline = try renderPipeline(for: RenderKey(
			maskIsFloat: validated.depthKinds.maskIsFloat,
			sceneIsFloat: validated.depthKinds.sceneIsFloat,
			colorFormat: targetTexture.pixelFormat,
			mode: .compositeFromSource
		))

		try registerAllocations(
			context: context,
			plan: plan,
			mask: mask,
			maskDepth: validated.maskDepth,
			sceneDepth: validated.sceneDepth,
			objectIDs: validated.objectIDs,
			source: source,
			target: targetTexture
		)
		try context.retainObject(renderPipeline)

		if plan.dilateStrategy != .none {
			let pipelines = try computePipelines(for: validated.depthKinds)
			guard let compEnc = context.commandBuffer.makeComputeCommandEncoder() else {
				throw CompositorError.encoderUnavailable
			}
			compEnc.label = "SelectionEffects Metal 4 dilate"
			compEnc.barrier(afterQueueStages: [.dispatch, .fragment, .blit], beforeStages: .dispatch, visibilityOptions: .device)
			try encodeMetal4Dilation(
				into: compEnc,
				context: context,
				storage: storage,
				plan: plan,
				pipelines: pipelines,
				mask: mask,
				maskDepth: validated.maskDepth,
				sceneDepth: validated.sceneDepth
			)
			compEnc.barrier(afterStages: .dispatch, beforeQueueStages: .fragment, visibilityOptions: .device)
			compEnc.endEncoding()
		}

		let compTable = storage.compositeTable
		let baseAddress = plan.frame.parameters.gpuAddress
		compTable.setTexture(source.gpuResourceID, index: 0)
		compTable.setTexture(plan.frame.edge.gpuResourceID, index: 1)
		compTable.setTexture(mask.gpuResourceID, index: 3)
		compTable.setTexture(validated.maskDepth.gpuResourceID, index: validated.depthKinds.maskIsFloat ? 6 : 4)
		compTable.setTexture(validated.sceneDepth.gpuResourceID, index: validated.depthKinds.sceneIsFloat ? 7 : 5)
		compTable.setTexture(validated.objectIDs.gpuResourceID, index: 8)
		compTable.setAddress(baseAddress, index: 0)
		compTable.setAddress(baseAddress + UInt64(plan.compositeParamsOffset), index: 1)

		guard let renderEnc = context.commandBuffer.makeRenderCommandEncoder(descriptor: renderPassDescriptor) else {
			throw CompositorError.encoderUnavailable
		}
		renderEnc.label = "SelectionEffects Metal 4 composite pass"
		if plan.dilateStrategy == .none {
			renderEnc.barrier(afterQueueStages: [.dispatch, .fragment, .blit], beforeStages: .fragment, visibilityOptions: .device)
		}
		renderEnc.setRenderPipelineState(renderPipeline)
		renderEnc.setArgumentTable(compTable, stages: .fragment)
		renderEnc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 3)
		renderEnc.endEncoding()
	}

	/// Convenience overload for standalone `MTL4CommandBuffer` render-pass compositing.
	public func encode(
		commandBuffer: any MTL4CommandBuffer,
		scratch: SelectionScratch,
		source: any MTLTexture,
		renderPassDescriptor: MTL4RenderPassDescriptor,
		mask: any MTLTexture,
		maskDepth: (any MTLTexture)? = nil,
		sceneDepth: (any MTLTexture)? = nil,
		objectIDs: (any MTLTexture)? = nil,
		styles: [Style],
		depth: DepthComparison = .standard,
		colorEncoding: ColorEncoding = .automatic
	) throws {
		guard device.supportsFamily(.metal4) else { throw CompositorError.metal4Unavailable }
		let residency = try device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
		let ctx = StandaloneMetal4Context(commandBuffer: commandBuffer, residencySet: residency)
		try encodeRenderPass(
			context: ctx,
			scratch: scratch,
			source: source,
			renderPassDescriptor: renderPassDescriptor,
			mask: mask,
			maskDepth: maskDepth,
			sceneDepth: sceneDepth,
			objectIDs: objectIDs,
			styles: styles,
			depth: depth,
			colorEncoding: colorEncoding,
			unretainedCycle: true
		)
		residency.commit()
		commandBuffer.useResidencySet(residency)
	}

	// MARK: - Metal 4 In-Pass Alpha-Blended Overlay

	/// Step 1 for Metal 4 in-pass rendering: encodes the fast mask-resolution
	/// dilation into `context.commandBuffer` before you begin your render pass.
	public func prepareOverlay(
		context: any Metal4ResourceContext,
		scratch: SelectionScratch,
		targetSize: (width: Int, height: Int),
		mask: any MTLTexture,
		maskDepth: (any MTLTexture)? = nil,
		sceneDepth: (any MTLTexture)? = nil,
		objectIDs: (any MTLTexture)? = nil,
		styles: [Style],
		depth: DepthComparison = .standard,
		colorAttachmentFormat: MTLPixelFormat = .bgra8Unorm,
		colorEncoding: ColorEncoding = .automatic
	) throws -> PreparedOverlay {
		guard device.supportsFamily(.metal4) else { throw CompositorError.metal4Unavailable }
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

		let plan = try preparePlan(
			scratch: scratch,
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

		let storage = try plan.frame.metal4StorageObject(device: device)
		try registerAllocations(
			context: context,
			plan: plan,
			mask: mask,
			maskDepth: validated.maskDepth,
			sceneDepth: validated.sceneDepth,
			objectIDs: validated.objectIDs,
			source: nil,
			target: nil
		)

		if plan.dilateStrategy != .none {
			let pipelines = try computePipelines(for: validated.depthKinds)
			guard let compEnc = context.commandBuffer.makeComputeCommandEncoder() else {
				throw CompositorError.encoderUnavailable
			}
			compEnc.label = "SelectionEffects Metal 4 prepareOverlay"
			compEnc.barrier(afterQueueStages: [.dispatch, .fragment, .blit], beforeStages: .dispatch, visibilityOptions: .device)
			try encodeMetal4Dilation(
				into: compEnc,
				context: context,
				storage: storage,
				plan: plan,
				pipelines: pipelines,
				mask: mask,
				maskDepth: validated.maskDepth,
				sceneDepth: validated.sceneDepth
			)
			compEnc.barrier(afterStages: .dispatch, beforeQueueStages: .fragment, visibilityOptions: .device)
			compEnc.endEncoding()
		}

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

	/// Step 2 for Metal 4 in-pass rendering: draws the prepared selection overlay
	/// directly onto your active `MTL4RenderCommandEncoder` using hardware alpha
	/// blending (discarding non-effect pixels in tile memory).
	public func encodeOverlay(
		into encoder: any MTL4RenderCommandEncoder,
		context: any Metal4ResourceContext,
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
		try context.retainObject(pipeline)
		let storage = try overlay.scratchFrame.metal4StorageObject(device: device)
		let compTable = storage.compositeTable
		let baseAddress = overlay.scratchFrame.parameters.gpuAddress
		compTable.setTexture(overlay.scratchFrame.edge.gpuResourceID, index: 1)
		compTable.setTexture(overlay.mask.gpuResourceID, index: 3)
		compTable.setTexture(overlay.maskDepth.gpuResourceID, index: overlay.depthKinds.maskIsFloat ? 6 : 4)
		compTable.setTexture(overlay.sceneDepth.gpuResourceID, index: overlay.depthKinds.sceneIsFloat ? 7 : 5)
		compTable.setTexture(overlay.objectIDs.gpuResourceID, index: 8)
		compTable.setAddress(baseAddress, index: 0)
		compTable.setAddress(baseAddress + UInt64(overlay.compositeParamsOffset), index: 1)

		encoder.setRenderPipelineState(pipeline)
		encoder.setArgumentTable(compTable, stages: .fragment)
		encoder.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 3)
	}

	/// Single-pass direct alpha-blended overlay inside an open `MTL4RenderCommandEncoder`
	/// without a prior compute dilation pass. Ideal for thin half-res masks.
	public func encodeDirectOverlay(
		into encoder: any MTL4RenderCommandEncoder,
		context: any Metal4ResourceContext,
		scratch: SelectionScratch,
		targetSize: (width: Int, height: Int),
		mask: any MTLTexture,
		maskDepth: (any MTLTexture)? = nil,
		sceneDepth: (any MTLTexture)? = nil,
		objectIDs: (any MTLTexture)? = nil,
		styles: [Style],
		depth: DepthComparison = .standard,
		colorAttachmentFormat: MTLPixelFormat,
		colorEncoding: ColorEncoding = .automatic
	) throws {
		guard device.supportsFamily(.metal4) else { throw CompositorError.metal4Unavailable }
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

		let plan = try preparePlan(
			scratch: scratch,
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
			unretainedCycle: false,
			skipDilationAllocation: true
		)
		guard plan.hasAnyEffect else { return }

		let pipeline = try renderPipeline(for: RenderKey(
			maskIsFloat: validated.depthKinds.maskIsFloat,
			sceneIsFloat: validated.depthKinds.sceneIsFloat,
			colorFormat: colorAttachmentFormat,
			mode: .directAlphaBlendedOverlay
		))
		try registerAllocations(
			context: context,
			plan: plan,
			mask: mask,
			maskDepth: validated.maskDepth,
			sceneDepth: validated.sceneDepth,
			objectIDs: validated.objectIDs,
			source: nil,
			target: nil
		)
		try context.retainObject(pipeline)

		let storage = try plan.frame.metal4StorageObject(device: device)
		let compTable = storage.compositeTable
		let baseAddress = plan.frame.parameters.gpuAddress
		compTable.setTexture(mask.gpuResourceID, index: 3)
		compTable.setTexture(validated.maskDepth.gpuResourceID, index: validated.depthKinds.maskIsFloat ? 6 : 4)
		compTable.setTexture(validated.sceneDepth.gpuResourceID, index: validated.depthKinds.sceneIsFloat ? 7 : 5)
		compTable.setTexture(validated.objectIDs.gpuResourceID, index: 8)
		compTable.setAddress(baseAddress, index: 0)
		compTable.setAddress(baseAddress + UInt64(plan.compositeParamsOffset), index: 1)

		encoder.setRenderPipelineState(pipeline)
		encoder.setArgumentTable(compTable, stages: .fragment)
		encoder.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 3)
	}

	// MARK: - Internal Metal 4 Helpers

	private func registerAllocations(
		context: any Metal4ResourceContext,
		plan: ExecutionPlan,
		mask: any MTLTexture,
		maskDepth: any MTLTexture,
		sceneDepth: any MTLTexture,
		objectIDs: any MTLTexture,
		source: (any MTLTexture)?,
		target: (any MTLTexture)?
	) throws {
		try context.useAllocation(mask)
		try context.useAllocation(maskDepth)
		if sceneDepth !== maskDepth {
			try context.useAllocation(sceneDepth)
		}
		try context.useAllocation(objectIDs)
		if let source { try context.useAllocation(source) }
		if let target { try context.useAllocation(target) }
		try context.useAllocation(plan.frame.edge)
		if let separableH = plan.frame.separableH {
			try context.useAllocation(separableH)
		}
		try context.useAllocation(plan.frame.parameters)
		try context.retainObject(plan.frame)
	}

	private func encodeMetal4Dilation(
		into encoder: any MTL4ComputeCommandEncoder,
		context: any Metal4ResourceContext,
		storage: Metal4FrameStorage,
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
		let baseAddress = plan.frame.parameters.gpuAddress
		let dilateParamsAddress = baseAddress + UInt64(plan.dilateParamsOffset)

		switch plan.dilateStrategy {
		case .none:
			return

		case .fast2D, .tiled2D:
			let pipeline = plan.dilateStrategy == .fast2D ? pipelines.dilateFast2D : pipelines.dilateTiled2D
			try context.retainObject(pipeline)
			let table = storage.dilateTable
			table.setTexture(mask.gpuResourceID, index: 0)
			table.setTexture(plan.frame.edge.gpuResourceID, index: 1)
			table.setTexture(maskDepth.gpuResourceID, index: depthKinds.maskIsFloat ? 6 : 2)
			table.setTexture(sceneDepth.gpuResourceID, index: depthKinds.sceneIsFloat ? 7 : 3)
			table.setAddress(dilateParamsAddress, index: 0)
			table.setAddress(baseAddress, index: 1)

			encoder.setComputePipelineState(pipeline)
			encoder.setArgumentTable(table)
			let tg = MTLSize(width: 16, height: 16, depth: 1)
			let grid = MTLSize(width: (mw + 15) / 16, height: (mh + 15) / 16, depth: 1)
			encoder.dispatchThreadgroups(threadgroupsPerGrid: grid, threadsPerThreadgroup: tg)

		case .separableHV:
			guard let edgeH = plan.frame.separableH else {
				throw CompositorError.textureAllocationFailed
			}
			let dilateH = try dilateHPipelineState()
			try context.retainObject(dilateH)
			try context.retainObject(pipelines.dilateV)

			let hTable = storage.dilateTable
			hTable.setTexture(mask.gpuResourceID, index: 0)
			hTable.setTexture(edgeH.gpuResourceID, index: 1)
			hTable.setAddress(dilateParamsAddress, index: 0)
			hTable.setAddress(baseAddress, index: 1)

			encoder.setComputePipelineState(dilateH)
			encoder.setArgumentTable(hTable)
			let hTG = MTLSize(width: 16, height: 16, depth: 1)
			let hGrid = MTLSize(width: (mw + 15) / 16, height: (mh + 15) / 16, depth: 1)
			encoder.dispatchThreadgroups(threadgroupsPerGrid: hGrid, threadsPerThreadgroup: hTG)

			encoder.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)

			let vTable = storage.dilateVTable
			vTable.setTexture(mask.gpuResourceID, index: 0)
			vTable.setTexture(edgeH.gpuResourceID, index: 1)
			vTable.setTexture(plan.frame.edge.gpuResourceID, index: 4)
			vTable.setTexture(maskDepth.gpuResourceID, index: depthKinds.maskIsFloat ? 6 : 2)
			vTable.setTexture(sceneDepth.gpuResourceID, index: depthKinds.sceneIsFloat ? 7 : 3)
			vTable.setAddress(dilateParamsAddress, index: 0)
			vTable.setAddress(baseAddress, index: 1)

			encoder.setComputePipelineState(pipelines.dilateV)
			encoder.setArgumentTable(vTable)
			let vTG = MTLSize(width: 8, height: 16, depth: 1)
			let vGrid = MTLSize(width: (mw + 7) / 8, height: (mh + 15) / 16, depth: 1)
			encoder.dispatchThreadgroups(threadgroupsPerGrid: vGrid, threadsPerThreadgroup: vTG)
		}
	}

	private func metal4DilateHPipeline(compiler: any MTL4Compiler) async throws -> any MTLComputePipelineState {
		if let existing = cachedDilateHPipeline() { return existing }
		guard library.functionNames.contains("outlineDilateH") else {
			throw CompositorError.pipelineUnavailable("outlineDilateH")
		}
		let fn = MTL4LibraryFunctionDescriptor()
		fn.name = "outlineDilateH"
		fn.library = library
		let desc = MTL4ComputePipelineDescriptor()
		desc.computeFunctionDescriptor = fn
		let pipeline = try await compiler.makeComputePipelineState(descriptor: desc)
		return storeDilateHPipeline(pipeline)
	}

	private func metal4ComputePipelines(for kinds: DepthKinds, compiler: any MTL4Compiler) async throws -> ComputePipelines {
		if let existing = cachedComputePipelines(for: kinds) { return existing }
		let constants = MTLFunctionConstantValues()
		var maskIsFloat = kinds.maskIsFloat, sceneIsFloat = kinds.sceneIsFloat
		constants.setConstantValue(&maskIsFloat, type: .bool, index: 0)
		constants.setConstantValue(&sceneIsFloat, type: .bool, index: 1)

		func make(_ name: String) async throws -> any MTLComputePipelineState {
			guard library.functionNames.contains(name) else {
				throw CompositorError.pipelineUnavailable(name)
			}
			let base = MTL4LibraryFunctionDescriptor()
			base.name = name
			base.library = library
			let specialized = MTL4SpecializedFunctionDescriptor()
			specialized.functionDescriptor = base
			specialized.constantValues = constants
			let desc = MTL4ComputePipelineDescriptor()
			desc.computeFunctionDescriptor = specialized
			return try await compiler.makeComputePipelineState(descriptor: desc)
		}

		let built = ComputePipelines(
			dilateFast2D: try await make("outlineDilateFast2D"),
			dilateV: try await make("outlineDilateV"),
			dilateTiled2D: try await make("outlineDilateTiled2D"),
			composite: try await make("outlineComposite")
		)
		return storeComputePipelines(built, for: kinds)
	}

	private func metal4RenderPipeline(for key: RenderKey, compiler: any MTL4Compiler) async throws -> any MTLRenderPipelineState {
		if let existing = cachedRenderPipeline(for: key) { return existing }
		let constants = MTLFunctionConstantValues()
		var maskIsFloat = key.maskIsFloat, sceneIsFloat = key.sceneIsFloat
		constants.setConstantValue(&maskIsFloat, type: .bool, index: 0)
		constants.setConstantValue(&sceneIsFloat, type: .bool, index: 1)

		let vertexName = "outlineFullscreenVertex"
		let fragmentName: String
		switch key.mode {
		case .compositeFromSource: fragmentName = "outlineCompositeFragment"
		case .alphaBlendedOverlay: fragmentName = "outlineOverlayFragment"
		case .directAlphaBlendedOverlay: fragmentName = "outlineDirectOverlayFragment"
		}
		guard library.functionNames.contains(vertexName), library.functionNames.contains(fragmentName) else {
			throw CompositorError.pipelineUnavailable(fragmentName)
		}

		let vertexFn = MTL4LibraryFunctionDescriptor()
		vertexFn.name = vertexName
		vertexFn.library = library

		let fragBase = MTL4LibraryFunctionDescriptor()
		fragBase.name = fragmentName
		fragBase.library = library
		let fragSpecialized = MTL4SpecializedFunctionDescriptor()
		fragSpecialized.functionDescriptor = fragBase
		fragSpecialized.constantValues = constants

		let desc = MTL4RenderPipelineDescriptor()
		desc.vertexFunctionDescriptor = vertexFn
		desc.fragmentFunctionDescriptor = fragSpecialized
		desc.colorAttachments[0].pixelFormat = key.colorFormat
		if key.mode != .compositeFromSource {
			desc.colorAttachments[0].blendingState = .enabled
			desc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
			desc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
			desc.colorAttachments[0].rgbBlendOperation = .add
			desc.colorAttachments[0].sourceAlphaBlendFactor = .one
			desc.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
			desc.colorAttachments[0].alphaBlendOperation = .add
		}
		let built = try await compiler.makeRenderPipelineState(descriptor: desc)
		return storeRenderPipeline(built, for: key)
	}
}

#endif
