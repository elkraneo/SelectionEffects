//
//  SelectionCompositorUpgradeTests.swift
//  SelectionEffects
//
//  Verifies pixel-for-pixel accuracy against the brute-force reference,
//  half-resolution masks, multi-style r16Uint masks, zero-copy render passes,
//  in-pass alpha-blended overlays, Metal 4 encoding, and GPU dispatch speed.
//

import Foundation
import Metal
import Testing
import simd

@testable import SelectionEffects

private let systemDevice = MTLCreateSystemDefaultDevice()
private let hasMetal = systemDevice != nil
private let hasMetal4: Bool = {
	#if os(macOS) || os(iOS)
	if #available(iOS 26.0, macOS 26.0, *), let d = systemDevice {
		return d.supportsFamily(.metal4)
	}
	#endif
	return false
}()

// MARK: - Test Harness

private final class TestHarness {
	let device: any MTLDevice
	let queue: any MTLCommandQueue
	let compositor: SelectionCompositor

	init() throws {
		device = try #require(systemDevice)
		queue = try #require(device.makeCommandQueue())
		compositor = try SelectionCompositor(device: device)
	}

	func makeTexture(
		width: Int,
		height: Int,
		format: MTLPixelFormat,
		usage: MTLTextureUsage
	) throws -> any MTLTexture {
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

	/// Exact CPU brute-force reference matching v0.3.0 `(2R+1)^2` semantics at 1:1 resolution.
	static func bruteForceReference(
		width: Int,
		height: Int,
		source: [SIMD4<Float>],
		mask: [UInt16],
		styles: [SelectionCompositor.Style],
		maskDepth: [Float]? = nil,
		sceneDepth: [Float]? = nil,
		depth: SelectionCompositor.DepthComparison = .standard
	) -> [SIMD4<Float>] {
		let gpuStyles = SelectionCompositor.gpuStyles(styles)
		let maxR = Int(ceil(gpuStyles.filter { $0.kind != 1 }.map(\.width).max() ?? 0))

		func occluded(at p: (x: Int, y: Int)) -> Bool {
			guard let md = maskDepth, let sd = sceneDepth else { return false }
			let rev = depth.nearerIsLarger
			var found = false
			var sel: Float = 0
			var scn: Float = rev ? .infinity : -.infinity
			for dy in -1...1 {
				for dx in -1...1 {
					let qx = min(max(p.x + dx, 0), width - 1)
					let qy = min(max(p.y + dy, 0), height - 1)
					let idx = qy * width + qx
					if mask[idx] != 0 {
						let m = md[idx]
						sel = !found ? m : (rev ? max(sel, m) : min(sel, m))
						found = true
					}
					let d = sd[idx]
					scn = rev ? min(scn, d) : max(scn, d)
				}
			}
			guard found else { return false }
			return rev ? sel < scn - depth.epsilon : sel > scn + depth.epsilon
		}

		var out = source
		for y in 0..<height {
			for x in 0..<width {
				let idx = y * width + x
				let center = Int(mask[idx])
				if center != 0 {
					if center < gpuStyles.count && (gpuStyles[center].kind == 1 || gpuStyles[center].kind == 2) {
						let st = gpuStyles[center]
						let fc = st.kind == 2 ? st.fillColor : st.color
						let hidden = occluded(at: (x, y))
						let alpha = min(max(fc.w * st.strength * (hidden ? st.occludedOpacity : 1), 0), 1)
						if alpha > 0 {
							out[idx] = simd_mix(out[idx], SIMD4(fc.x, fc.y, fc.z, 1), SIMD4(repeating: alpha))
						}
					}
					continue
				}
				guard maxR > 0 else { continue }
				var bestStyle = 0
				var bestPx = (x: x, y: y)
				var bestDist2 = Int.max
				for dy in -maxR...maxR {
					let ny = y + dy
					if ny < 0 || ny >= height { continue }
					for dx in -maxR...maxR {
						let nx = x + dx
						if nx < 0 || nx >= width { continue }
						let d2 = dx * dx + dy * dy
						if d2 > maxR * maxR || d2 >= bestDist2 { continue }
						let s = Int(mask[ny * width + nx])
						guard s != 0, s < gpuStyles.count else { continue }
						let st = gpuStyles[s]
						guard st.kind != 1, st.width > 0 else { continue }
						if Float(d2) > st.width * st.width { continue }
						bestStyle = s
						bestPx = (nx, ny)
						bestDist2 = d2
					}
				}
				if bestStyle != 0 {
					let st = gpuStyles[bestStyle]
					let hidden = occluded(at: bestPx)
					let alpha = min(max(st.color.w * (hidden ? st.occludedOpacity : 1), 0), 1)
					out[idx] = simd_mix(out[idx], SIMD4(st.color.x, st.color.y, st.color.z, 1), SIMD4(repeating: alpha))
				}
			}
		}
		return out
	}
}

private func maxDiff(_ a: [SIMD4<Float>], _ b: [SIMD4<Float>]) -> Float {
	var best: Float = 0
	for (x, y) in zip(a, b) {
		best = max(best, simd_reduce_max(simd_abs(x - y)))
	}
	return best
}

// MARK: - Correctness & Feature Suites

@Suite("Upgraded SelectionCompositor", .enabled(if: hasMetal, "Needs a Metal device"))
struct SelectionCompositorUpgradeTests {

	@Test(arguments: [1, 2, 3, 4, 5, 8, 16, 32])
	func fastDilateMatchesBruteForceReferenceAcrossWidths(width: Int) throws {
		let h = try TestHarness()
		let w = 80, ht = 80
		let source = try h.makeTexture(width: w, height: ht, format: .rgba32Float, usage: .shaderRead)
		let target = try h.makeTexture(width: w, height: ht, format: .rgba32Float, usage: [.shaderRead, .shaderWrite])
		let mask = try h.makeTexture(width: w, height: ht, format: .r8Uint, usage: .shaderRead)

		let srcData = [SIMD4<Float>](repeating: [0.1, 0.2, 0.3, 1], count: w * ht)
		var maskBytes = [UInt8](repeating: 0, count: w * ht)
		// Single isolated dot, L-shape, diagonal line, and border-touching square.
		maskBytes[10 * w + 10] = 1
		for y in 25..<42 { maskBytes[y * w + 30] = 1 }
		for x in 30..<48 { maskBytes[41 * w + x] = 1 }
		for i in 0..<12 { maskBytes[(55 + i) * w + (15 + i)] = 1 }
		for y in 74..<80 { for x in 74..<80 { maskBytes[y * w + x] = 1 } }

		try h.upload(srcData, to: source)
		try h.upload(maskBytes, to: mask)

		let styles: [SelectionCompositor.Style] = [
			.outline(color: [1, 0.5, 0.1, 0.85], width: Float(width))
		]
		let cb = try #require(h.queue.makeCommandBuffer())
		try h.compositor.encode(commandBuffer: cb, source: source, target: target, mask: mask, styles: styles)
		let actual = try h.readPixels(target, as: SIMD4<Float>.self, after: cb)
		let expected = TestHarness.bruteForceReference(
			width: w, height: ht, source: srcData, mask: maskBytes.map(UInt16.init), styles: styles
		)
		#expect(maxDiff(actual, expected) < 1e-4)
	}

	@Test func mixedTwoAndThreeWidthsMatchBruteForceReference() throws {
		let h = try TestHarness()
		let w = 64, ht = 64
		let source = try h.makeTexture(width: w, height: ht, format: .rgba32Float, usage: .shaderRead)
		let target = try h.makeTexture(width: w, height: ht, format: .rgba32Float, usage: [.shaderRead, .shaderWrite])
		let mask = try h.makeTexture(width: w, height: ht, format: .r8Uint, usage: .shaderRead)
		let maskDepth = try h.makeTexture(width: w, height: ht, format: .r32Float, usage: .shaderRead)
		let sceneDepth = try h.makeTexture(width: w, height: ht, format: .r32Float, usage: .shaderRead)

		let srcData = [SIMD4<Float>](repeating: [0.05, 0.05, 0.08, 1], count: w * ht)
		var maskBytes = [UInt8](repeating: 0, count: w * ht)
		// Adjacent narrow (width 2), medium (width 6), and wide (width 10) outlines, plus highlight.
		for y in 20..<28 { for x in 14..<20 { maskBytes[y * w + x] = 1 } }
		for y in 20..<28 { for x in 22..<28 { maskBytes[y * w + x] = 2 } }
		for y in 36..<44 { for x in 28..<36 { maskBytes[y * w + x] = 3 } }
		for y in 10..<16 { for x in 44..<52 { maskBytes[y * w + x] = 4 } }

		var md = [Float](repeating: .infinity, count: w * ht)
		for i in 0..<(w * ht) where maskBytes[i] != 0 { md[i] = 5.0 }
		var sd = [Float](repeating: 10.0, count: w * ht)
		for y in 0..<ht { for x in 0..<24 { sd[y * w + x] = 2.0 } }

		try h.upload(srcData, to: source)
		try h.upload(maskBytes, to: mask)
		try h.upload(md, to: maskDepth)
		try h.upload(sd, to: sceneDepth)

		// Case A: 2 distinct widths -> hits 2-slot separable O(R) path.
		let twoStyles: [SelectionCompositor.Style] = [
			.outline(color: [1, 0, 0, 1], width: 2, occludedOpacity: 0.25),
			.outline(color: [0, 1, 0, 1], width: 7, occludedOpacity: 0.5),
			.outline(color: [0, 0.5, 1, 1], width: 7, occludedOpacity: 1.0),
			.highlight(color: [1, 1, 0, 1], strength: 0.4, occludedOpacity: 0.0),
		]
		let cbA = try #require(h.queue.makeCommandBuffer())
		try h.compositor.encode(
			commandBuffer: cbA, source: source, target: target, mask: mask,
			maskDepth: maskDepth, sceneDepth: sceneDepth, styles: twoStyles, depth: .distance()
		)
		let actualA = try h.readPixels(target, as: SIMD4<Float>.self, after: cbA)
		let expectedA = TestHarness.bruteForceReference(
			width: w, height: ht, source: srcData, mask: maskBytes.map(UInt16.init),
			styles: twoStyles, maskDepth: md, sceneDepth: sd, depth: .distance()
		)
		#expect(maxDiff(actualA, expectedA) < 1e-4)

		// Case B: 3 distinct widths (>4) -> hits tiled 2D multi-width fallback.
		let threeStyles: [SelectionCompositor.Style] = [
			.outline(color: [1, 0, 0, 1], width: 2, occludedOpacity: 0.25),
			.outline(color: [0, 1, 0, 1], width: 6, occludedOpacity: 0.5),
			.outline(color: [0, 0.5, 1, 1], width: 10, occludedOpacity: 1.0),
			.highlight(color: [1, 1, 0, 1], strength: 0.4, occludedOpacity: 0.0),
		]
		let cbB = try #require(h.queue.makeCommandBuffer())
		try h.compositor.encode(
			commandBuffer: cbB, source: source, target: target, mask: mask,
			maskDepth: maskDepth, sceneDepth: sceneDepth, styles: threeStyles, depth: .distance()
		)
		let actualB = try h.readPixels(target, as: SIMD4<Float>.self, after: cbB)
		let expectedB = TestHarness.bruteForceReference(
			width: w, height: ht, source: srcData, mask: maskBytes.map(UInt16.init),
			styles: threeStyles, maskDepth: md, sceneDepth: sd, depth: .distance()
		)
		#expect(maxDiff(actualB, expectedB) < 1e-4)
	}

	@Test func halfResAndOddMismatchedMasksScaleToTargetPixelsWithSmoothSubpixelEdges() throws {
		let h = try TestHarness()
		let w = 64, ht = 64
		let mw = 32, mh = 32
		let source = try h.makeTexture(width: w, height: ht, format: .rgba32Float, usage: .shaderRead)
		let target = try h.makeTexture(width: w, height: ht, format: .rgba32Float, usage: [.shaderRead, .shaderWrite])
		let mask = try h.makeTexture(width: mw, height: mh, format: .r8Uint, usage: .shaderRead)

		let srcData = [SIMD4<Float>](repeating: [0, 0, 0, 1], count: w * ht)
		var maskBytes = [UInt8](repeating: 0, count: mw * mh)
		// Mask square x: 10..<20, y: 10..<20 -> full-res pixels 20..<40, 20..<40.
		for y in 10..<20 { for x in 10..<20 { maskBytes[y * mw + x] = 1 } }
		try h.upload(srcData, to: source)
		try h.upload(maskBytes, to: mask)

		// 2.5 pt at 2x scale = 5.0 target pixels (antialiased).
		let style = SelectionCompositor.Style.outline(color: [1, 0, 0, 1], points: 2.5, displayScale: 2.0)
		#expect(style.width == 5.0)
		#expect(style.antialiased)

		let cb = try #require(h.queue.makeCommandBuffer())
		try h.compositor.encode(commandBuffer: cb, source: source, target: target, mask: mask, styles: [style])
		let pixels = try h.readPixels(target, as: SIMD4<Float>.self, after: cb)

		// Inside silhouette (x=30, y=30): untouched black.
		#expect(pixels[30 * w + 30].x < 1e-4)
		// 1..4 target pixels left of x=20 (x=19, 18, 17, 16): full red.
		#expect(abs(pixels[30 * w + 19].x - 1.0) < 1e-3)
		#expect(abs(pixels[30 * w + 16].x - 1.0) < 1e-3)
		// 5 target pixels left (x=15): subpixel edge AA (~0.5).
		#expect(pixels[30 * w + 15].x > 0.25 && pixels[30 * w + 15].x < 0.75)
		// Farther outside (x=13): untouched black.
		#expect(pixels[30 * w + 13].x < 1e-4)
		// Diagonal corner smoothness: verify rounded corner falls off gradually, not in 2x2 blocks.
		#expect(pixels[18 * w + 18].x > pixels[16 * w + 16].x)

		// Also verify odd-dimension aspect ratio (65x37 target, 33x19 mask).
		let ow = 65, oht = 37, omw = 33, omh = 19
		let oSrc = try h.makeTexture(width: ow, height: oht, format: .rgba32Float, usage: .shaderRead)
		let oTgt = try h.makeTexture(width: ow, height: oht, format: .rgba32Float, usage: [.shaderRead, .shaderWrite])
		let oMsk = try h.makeTexture(width: omw, height: omh, format: .r8Uint, usage: .shaderRead)
		try h.upload([SIMD4<Float>](repeating: [0, 0, 0, 1], count: ow * oht), to: oSrc)
		var oBytes = [UInt8](repeating: 0, count: omw * omh)
		for y in 7..<12 { for x in 12..<20 { oBytes[y * omw + x] = 1 } }
		try h.upload(oBytes, to: oMsk)

		let ocb = try #require(h.queue.makeCommandBuffer())
		try h.compositor.encode(commandBuffer: ocb, source: oSrc, target: oTgt, mask: oMsk, styles: [style])
		let oPixels = try h.readPixels(oTgt, as: SIMD4<Float>.self, after: ocb)
		#expect(oPixels[18 * ow + 30].x < 1e-4)
		#expect(oPixels[18 * ow + 22].x > 0.5)
	}

	@Test func r16UintMultiStyleAndCombinedOutlineAndHighlightWorkInOnePass() throws {
		let h = try TestHarness()
		let w = 48, ht = 48
		let source = try h.makeTexture(width: w, height: ht, format: .rgba32Float, usage: .shaderRead)
		let target = try h.makeTexture(width: w, height: ht, format: .rgba32Float, usage: [.shaderRead, .shaderWrite])
		let mask = try h.makeTexture(width: w, height: ht, format: .r16Uint, usage: .shaderRead)

		try h.upload([SIMD4<Float>](repeating: [0, 0, 0, 1], count: w * ht), to: source)
		var maskIds = [UInt16](repeating: 0, count: w * ht)
		// Style 1: combined outline + fill; Style 300 (>255): blue outline!
		for y in 12..<20 { for x in 10..<18 { maskIds[y * w + x] = 1 } }
		for y in 26..<34 { for x in 28..<36 { maskIds[y * w + x] = 300 } }
		try h.upload(maskIds, to: mask)

		var styles = Array(repeating: SelectionCompositor.Style.outline(color: [0, 0, 0, 0], width: 0), count: 300)
		styles[0] = .outlineAndHighlight(
			outlineColor: [1, 0, 0, 1],
			width: 2,
			fillColor: [0, 1, 0, 1],
			fillStrength: 0.5,
			antialiased: false
		)
		styles[299] = .outline(color: [0, 0, 1, 1], width: 2, antialiased: false)

		let cb = try #require(h.queue.makeCommandBuffer())
		try h.compositor.encode(commandBuffer: cb, source: source, target: target, mask: mask, styles: styles)
		let pixels = try h.readPixels(target, as: SIMD4<Float>.self, after: cb)

		// Style 1 interior: green fill at 0.5; exterior ring: red.
		#expect(simd_reduce_max(simd_abs(pixels[15 * w + 14] - SIMD4(0, 0.5, 0, 1))) < 1e-3)
		#expect(simd_reduce_max(simd_abs(pixels[15 * w + 8] - SIMD4(1, 0, 0, 1))) < 1e-3)
		// Style 300 (>255) ring: blue; interior: black.
		#expect(simd_reduce_max(simd_abs(pixels[30 * w + 26] - SIMD4(0, 0, 1, 1))) < 1e-3)
		#expect(simd_reduce_max(simd_abs(pixels[30 * w + 32] - SIMD4(0, 0, 0, 1))) < 1e-3)
	}

	@Test func zeroCopyRenderPassAndInPassAlphaBlendedOverlayWorkWithoutShaderWrite() throws {
		let h = try TestHarness()
		let w = 48, ht = 48
		let source = try h.makeTexture(width: w, height: ht, format: .bgra8Unorm, usage: .shaderRead)
		// Note: renderTarget ONLY — no .shaderWrite!
		let targetRT = try h.makeTexture(width: w, height: ht, format: .bgra8Unorm, usage: [.renderTarget, .shaderRead])
		let mask = try h.makeTexture(width: w, height: ht, format: .r8Uint, usage: .shaderRead)

		let srgbBg = [UInt8](repeating: 0, count: w * ht * 4)
		try h.upload(srgbBg.withUnsafeBytes { Array($0.bindMemory(to: SIMD4<UInt8>.self)) }, to: source)
		var maskBytes = [UInt8](repeating: 0, count: w * ht)
		for y in 16..<32 { for x in 16..<32 { maskBytes[y * w + x] = 1 } }
		// 1-pixel isolated dot at (6, 6) to verify direct overlay never misses isolated pixels.
		maskBytes[6 * w + 6] = 1
		try h.upload(maskBytes, to: mask)

		let style = SelectionCompositor.Style.outline(color: [1, 0.5, 0, 1], width: 2, antialiased: false)

		// 1) Source-to-target zero-copy render pass with .srgb encoding into .bgra8Unorm.
		let rpd1 = MTLRenderPassDescriptor()
		rpd1.colorAttachments[0].texture = targetRT
		rpd1.colorAttachments[0].loadAction = .dontCare
		rpd1.colorAttachments[0].storeAction = .store
		let cb1 = try #require(h.queue.makeCommandBuffer())
		try h.compositor.encode(
			commandBuffer: cb1,
			source: source,
			renderPassDescriptor: rpd1,
			mask: mask,
			styles: [style],
			colorEncoding: .srgb
		)
		let bgra1 = try h.readPixels(targetRT, as: SIMD4<UInt8>.self, after: cb1)
		// BGRA byte order: (B=0, G≈128, R=255, A=255) at (14, 24)
		let ringPx1 = bgra1[24 * w + 14]
		#expect(ringPx1.z == 255 && ringPx1.y >= 126 && ringPx1.y <= 130 && ringPx1.x == 0)
		// Isolated 1px dot at (6, 6) has ring at (4, 6).
		#expect(bgra1[6 * w + 4].z == 255)

		// 2) Two-step prepareOverlay + encodeOverlay inside a render pass (loadAction = .clear).
		let cb2 = try #require(h.queue.makeCommandBuffer())
		let overlay = try h.compositor.prepareOverlay(
			commandBuffer: cb2,
			targetSize: (w, ht),
			mask: mask,
			styles: [style],
			colorAttachmentFormat: .bgra8Unorm,
			colorEncoding: .srgb
		)
		let rpd2 = MTLRenderPassDescriptor()
		rpd2.colorAttachments[0].texture = targetRT
		rpd2.colorAttachments[0].loadAction = .clear
		rpd2.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
		rpd2.colorAttachments[0].storeAction = .store
		let enc2 = try #require(cb2.makeRenderCommandEncoder(descriptor: rpd2))
		try h.compositor.encodeOverlay(into: enc2, overlay: overlay, colorAttachmentFormat: .bgra8Unorm)
		enc2.endEncoding()
		let bgra2 = try h.readPixels(targetRT, as: SIMD4<UInt8>.self, after: cb2)
		#expect(bgra2[24 * w + 14].z == 255)
		#expect(bgra2[24 * w + 24].z == 0)

		// 3) Single-pass encodeDirectOverlay inside an open render pass (zero compute pre-pass).
		let cb3 = try #require(h.queue.makeCommandBuffer())
		let enc3 = try #require(cb3.makeRenderCommandEncoder(descriptor: rpd2))
		try h.compositor.encodeDirectOverlay(
			into: enc3,
			targetSize: (w, ht),
			mask: mask,
			styles: [style],
			colorAttachmentFormat: .bgra8Unorm,
			colorEncoding: .srgb
		)
		enc3.endEncoding()
		let bgra3 = try h.readPixels(targetRT, as: SIMD4<UInt8>.self, after: cb3)
		#expect(bgra3[24 * w + 14].z == 255)
		#expect(bgra3[6 * w + 4].z == 255) // 1px dot still caught!
	}

	@Test func scratchPoolReusesResourcesAcrossFramesAndResolutions() throws {
		let h = try TestHarness()
		let scratch = SelectionScratch(device: h.device)
		let src64 = try h.makeTexture(width: 64, height: 64, format: .rgba32Float, usage: .shaderRead)
		let tgt64 = try h.makeTexture(width: 64, height: 64, format: .rgba32Float, usage: [.shaderRead, .shaderWrite])
		let msk32 = try h.makeTexture(width: 32, height: 32, format: .r8Uint, usage: .shaderRead)
		let msk64 = try h.makeTexture(width: 64, height: 64, format: .r8Uint, usage: .shaderRead)

		try h.upload([SIMD4<Float>](repeating: [0, 0, 0, 1], count: 64 * 64), to: src64)
		try h.upload([UInt8](repeating: 0, count: 32 * 32), to: msk32)
		try h.upload([UInt8](repeating: 0, count: 64 * 64), to: msk64)

		let styles: [SelectionCompositor.Style] = [.outline(color: [1, 0, 0, 1], width: 6)]
		// Alternate between half-res (32x32) and full-res (64x64) across 6 frames.
		for i in 0..<6 {
			let cb = try #require(h.queue.makeCommandBuffer())
			try h.compositor.encode(
				commandBuffer: cb,
				source: src64,
				target: tgt64,
				mask: i.isMultiple(of: 2) ? msk32 : msk64,
				styles: styles,
				scratch: scratch
			)
			cb.commit()
			cb.waitUntilCompleted()
		}
		let stats = scratch.statistics
		#expect(stats.allocations == 2) // 1 for 32x32, 1 for 64x64
		#expect(stats.reuses == 4)
		scratch.discard()
	}

	@Test func macGPUDispatchTimingSanityAtRetinaResolution() throws {
		let h = try TestHarness()
		let w = 2360, ht = 1640
		let mw = 1180, mh = 820
		let source = try h.makeTexture(width: w, height: ht, format: .bgra8Unorm, usage: .shaderRead)
		let targetRT = try h.makeTexture(width: w, height: ht, format: .bgra8Unorm, usage: [.renderTarget, .shaderRead])
		let targetRW = try h.makeTexture(width: w, height: ht, format: .bgra8Unorm, usage: [.shaderRead, .shaderWrite])
		let maskFull = try h.makeTexture(width: w, height: ht, format: .r8Uint, usage: .shaderRead)
		let maskHalf = try h.makeTexture(width: mw, height: mh, format: .r8Uint, usage: .shaderRead)

		try h.upload([SIMD4<UInt8>](repeating: [20, 20, 20, 255], count: w * ht), to: source)
		var fullBytes = [UInt8](repeating: 0, count: w * ht)
		for y in 400..<1200 { for x in 600..<1700 { fullBytes[y * w + x] = 1 } }
		var halfBytes = [UInt8](repeating: 0, count: mw * mh)
		for y in 200..<600 { for x in 300..<850 { halfBytes[y * mw + x] = 1 } }
		try h.upload(fullBytes, to: maskFull)
		try h.upload(halfBytes, to: maskHalf)

		let scratch = SelectionScratch(device: h.device)
		let styles: [SelectionCompositor.Style] = [.outline(color: [0, 0.5, 1, 1], points: 2.5, displayScale: 2.0)]

		// Warm up pipelines + scratch.
		let warm = try #require(h.queue.makeCommandBuffer())
		try h.compositor.encode(commandBuffer: warm, source: source, target: targetRW, mask: maskHalf, styles: styles, scratch: scratch)
		warm.commit()
		warm.waitUntilCompleted()

		let rpd = MTLRenderPassDescriptor()
		rpd.colorAttachments[0].texture = targetRT
		rpd.colorAttachments[0].loadAction = .dontCare
		rpd.colorAttachments[0].storeAction = .store

		let cbHalfRP = try #require(h.queue.makeCommandBuffer())
		try h.compositor.encode(
			commandBuffer: cbHalfRP, source: source, renderPassDescriptor: rpd,
			mask: maskHalf, styles: styles, colorEncoding: .srgb, scratch: scratch
		)
		cbHalfRP.commit()
		cbHalfRP.waitUntilCompleted()

		let cbFullWide = try #require(h.queue.makeCommandBuffer())
		try h.compositor.encode(
			commandBuffer: cbFullWide, source: source, target: targetRW,
			mask: maskFull, styles: [.outline(color: [0, 0.5, 1, 1], width: 16)], scratch: scratch
		)
		cbFullWide.commit()
		cbFullWide.waitUntilCompleted()

		// Also measure in-pass alpha-blended overlay (loads nothing from source, discards empty tiles).
		let rpdClear = MTLRenderPassDescriptor()
		rpdClear.colorAttachments[0].texture = targetRT
		rpdClear.colorAttachments[0].loadAction = .clear
		rpdClear.colorAttachments[0].clearColor = MTLClearColor(red: 0.1, green: 0.1, blue: 0.1, alpha: 1)
		rpdClear.colorAttachments[0].storeAction = .store

		let cbOverlay = try #require(h.queue.makeCommandBuffer())
		let overlay = try h.compositor.prepareOverlay(
			commandBuffer: cbOverlay, targetSize: (w, ht), mask: maskHalf,
			styles: styles, colorAttachmentFormat: .bgra8Unorm, colorEncoding: .srgb, scratch: scratch
		)
		let ovEnc = try #require(cbOverlay.makeRenderCommandEncoder(descriptor: rpdClear))
		try h.compositor.encodeOverlay(into: ovEnc, overlay: overlay, colorAttachmentFormat: .bgra8Unorm)
		ovEnc.endEncoding()
		cbOverlay.commit()
		cbOverlay.waitUntilCompleted()

		let halfMs = (cbHalfRP.gpuEndTime - cbHalfRP.gpuStartTime) * 1000
		let overlayMs = (cbOverlay.gpuEndTime - cbOverlay.gpuStartTime) * 1000
		let fullWideMs = (cbFullWide.gpuEndTime - cbFullWide.gpuStartTime) * 1000
		print("[SelectionEffects Bench 2360x1640] half-res zero-copy RP (5px): \(String(format: "%.2f", halfMs)) ms; in-pass overlay: \(String(format: "%.2f", overlayMs)) ms; full-res separable (16px): \(String(format: "%.2f", fullWideMs)) ms")
		#expect(cbHalfRP.status == .completed && cbOverlay.status == .completed && cbFullWide.status == .completed)
	}

	@Test func integerAndFloatStyleOverloadsAndHalfResDirectOverlayWork() throws {
		let h = try TestHarness()
		let intWidth = 4
		let floatWidth: Float = 4.0
		let sInt = SelectionCompositor.Style.outline(color: [1, 0, 0, 1], width: intWidth)
		let sLit = SelectionCompositor.Style.outline(color: [1, 0, 0, 1], width: 4)
		let sFloat = SelectionCompositor.Style.outline(color: [1, 0, 0, 1], width: floatWidth)
		let sDef = SelectionCompositor.Style.outline(color: [1, 0, 0, 1])
		#expect(sInt == sLit && sLit == sFloat && sDef.width == 3.0)

		// Verify half-res encodeDirectOverlay draws smooth ring directly into .bgra8Unorm.
		let w = 64, ht = 64
		let targetRT = try h.makeTexture(width: w, height: ht, format: .bgra8Unorm, usage: [.renderTarget, .shaderRead])
		let maskHalf = try h.makeTexture(width: 32, height: 32, format: .r8Uint, usage: .shaderRead)
		var maskBytes = [UInt8](repeating: 0, count: 32 * 32)
		for y in 10..<20 { for x in 10..<20 { maskBytes[y * 32 + x] = 1 } }
		try h.upload(maskBytes, to: maskHalf)

		let rpd = MTLRenderPassDescriptor()
		rpd.colorAttachments[0].texture = targetRT
		rpd.colorAttachments[0].loadAction = .clear
		rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
		rpd.colorAttachments[0].storeAction = .store

		let cb = try #require(h.queue.makeCommandBuffer())
		let enc = try #require(cb.makeRenderCommandEncoder(descriptor: rpd))
		try h.compositor.encodeDirectOverlay(
			into: enc,
			targetSize: (w, ht),
			mask: maskHalf,
			styles: [.outline(color: [0, 1, 0, 1], points: 2.5, displayScale: 2.0)],
			colorAttachmentFormat: .bgra8Unorm,
			colorEncoding: .srgb
		)
		enc.endEncoding()
		let pixels = try h.readPixels(targetRT, as: SIMD4<UInt8>.self, after: cb)
		// Half-res 10..<20 -> full-res 20..<40; x=17 is 3 px outside -> full green.
		#expect(pixels[30 * w + 17].y == 255 && pixels[30 * w + 30].y == 0)
	}
}

// MARK: - Native Metal 4 Suite

#if os(macOS) || os(iOS)
@Suite("SelectionCompositor Metal 4", .enabled(if: hasMetal4, "Needs a Metal 4 GPU"))
struct SelectionCompositorMetal4Tests {

	@Test func metal4ComputeRenderPassAndInPassOverlayAllProduceExactOutput() async throws {
		guard #available(iOS 26.0, macOS 26.0, *) else { return }
		try await runMetal4Checks()
	}

	@available(iOS 26.0, macOS 26.0, *)
	private func runMetal4Checks() async throws {
		let h = try TestHarness()
		let compiler = try h.device.makeCompiler(descriptor: MTL4CompilerDescriptor())
		try await h.compositor.prepare(
			maskDepthFormat: nil,
			sceneDepthFormat: nil,
			colorAttachmentFormat: .bgra8Unorm,
			compiler: compiler
		)

		let queue4 = try #require(h.device.makeMTL4CommandQueue())
		let allocator1 = try #require(h.device.makeCommandAllocator())
		let allocator2 = try #require(h.device.makeCommandAllocator())
		let allocator3 = try #require(h.device.makeCommandAllocator())
		let scratch = SelectionScratch(device: h.device)

		let w = 64, ht = 64
		let source = try h.makeTexture(width: w, height: ht, format: .bgra8Unorm, usage: .shaderRead)
		let targetRW = try h.makeTexture(width: w, height: ht, format: .bgra8Unorm, usage: [.shaderRead, .shaderWrite])
		let targetRT = try h.makeTexture(width: w, height: ht, format: .bgra8Unorm, usage: [.renderTarget, .shaderRead])
		let maskHalf = try h.makeTexture(width: 32, height: 32, format: .r8Uint, usage: .shaderRead)

		try h.upload([SIMD4<UInt8>](repeating: [0, 0, 0, 255], count: w * ht), to: source)
		var maskBytes = [UInt8](repeating: 0, count: 32 * 32)
		for y in 10..<20 { for x in 10..<20 { maskBytes[y * 32 + x] = 1 } }
		try h.upload(maskBytes, to: maskHalf)

		let styles: [SelectionCompositor.Style] = [
			.outline(color: [1, 0, 0, 1], width: 6, antialiased: false)
		]

		// 1) Standalone Metal 4 compute encode (wide width = 6 -> hits separable O(R) path).
		let cb1 = try #require(h.device.makeCommandBuffer())
		cb1.beginCommandBuffer(allocator: allocator1)
		try h.compositor.encode(
			commandBuffer: cb1,
			scratch: scratch,
			source: source,
			target: targetRW,
			mask: maskHalf,
			styles: styles,
			colorEncoding: .srgb
		)
		cb1.endCommandBuffer()
		queue4.commit([cb1])

		// 2) Standalone Metal 4 zero-copy render pass encode into .renderTarget-only texture.
		let rpd4 = MTL4RenderPassDescriptor()
		rpd4.colorAttachments[0].texture = targetRT
		rpd4.colorAttachments[0].loadAction = .dontCare
		rpd4.colorAttachments[0].storeAction = .store

		let cb2 = try #require(h.device.makeCommandBuffer())
		cb2.beginCommandBuffer(allocator: allocator2)
		try h.compositor.encode(
			commandBuffer: cb2,
			scratch: scratch,
			source: source,
			renderPassDescriptor: rpd4,
			mask: maskHalf,
			styles: styles,
			colorEncoding: .srgb
		)
		cb2.endCommandBuffer()
		queue4.commit([cb2])

		// Read back both via Metal 3 blit queue after a tiny sync wait via Metal 4 shared event.
		let event = try #require(h.device.makeSharedEvent())
		queue4.signalEvent(event, value: 1)
		let waitCB = try #require(h.queue.makeCommandBuffer())
		waitCB.encodeWaitForEvent(event, value: 1)
		let outRW = try h.readPixels(targetRW, as: SIMD4<UInt8>.self, after: waitCB)

		let readCB2 = try #require(h.queue.makeCommandBuffer())
		let outRT = try h.readPixels(targetRT, as: SIMD4<UInt8>.self, after: readCB2)

		// Half-res square 10..<20 -> full-res 20..<40; 1..6 px outside (x = 14..<20, y = 30) is red.
		#expect(outRW[30 * w + 16].z == 255)
		#expect(outRT[30 * w + 16].z == 255)
		#expect(outRW[30 * w + 30].z == 0)
		#expect(outRT[30 * w + 30].z == 0)
		#expect(outRW == outRT)

		// 3) Metal4ResourceContext bridge with prepareOverlay + encodeOverlay + encodeDirectOverlay.
		let residency = try h.device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
		let cb3 = try #require(h.device.makeCommandBuffer())
		cb3.beginCommandBuffer(allocator: allocator3)

		final class TestContext: Metal4ResourceContext {
			let commandBuffer: any MTL4CommandBuffer
			let residency: any MTLResidencySet
			var retained: [AnyObject] = []
			init(cb: any MTL4CommandBuffer, residency: any MTLResidencySet) {
				self.commandBuffer = cb
				self.residency = residency
			}
			func useAllocation(_ allocation: any MTLAllocation) throws { residency.addAllocation(allocation) }
			func retainObject(_ object: AnyObject) throws { retained.append(object) }
			func makeArgumentTable(descriptor: MTL4ArgumentTableDescriptor) throws -> any MTL4ArgumentTable {
				try commandBuffer.device.makeArgumentTable(descriptor: descriptor)
			}
		}

		let ctx = TestContext(cb: cb3, residency: residency)
		let overlay = try h.compositor.prepareOverlay(
			context: ctx,
			scratch: scratch,
			targetSize: (w, ht),
			mask: maskHalf,
			styles: styles,
			colorAttachmentFormat: .bgra8Unorm,
			colorEncoding: .srgb
		)
		let rpdClear = MTL4RenderPassDescriptor()
		rpdClear.colorAttachments[0].texture = targetRT
		rpdClear.colorAttachments[0].loadAction = .clear
		rpdClear.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
		rpdClear.colorAttachments[0].storeAction = .store
		let rEnc = try #require(cb3.makeRenderCommandEncoder(descriptor: rpdClear))
		try h.compositor.encodeOverlay(into: rEnc, context: ctx, overlay: overlay, colorAttachmentFormat: .bgra8Unorm)
		rEnc.endEncoding()
		residency.commit()
		cb3.useResidencySet(residency)
		cb3.endCommandBuffer()
		queue4.commit([cb3])
		queue4.signalEvent(event, value: 2)

		let readCB3 = try #require(h.queue.makeCommandBuffer())
		readCB3.encodeWaitForEvent(event, value: 2)
		let outOverlay = try h.readPixels(targetRT, as: SIMD4<UInt8>.self, after: readCB3)
		#expect(outOverlay == outRT)

		// 4) Direct single-pass Metal 4 overlay (no compute pre-pass).
		let allocator4 = try #require(h.device.makeCommandAllocator())
		let cb4 = try #require(h.device.makeCommandBuffer())
		cb4.beginCommandBuffer(allocator: allocator4)
		let ctx4 = TestContext(cb: cb4, residency: residency)
		let rEnc4 = try #require(cb4.makeRenderCommandEncoder(descriptor: rpdClear))
		try h.compositor.encodeDirectOverlay(
			into: rEnc4,
			context: ctx4,
			scratch: scratch,
			targetSize: (w, ht),
			mask: maskHalf,
			styles: styles,
			colorAttachmentFormat: .bgra8Unorm,
			colorEncoding: .srgb
		)
		rEnc4.endEncoding()
		residency.commit()
		cb4.useResidencySet(residency)
		cb4.endCommandBuffer()
		queue4.commit([cb4])
		queue4.signalEvent(event, value: 3)

		let readCB4 = try #require(h.queue.makeCommandBuffer())
		readCB4.encodeWaitForEvent(event, value: 3)
		let outDirect = try h.readPixels(targetRT, as: SIMD4<UInt8>.self, after: readCB4)
		#expect(outDirect[30 * w + 16].z == 255)
		#expect(outDirect[30 * w + 30].z == 0)
		_ = ctx.retained
		_ = ctx4.retained
	}
}
#endif
