//
//  main.swift
//  SelectionEffectsBench
//
//  Reproducible Apple Silicon GPU benchmark & visual comparison runner for
//  SelectionEffects 0.4.0:
//   - Measures 0.3.0 (2R+1)^2 brute-force vs 0.4.0 O(R) tile-skipped vs
//     0.4.0 0.5x mask + encodeOverlay(into:) with real GPU timestamps and
//     Metal allocatedSize memory accounting.
//   - Renders a 400%-zoomed side-by-side PNG comparing naive 0.5x mask
//     upsampling against 0.4.0's 2x2 sub-pixel box-SDF corner evaluation.
//   - Renders a dark-mode benchmark comparison chart PNG from the real run.
//

import CoreGraphics
import CoreText
import Foundation
import ImageIO
import Metal
import SelectionEffects
import UniformTypeIdentifiers
import simd

// MARK: - CLI Options

struct BenchConfig {
	var outputDir: URL
	var iterations: Int = 40
	var warmup: Int = 8
	var width: Int = 2360
	var height: Int = 1640
	var cornersOnly: Bool = false
}

func parseArgs() -> BenchConfig {
	var outPath = "Docs"
	var iterations = 40
	var warmup = 8
	var cornersOnly = false
	var i = 1
	let args = CommandLine.arguments
	while i < args.count {
		switch args[i] {
		case "--out":
			if i + 1 < args.count { outPath = args[i + 1]; i += 1 }
		case "--iterations":
			if i + 1 < args.count, let v = Int(args[i + 1]), v > 0 { iterations = v; i += 1 }
		case "--warmup":
			if i + 1 < args.count, let v = Int(args[i + 1]), v >= 0 { warmup = v; i += 1 }
		case "--corners-only":
			cornersOnly = true
		default:
			break
		}
		i += 1
	}
	return BenchConfig(
		outputDir: URL(fileURLWithPath: outPath, isDirectory: true),
		iterations: iterations,
		warmup: warmup,
		cornersOnly: cornersOnly
	)
}

// MARK: - 0.3.0 Brute-Force Reference Shader & Naive 0.5x Upsample Shader

private let referenceMetalSource = """
#include <metal_stdlib>
using namespace metal;

struct LegacyStyle {
    float4 color;
    float  occludedOpacity;
    float  strength;
    uint   kind;
    int    width;
};

struct LegacyDepthParams {
    uint  useSceneDepth;
    uint  reversedZ;
    float epsilon;
};

constant uint kOccludedBit = 0x80u;

static bool legacyIsOccluded(
    uint2 p,
    texture2d<uint, access::read> maskTex,
    texture2d<float, access::read> maskDepth,
    texture2d<float, access::read> sceneDepth,
    constant LegacyDepthParams& depth
) {
    if (depth.useSceneDepth == 0u) return false;
    const bool rev = depth.reversedZ != 0u;
    const int mw = int(maskTex.get_width()), mh = int(maskTex.get_height());
    const int sw = int(sceneDepth.get_width()), sh = int(sceneDepth.get_height());
    const float2 scale = float2(sw, sh) / float2(mw, mh);
    bool found = false;
    float selected = 0.0f;
    float scene = rev ? INFINITY : -INFINITY;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int2 q = clamp(int2(p) + int2(dx, dy), int2(0), int2(mw - 1, mh - 1));
            if (maskTex.read(uint2(q)).r != 0u) {
                const float m = maskDepth.read(uint2(q)).r;
                selected = !found ? m : (rev ? max(selected, m) : min(selected, m));
                found = true;
            }
            const int2 sq = clamp(int2(float2(q) * scale), int2(0), int2(sw - 1, sh - 1));
            const float d = sceneDepth.read(uint2(sq)).r;
            scene = rev ? min(scene, d) : max(scene, d);
        }
    }
    if (!found) return false;
    return rev ? selected < scene - depth.epsilon : selected > scene + depth.epsilon;
}

// Exact v0.3.0 (2R+1)^2 brute-force dilation kernel.
kernel void legacyDilate(
    texture2d<uint, access::read>  maskTex    [[texture(0)]],
    texture2d<uint, access::write> edgeTex    [[texture(1)]],
    texture2d<float, access::read> maskDepth  [[texture(2)]],
    texture2d<float, access::read> sceneDepth [[texture(3)]],
    constant int32_t&              maxWidth   [[buffer(0)]],
    constant LegacyStyle*          styles     [[buffer(1)]],
    constant LegacyDepthParams&    depth      [[buffer(2)]],
    uint2 gid                                 [[thread_position_in_grid]]
) {
    const uint w = maskTex.get_width();
    const uint h = maskTex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    if (maskTex.read(gid).r != 0u) {
        edgeTex.write(uint4(0u), gid);
        return;
    }

    uint bestStyle = 0u;
    uint2 bestPixel = gid;
    int bestDistance = INT_MAX;
    const int r = maxWidth;
    for (int dy = -r; dy <= r; ++dy) {
        for (int dx = -r; dx <= r; ++dx) {
            const int d2 = dx * dx + dy * dy;
            if (d2 > r * r || d2 >= bestDistance) continue;
            const int nx = int(gid.x) + dx;
            const int ny = int(gid.y) + dy;
            if (nx < 0 || ny < 0 || nx >= int(w) || ny >= int(h)) continue;
            const uint style = maskTex.read(uint2(nx, ny)).r;
            if (style == 0u) continue;
            const int sw = styles[style].width;
            if (d2 > sw * sw) continue;
            bestStyle = style;
            bestPixel = uint2(nx, ny);
            bestDistance = d2;
        }
    }

    uint edge = bestStyle;
    if (bestStyle != 0u && legacyIsOccluded(bestPixel, maskTex, maskDepth, sceneDepth, depth)) {
        edge |= kOccludedBit;
    }
    edgeTex.write(uint4(edge), gid);
}

static inline float3 encodeSRGB(float3 c) {
    c = saturate(c);
    return select(1.055f * pow(c, 1.0f / 2.4f) - 0.055f, 12.92f * c, c <= 0.0031308f);
}

static inline float3 decodeSRGB(float3 c) {
    float3 a = abs(c);
    float3 lin = select(pow((a + 0.055f) / 1.055f, 2.4f), a / 12.92f, a <= 0.04045f);
    return copysign(lin, c);
}

kernel void legacyComposite(
    texture2d<float, access::read>  sourceColor [[texture(0)]],
    texture2d<uint, access::read>   edgeMask    [[texture(1)]],
    texture2d<float, access::write> targetColor [[texture(2)]],
    texture2d<uint, access::read>   maskTex     [[texture(3)]],
    texture2d<float, access::read>  maskDepth   [[texture(4)]],
    texture2d<float, access::read>  sceneDepth  [[texture(5)]],
    constant LegacyStyle*           styles      [[buffer(0)]],
    constant uint&                  encodeOut   [[buffer(1)]],
    constant LegacyDepthParams&     depth       [[buffer(2)]],
    uint2 gid                                   [[thread_position_in_grid]]
) {
    const uint w = sourceColor.get_width();
    const uint h = sourceColor.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float4 color = sourceColor.read(gid);
    if (encodeOut != 0u) { color.rgb = decodeSRGB(color.rgb); }

    const uint edge = edgeMask.read(gid).r;
    const uint ringStyle = edge & ~kOccludedBit;
    if (ringStyle != 0u) {
        const LegacyStyle s = styles[ringStyle];
        const float alpha = s.color.a * ((edge & kOccludedBit) != 0u ? s.occludedOpacity : 1.0f);
        color = mix(color, float4(s.color.rgb, 1.0f), saturate(alpha));
    } else {
        const uint fillStyle = maskTex.read(gid).r;
        if (fillStyle != 0u && styles[fillStyle].kind == 1u) {
            const LegacyStyle s = styles[fillStyle];
            const bool hidden = legacyIsOccluded(gid, maskTex, maskDepth, sceneDepth, depth);
            const float alpha = s.color.a * s.strength * (hidden ? s.occludedOpacity : 1.0f);
            color = mix(color, float4(s.color.rgb, 1.0f), saturate(alpha));
        }
    }

    if (encodeOut != 0u) { color.rgb = encodeSRGB(color.rgb); }
    targetColor.write(color, gid);
}

// Naive 0.5x mask upsample: dilates at half-res (mask texels) and nearest-upsamples to target.
kernel void naiveHalfResComposite(
    texture2d<float, access::read>  sourceColor [[texture(0)]],
    texture2d<uint, access::read>   halfMask    [[texture(1)]],
    texture2d<float, access::write> targetColor [[texture(2)]],
    constant float4&                outlineLin  [[buffer(0)]],
    constant float&                 targetWidth [[buffer(1)]],
    uint2 gid                                   [[thread_position_in_grid]]
) {
    const uint tw = sourceColor.get_width();
    const uint th = sourceColor.get_height();
    if (gid.x >= tw || gid.y >= th) return;

    const uint mw = halfMask.get_width();
    const uint mh = halfMask.get_height();
    const int2 mp = int2(min(gid.x / 2u, mw - 1u), min(gid.y / 2u, mh - 1u));

    float4 color = sourceColor.read(gid);
    color.rgb = decodeSRGB(color.rgb);

    if (halfMask.read(uint2(mp)).r == 0u) {
        const float halfRadius = targetWidth * 0.5f;
        const int r = int(ceil(halfRadius));
        float bestD2 = 1e9f;
        for (int dy = -r; dy <= r; ++dy) {
            for (int dx = -r; dx <= r; ++dx) {
                const int2 q = mp + int2(dx, dy);
                if (q.x < 0 || q.y < 0 || q.x >= int(mw) || q.y >= int(mh)) continue;
                if (halfMask.read(uint2(q)).r != 0u) {
                    const float d2 = float(dx * dx + dy * dy);
                    if (d2 < bestD2) bestD2 = d2;
                }
            }
        }
        const float dist = sqrt(bestD2);
        const float cov = saturate(halfRadius + 0.5f - dist);
        if (cov > 0.0f) {
            color = mix(color, float4(outlineLin.rgb, 1.0f), saturate(outlineLin.a * cov));
        }
    }

    color.rgb = encodeSRGB(color.rgb);
    targetColor.write(color, gid);
}
"""

struct LegacyGPUStyle {
	var color: SIMD4<Float>
	var occludedOpacity: Float
	var strength: Float
	var kind: UInt32
	var width: Int32
}

struct LegacyDepthParams {
	var useSceneDepth: UInt32
	var reversedZ: UInt32
	var epsilon: Float
}

// MARK: - Metal Helpers

func makeTexture(
	device: any MTLDevice,
	width: Int,
	height: Int,
	format: MTLPixelFormat,
	usage: MTLTextureUsage
) -> any MTLTexture {
	let desc = MTLTextureDescriptor.texture2DDescriptor(
		pixelFormat: format,
		width: width,
		height: height,
		mipmapped: false
	)
	desc.usage = usage
	desc.storageMode = .private
	guard let tex = device.makeTexture(descriptor: desc) else {
		fatalError("Failed to allocate \(width)x\(height) \(format) texture")
	}
	return tex
}

func upload<T>(
	device: any MTLDevice,
	queue: any MTLCommandQueue,
	values: [T],
	to texture: any MTLTexture
) {
	let rowBytes = MemoryLayout<T>.stride * texture.width
	let buffer = values.withUnsafeBytes {
		device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)!
	}
	let cb = queue.makeCommandBuffer()!
	let blit = cb.makeBlitCommandEncoder()!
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
}

func readBGRA8(
	device: any MTLDevice,
	queue: any MTLCommandQueue,
	texture: any MTLTexture
) -> [UInt8] {
	let rowBytes = 4 * texture.width
	let total = rowBytes * texture.height
	let buffer = device.makeBuffer(length: total, options: .storageModeShared)!
	let cb = queue.makeCommandBuffer()!
	let blit = cb.makeBlitCommandEncoder()!
	blit.copy(
		from: texture, sourceSlice: 0, sourceLevel: 0,
		sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
		sourceSize: MTLSize(width: texture.width, height: texture.height, depth: 1),
		to: buffer, destinationOffset: 0,
		destinationBytesPerRow: rowBytes, destinationBytesPerImage: total
	)
	blit.endEncoding()
	cb.commit()
	cb.waitUntilCompleted()
	let ptr = buffer.contents().bindMemory(to: UInt8.self, capacity: total)
	return Array(UnsafeBufferPointer(start: ptr, count: total))
}

func linearFromSRGB(_ c: SIMD4<Float>) -> SIMD4<Float> {
	func ch(_ v: Float) -> Float {
		let a = abs(v)
		let l = a <= 0.04045 ? a / 12.92 : pow((a + 0.055) / 1.055, 2.4)
		return v < 0 ? -l : l
	}
	return SIMD4(ch(c.x), ch(c.y), ch(c.z), c.w)
}

/// Generates a realistic CAD/3D multi-shape silhouette (~13% screen coverage):
/// a rounded rectangle, a circle, and a rotated diamond so diagonal & corner edges exist.
func makeRealisticMask(width w: Int, height h: Int) -> [UInt8] {
	var mask = [UInt8](repeating: 0, count: w * h)
	let fw = Float(w), fh = Float(h)
	let cx1 = fw * 0.30, cy1 = fh * 0.45, rx1 = fw * 0.10, ry1 = fh * 0.14
	let cx2 = fw * 0.65, cy2 = fh * 0.38, rad2 = min(fw, fh) * 0.11
	let cx3 = fw * 0.58, cy3 = fh * 0.70, d3 = min(fw, fh) * 0.10

	for y in 0..<h {
		let fy = Float(y) + 0.5
		let row = y * w
		for x in 0..<w {
			let fx = Float(x) + 0.5
			let inBox = abs(fx - cx1) <= rx1 && abs(fy - cy1) <= ry1
			let dx2 = fx - cx2, dy2 = fy - cy2
			let inCircle = (dx2 * dx2 + dy2 * dy2) <= rad2 * rad2
			let inDiamond = (abs(fx - cx3) + abs(fy - cy3)) <= d3
			if inBox || inCircle || inDiamond {
				mask[row + x] = 1
			}
		}
	}
	return mask
}

// MARK: - Timing Stats

struct TimingResult {
	let label: String
	let medianMs: Double
	let minMs: Double
	let p95Ms: Double
	let auxMemoryMB: Double
	let savedMemoryMB: Double
}

func measureGPU(warmup: Int, iterations: Int, encode: () -> any MTLCommandBuffer) -> (median: Double, min: Double, p95: Double) {
	for _ in 0..<warmup {
		let cb = encode()
		cb.commit()
		cb.waitUntilCompleted()
	}
	var samples: [Double] = []
	samples.reserveCapacity(iterations)
	for _ in 0..<iterations {
		let cb = encode()
		cb.commit()
		cb.waitUntilCompleted()
		let ms = (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
		if ms > 0 { samples.append(ms) }
	}
	samples.sort()
	guard !samples.isEmpty else { return (0, 0, 0) }
	let mid = samples[samples.count / 2]
	let p95 = samples[min(samples.count - 1, Int(Double(samples.count) * 0.95))]
	return (mid, samples[0], p95)
}

func mb(_ bytes: Int) -> Double {
	Double(bytes) / (1024.0 * 1024.0)
}

// MARK: - PNG Writers (400% Corner Comparison + Dark-Mode Benchmark Chart)

func writePNG(_ image: CGImage, to url: URL) throws {
	try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
	guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
		fatalError("Could not create PNG destination at \(url.path)")
	}
	CGImageDestinationAddImage(dest, image, nil)
	guard CGImageDestinationFinalize(dest) else {
		fatalError("Failed to finalize PNG at \(url.path)")
	}
}

func makeCGImage(bgra8: [UInt8], width: Int, height: Int) -> CGImage {
	let cs = CGColorSpace(name: CGColorSpace.sRGB)!
	let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
	let data = Data(bgra8)
	let provider = CGDataProvider(data: data as CFData)!
	return CGImage(
		width: width,
		height: height,
		bitsPerComponent: 8,
		bitsPerPixel: 32,
		bytesPerRow: width * 4,
		space: cs,
		bitmapInfo: bitmapInfo,
		provider: provider,
		decode: nil,
		shouldInterpolate: false,
		intent: .defaultIntent
	)!
}

func drawText(
	_ text: String,
	in ctx: CGContext,
	x: CGFloat,
	y: CGFloat,
	size: CGFloat,
	weight: String = "SFProText-Semibold",
	color: CGColor,
	alignRight: Bool = false
) {
	let font = CTFontCreateWithName(weight as CFString, size, nil)
	let attrs: [NSAttributedString.Key: Any] = [
		.font: font,
		.foregroundColor: color,
	]
	let attrStr = NSAttributedString(string: text, attributes: attrs)
	let line = CTLineCreateWithAttributedString(attrStr)
	let bounds = CTLineGetBoundsWithOptions(line, [])
	let drawX = alignRight ? (x - bounds.width) : x
	ctx.saveGState()
	ctx.textMatrix = .identity
	ctx.textPosition = CGPoint(x: drawX, y: y)
	CTLineDraw(line, ctx)
	ctx.restoreGState()
}

func generateHalfResCornerPNG(
	device: any MTLDevice,
	queue: any MTLCommandQueue,
	compositor: SelectionCompositor,
	naivePipeline: any MTLComputePipelineState,
	outputURL: URL
) throws {
	// 128x128 full-res scene (smooth 1x antialiased sphere + rotated diamond) with a 64x64 (0.5x) selection mask.
	let tw = 128, th = 128
	let mw = 64, mh = 64
	let source = makeTexture(device: device, width: tw, height: th, format: .bgra8Unorm, usage: .shaderRead)
	let targetNaive = makeTexture(device: device, width: tw, height: th, format: .bgra8Unorm, usage: [.shaderRead, .shaderWrite])
	let targetSDF = makeTexture(device: device, width: tw, height: th, format: .bgra8Unorm, usage: [.shaderRead, .shaderWrite])
	let maskHalf = makeTexture(device: device, width: mw, height: mh, format: .r8Uint, usage: .shaderRead)

	// Analytical SDF in target coordinates: a smooth circle centered at (64, 64), radius 28 px.
	// A curved silhouette makes 2x2 half-res Lego stair-stepping vs 1x smooth box-SDF immediately obvious.
	func sceneSDF(_ x: Float, _ y: Float) -> Float {
		let dx = x - 64.0, dy = y - 64.0
		return sqrt(dx * dx + dy * dy) - 28.0
	}

	// Rasterize the 0.5x selection mask at mask texel centers.
	var maskBytes = [UInt8](repeating: 0, count: mw * mh)
	for my in 0..<mh {
		let ty = (Float(my) + 0.5) * 2.0
		for mx in 0..<mw {
			let tx = (Float(mx) + 0.5) * 2.0
			if sceneSDF(tx, ty) <= 0.0 {
				maskBytes[my * mw + mx] = 1
			}
		}
	}
	upload(device: device, queue: queue, values: maskBytes, to: maskHalf)

	// Render a clean, smooth 1x full-res shaded sphere over dark slate (#14171F) so only the outline differs.
	var bg = [SIMD4<UInt8>](repeating: SIMD4<UInt8>(31, 23, 20, 255), count: tw * th) // BGRA
	for y in 0..<th {
		for x in 0..<tw {
			let fx = Float(x) + 0.5, fy = Float(y) + 0.5
			let d = sceneSDF(fx, fy)
			let cov = min(max(0.5 - d, 0.0), 1.0)
			if cov > 0.0 {
				// Subtle sphere lighting for visual clarity
				let nx = (fx - 64.0) / 28.0
				let ny = (fy - 64.0) / 28.0
				let nz = sqrt(max(0.0, 1.0 - nx * nx - ny * ny))
				let shade = 0.45 + 0.55 * max(0.0, -0.45 * nx - 0.55 * ny + 0.70 * nz)
				let r = UInt8(min(255, max(0, Int((20.0 * (1 - cov) + (75.0 * shade) * cov)))))
				let g = UInt8(min(255, max(0, Int((23.0 * (1 - cov) + (88.0 * shade) * cov)))))
				let b = UInt8(min(255, max(0, Int((31.0 * (1 - cov) + (112.0 * shade) * cov)))))
				bg[y * tw + x] = SIMD4<UInt8>(b, g, r, 255)
			}
		}
	}
	upload(device: device, queue: queue, values: bg, to: source)

	let outlineSRGB = SIMD4<Float>(0.22, 0.65, 1.0, 1.0)
	var outlineLin = linearFromSRGB(outlineSRGB)
	var targetWidth: Float = 5.5

	// 1) Naive 0.5x mask dilate + nearest upsample (no sub-pixel box-SDF)
	let cb1 = queue.makeCommandBuffer()!
	let enc1 = cb1.makeComputeCommandEncoder()!
	enc1.setComputePipelineState(naivePipeline)
	enc1.setTexture(source, index: 0)
	enc1.setTexture(maskHalf, index: 1)
	enc1.setTexture(targetNaive, index: 2)
	enc1.setBytes(&outlineLin, length: MemoryLayout<SIMD4<Float>>.stride, index: 0)
	enc1.setBytes(&targetWidth, length: MemoryLayout<Float>.stride, index: 1)
	let tg = MTLSize(width: 16, height: 16, depth: 1)
	enc1.dispatchThreadgroups(MTLSize(width: (tw + 15) / 16, height: (th + 15) / 16, depth: 1), threadsPerThreadgroup: tg)
	enc1.endEncoding()
	cb1.commit()
	cb1.waitUntilCompleted()

	// 2) SelectionEffects 0.4.0+ 2x2 sub-pixel box-SDF from the exact same 0.5x mask
	let scratch = SelectionScratch(device: device)
	let cb2 = queue.makeCommandBuffer()!
	try compositor.encode(
		commandBuffer: cb2,
		source: source,
		target: targetSDF,
		mask: maskHalf,
		styles: [.outline(color: outlineSRGB, width: targetWidth, antialiased: true)],
		colorEncoding: .srgb,
		scratch: scratch
	)
	cb2.commit()
	cb2.waitUntilCompleted()

	let naivePixels = readBGRA8(device: device, queue: queue, texture: targetNaive)
	let sdfPixels = readBGRA8(device: device, queue: queue, texture: targetSDF)
	let fullNaive = makeCGImage(bgra8: naivePixels, width: tw, height: th)
	let fullSDF = makeCGImage(bgra8: sdfPixels, width: tw, height: th)

	// Tight crop on the upper-left curved arc (56x56 target pixels, zoomed 600% = 336x336 per panel)
	let cropRect = CGRect(x: 24, y: 24, width: 56, height: 56)
	let cropNaive = fullNaive.cropping(to: cropRect)!
	let cropSDF = fullSDF.cropping(to: cropRect)!

	let zoom = 6
	let panelW = Int(cropRect.width) * zoom
	let panelH = Int(cropRect.height) * zoom
	let pad = 28
	let gap = 24
	let headerH = 62
	let footerH = 38
	let canvasW = pad * 2 + panelW * 2 + gap
	let canvasH = headerH + panelH + footerH

	let cs = CGColorSpace(name: CGColorSpace.sRGB)!
	let ctx = CGContext(
		data: nil,
		width: canvasW,
		height: canvasH,
		bitsPerComponent: 8,
		bytesPerRow: canvasW * 4,
		space: cs,
		bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
	)!

	// Background
	ctx.setFillColor(CGColor(colorSpace: cs, components: [0.07, 0.08, 0.11, 1.0])!)
	ctx.fill(CGRect(x: 0, y: 0, width: canvasW, height: canvasH))

	let white = CGColor(colorSpace: cs, components: [0.95, 0.96, 0.98, 1.0])!
	let muted = CGColor(colorSpace: cs, components: [0.60, 0.65, 0.74, 1.0])!
	let accent = CGColor(colorSpace: cs, components: [0.35, 0.72, 1.0, 1.0])!
	let border = CGColor(colorSpace: cs, components: [0.22, 0.26, 0.34, 1.0])!

	let panelY = CGFloat(footerH)
	let leftRect = CGRect(x: CGFloat(pad), y: panelY, width: CGFloat(panelW), height: CGFloat(panelH))
	let rightRect = CGRect(x: CGFloat(pad + panelW + gap), y: panelY, width: CGFloat(panelW), height: CGFloat(panelH))

	ctx.interpolationQuality = .none
	ctx.draw(cropNaive, in: leftRect)
	ctx.draw(cropSDF, in: rightRect)

	ctx.setStrokeColor(border)
	ctx.setLineWidth(1.5)
	ctx.stroke(leftRect.insetBy(dx: -0.75, dy: -0.75))
	ctx.stroke(rightRect.insetBy(dx: -0.75, dy: -0.75))

	drawText("Naive 0.5× Mask Upsample (600%)", in: ctx, x: leftRect.minX, y: CGFloat(footerH + panelH + 26), size: 14.5, color: white)
	drawText("Chunky 2×2 pixel blocks along curved silhouettes", in: ctx, x: leftRect.minX, y: CGFloat(footerH + panelH + 8), size: 11.5, weight: "SFProText-Regular", color: muted)

	drawText("SelectionEffects — 2×2 Box-SDF (600%)", in: ctx, x: rightRect.minX, y: CGFloat(footerH + panelH + 26), size: 14.5, color: accent)
	drawText("Smooth 1× full-res curve from the exact same 0.5× mask", in: ctx, x: rightRect.minX, y: CGFloat(footerH + panelH + 8), size: 11.5, weight: "SFProText-Regular", color: muted)

	drawText("Identical 0.5× .r8Uint mask → 1× .bgra8Unorm target • width = 5.5 px • antialiased = true • 6× nearest-neighbor zoom", in: ctx, x: CGFloat(pad), y: 14, size: 10.5, weight: "SFProText-Regular", color: muted)

	let outImg = ctx.makeImage()!
	try writePNG(outImg, to: outputURL)
}

func generateBenchmarkChartPNG(
	deviceName: String,
	width: Int,
	height: Int,
	rows5px: [TimingResult],
	rows16px: [TimingResult],
	outputURL: URL
) throws {
	let canvasW = 920
	let canvasH = 470
	let cs = CGColorSpace(name: CGColorSpace.sRGB)!
	let ctx = CGContext(
		data: nil,
		width: canvasW,
		height: canvasH,
		bitsPerComponent: 8,
		bytesPerRow: canvasW * 4,
		space: cs,
		bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
	)!

	// Dark background
	ctx.setFillColor(CGColor(colorSpace: cs, components: [0.065, 0.075, 0.10, 1.0])!)
	ctx.fill(CGRect(x: 0, y: 0, width: canvasW, height: canvasH))

	let white = CGColor(colorSpace: cs, components: [0.95, 0.96, 0.98, 1.0])!
	let muted = CGColor(colorSpace: cs, components: [0.58, 0.63, 0.72, 1.0])!
	let track = CGColor(colorSpace: cs, components: [0.13, 0.15, 0.20, 1.0])!
	let barColors: [CGColor] = [
		CGColor(colorSpace: cs, components: [0.88, 0.34, 0.36, 1.0])!, // 0.3.0 red/coral
		CGColor(colorSpace: cs, components: [0.95, 0.68, 0.24, 1.0])!, // 0.4.0 O(R) amber
		CGColor(colorSpace: cs, components: [0.24, 0.72, 0.98, 1.0])!, // 0.4.0 0.5x + overlay cyan/blue
	]

	let padX: CGFloat = 34
	drawText("SelectionEffects 0.4.0 — Apple Silicon GPU Benchmark", in: ctx, x: padX, y: CGFloat(canvasH - 42), size: 20, color: white)
	drawText("\(deviceName) • \(width)×\(height) .bgra8Unorm (.srgb, antialiased) • Median GPU time (lower is better)", in: ctx, x: padX, y: CGFloat(canvasH - 64), size: 12.5, weight: "SFProText-Regular", color: muted)

	func drawSection(title: String, rows: [TimingResult], topY: CGFloat) {
		drawText(title, in: ctx, x: padX, y: topY, size: 14, color: white)
		let maxMs = max(rows.map(\.medianMs).max() ?? 1.0, 0.1)
		let baseMs = rows.first?.medianMs ?? maxMs
		let labelW: CGFloat = 275
		let barX = padX + labelW
		let barMaxW: CGFloat = CGFloat(canvasW) - barX - 245
		let rowH: CGFloat = 38

		for (idx, row) in rows.enumerated() {
			let y = topY - 30 - CGFloat(idx) * rowH
			drawText(row.label, in: ctx, x: padX, y: y + 6, size: 12.5, weight: "SFProText-Medium", color: white)

			let trackRect = CGRect(x: barX, y: y + 2, width: barMaxW, height: 20)
			ctx.setFillColor(track)
			let trackPath = CGPath(roundedRect: trackRect, cornerWidth: 5, cornerHeight: 5, transform: nil)
			ctx.addPath(trackPath)
			ctx.fillPath()

			let frac = max(0.015, CGFloat(row.medianMs / maxMs))
			let barRect = CGRect(x: barX, y: y + 2, width: barMaxW * frac, height: 20)
			ctx.setFillColor(barColors[min(idx, barColors.count - 1)])
			let barPath = CGPath(roundedRect: barRect, cornerWidth: 5, cornerHeight: 5, transform: nil)
			ctx.addPath(barPath)
			ctx.fillPath()

			let speedup = row.medianMs > 0 ? baseMs / row.medianMs : 1.0
			let valStr = idx == 0
				? String(format: "%.2f ms (1.0×)", row.medianMs)
				: String(format: "%.2f ms (%.1f× faster)", row.medianMs, speedup)
			drawText(valStr, in: ctx, x: CGFloat(canvasW) - padX, y: y + 6, size: 12.5, weight: "SFMono-Semibold", color: white, alignRight: true)
		}
	}

	drawSection(title: "Retina Outline — 5 px (2.5 pt @ 2×, Shapemoss Arm D hot path)", rows: rows5px, topY: CGFloat(canvasH - 108))
	drawSection(title: "Wide Outline — 16 px (separable O(R) scaling)", rows: rows16px, topY: CGFloat(canvasH - 275))

	if let last = rows5px.last {
		let memNote = String(
			format: "Aux RT + mask + edge memory at %d×%d: %.1f MB (0.3.0) → %.1f MB (0.5× + encodeOverlay) — %.1f MB saved per frame",
			width, height, rows5px.first?.auxMemoryMB ?? 0, last.auxMemoryMB, last.savedMemoryMB
		)
		drawText(memNote, in: ctx, x: padX, y: 20, size: 11.5, weight: "SFProText-Regular", color: muted)
	}

	let img = ctx.makeImage()!
	try writePNG(img, to: outputURL)
}

// MARK: - Main Benchmark Execution

func runBench() throws {
let config = parseArgs()

guard let device = MTLCreateSystemDefaultDevice(),
      let queue = device.makeCommandQueue() else {
	fatalError("No Metal device available")
}

let compositor = try SelectionCompositor(device: device)
let scratch = SelectionScratch(device: device)

let refLib = try device.makeLibrary(source: referenceMetalSource, options: nil)
let legacyDilatePSO = try device.makeComputePipelineState(function: refLib.makeFunction(name: "legacyDilate")!)
let legacyCompPSO = try device.makeComputePipelineState(function: refLib.makeFunction(name: "legacyComposite")!)
let naiveHalfPSO = try device.makeComputePipelineState(function: refLib.makeFunction(name: "naiveHalfResComposite")!)

if config.cornersOnly {
	let cornerURL = config.outputDir.appendingPathComponent("half-res-corners.png")
	try generateHalfResCornerPNG(
		device: device,
		queue: queue,
		compositor: compositor,
		naivePipeline: naiveHalfPSO,
		outputURL: cornerURL
	)
	print("Wrote \(cornerURL.path)")
	return
}

let w = config.width
let h = config.height
let hw = (w + 1) / 2
let hh = (h + 1) / 2

// Pre-build textures
let sourceTex = makeTexture(device: device, width: w, height: h, format: .bgra8Unorm, usage: .shaderRead)
let targetRW = makeTexture(device: device, width: w, height: h, format: .bgra8Unorm, usage: [.shaderRead, .shaderWrite])
let targetRT = makeTexture(device: device, width: w, height: h, format: .bgra8Unorm, usage: [.renderTarget, .shaderRead])
let maskFull = makeTexture(device: device, width: w, height: h, format: .r8Uint, usage: .shaderRead)
let maskHalf = makeTexture(device: device, width: hw, height: hh, format: .r8Uint, usage: .shaderRead)
let legacyEdgeFull = makeTexture(device: device, width: w, height: h, format: .r8Uint, usage: [.shaderRead, .shaderWrite])
let placeholderDepth = makeTexture(device: device, width: 1, height: 1, format: .r32Float, usage: .shaderRead)

// Upload realistic multi-shape silhouettes
upload(device: device, queue: queue, values: makeRealisticMask(width: w, height: h), to: maskFull)
upload(device: device, queue: queue, values: makeRealisticMask(width: hw, height: hh), to: maskHalf)

// Measure exact 0.4.0 scratch edge texture sizes via Metal allocatedSize
let edgeFull040 = makeTexture(device: device, width: w, height: h, format: .rg16Uint, usage: [.shaderRead, .shaderWrite])
let edgeHalf040 = makeTexture(device: device, width: hw, height: hh, format: .rg16Uint, usage: [.shaderRead, .shaderWrite])
let rt5K = makeTexture(device: device, width: 5120, height: 2880, format: .bgra8Unorm, usage: [.renderTarget, .shaderRead])

// Aux memory (everything beyond the final drawable itself):
// - 0.3.0: source (selectionFrame) RT + full mask + legacy r8 edge
// - 0.4.0 1x RP: source (selectionFrame) RT + full mask + 0.4.0 rg16 edge (+ horiz scratch if separable)
// - 0.4.0 0.5x encodeOverlay: NO source RT + half mask + half rg16 edge
let auxLegacyBytes = sourceTex.allocatedSize + maskFull.allocatedSize + legacyEdgeFull.allocatedSize
let aux040FullBytes = sourceTex.allocatedSize + maskFull.allocatedSize + edgeFull040.allocatedSize
let aux040HalfOverlayBytes = maskHalf.allocatedSize + edgeHalf040.allocatedSize

let outlineColor = SIMD4<Float>(0.22, 0.62, 1.0, 1.0)
let outlineLin = linearFromSRGB(outlineColor)

func runSuite(outlineWidth: Float) throws -> [TimingResult] {
	let styles: [SelectionCompositor.Style] = [
		.outline(color: outlineColor, width: outlineWidth, occludedOpacity: 1.0, antialiased: true)
	]

	var legacyStyles = [LegacyGPUStyle](
		repeating: LegacyGPUStyle(color: .zero, occludedOpacity: 1, strength: 0, kind: 0, width: 0),
		count: 128
	)
	legacyStyles[1] = LegacyGPUStyle(
		color: outlineLin,
		occludedOpacity: 1.0,
		strength: 1.0,
		kind: 0,
		width: Int32(ceil(outlineWidth))
	)
	var maxW = Int32(ceil(outlineWidth))
	var legacyDepth = LegacyDepthParams(useSceneDepth: 0, reversedZ: 0, epsilon: 1e-3)
	var encodeOut: UInt32 = 1
	let tg = MTLSize(width: 16, height: 16, depth: 1)
	let gridFull = MTLSize(width: (w + 15) / 16, height: (h + 15) / 16, depth: 1)

	// Warmup pipelines
	try compositor.prepare(maskDepthFormat: nil, sceneDepthFormat: nil, colorAttachmentFormat: .bgra8Unorm)

	// 1) 0.3.0 (2R+1)^2 brute-force compute
	let tLegacy = measureGPU(warmup: config.warmup, iterations: config.iterations) {
		let cb = queue.makeCommandBuffer()!
		let dEnc = cb.makeComputeCommandEncoder()!
		dEnc.setComputePipelineState(legacyDilatePSO)
		dEnc.setTexture(maskFull, index: 0)
		dEnc.setTexture(legacyEdgeFull, index: 1)
		dEnc.setTexture(placeholderDepth, index: 2)
		dEnc.setTexture(placeholderDepth, index: 3)
		dEnc.setBytes(&maxW, length: MemoryLayout<Int32>.size, index: 0)
		legacyStyles.withUnsafeBytes { dEnc.setBytes($0.baseAddress!, length: $0.count, index: 1) }
		dEnc.setBytes(&legacyDepth, length: MemoryLayout<LegacyDepthParams>.stride, index: 2)
		dEnc.dispatchThreadgroups(gridFull, threadsPerThreadgroup: tg)
		dEnc.endEncoding()

		let cEnc = cb.makeComputeCommandEncoder()!
		cEnc.setComputePipelineState(legacyCompPSO)
		cEnc.setTexture(sourceTex, index: 0)
		cEnc.setTexture(legacyEdgeFull, index: 1)
		cEnc.setTexture(targetRW, index: 2)
		cEnc.setTexture(maskFull, index: 3)
		cEnc.setTexture(placeholderDepth, index: 4)
		cEnc.setTexture(placeholderDepth, index: 5)
		legacyStyles.withUnsafeBytes { cEnc.setBytes($0.baseAddress!, length: $0.count, index: 0) }
		cEnc.setBytes(&encodeOut, length: MemoryLayout<UInt32>.size, index: 1)
		cEnc.setBytes(&legacyDepth, length: MemoryLayout<LegacyDepthParams>.stride, index: 2)
		cEnc.dispatchThreadgroups(gridFull, threadsPerThreadgroup: tg)
		cEnc.endEncoding()
		return cb
	}

	// 2) 0.4.0 O(R) tile-skipped (1x mask + zero-copy renderPassDescriptor)
	let rpd = MTLRenderPassDescriptor()
	rpd.colorAttachments[0].texture = targetRT
	rpd.colorAttachments[0].loadAction = .dontCare
	rpd.colorAttachments[0].storeAction = .store

	let t040Full = measureGPU(warmup: config.warmup, iterations: config.iterations) {
		let cb = queue.makeCommandBuffer()!
		try! compositor.encode(
			commandBuffer: cb,
			source: sourceTex,
			renderPassDescriptor: rpd,
			mask: maskFull,
			styles: styles,
			colorEncoding: .srgb,
			scratch: scratch
		)
		return cb
	}

	// 3) 0.4.0 0.5x mask + encodeOverlay(into:) inside existing render pass
	let rpdOverlay = MTLRenderPassDescriptor()
	rpdOverlay.colorAttachments[0].texture = targetRT
	rpdOverlay.colorAttachments[0].loadAction = .load
	rpdOverlay.colorAttachments[0].storeAction = .store

	let t040HalfOverlay = measureGPU(warmup: config.warmup, iterations: config.iterations) {
		let cb = queue.makeCommandBuffer()!
		let overlay = try! compositor.prepareOverlay(
			commandBuffer: cb,
			targetSize: (w, h),
			mask: maskHalf,
			styles: styles,
			colorAttachmentFormat: .bgra8Unorm,
			colorEncoding: .srgb,
			scratch: scratch
		)
		let enc = cb.makeRenderCommandEncoder(descriptor: rpdOverlay)!
		try! compositor.encodeOverlay(into: enc, overlay: overlay, colorAttachmentFormat: .bgra8Unorm)
		enc.endEncoding()
		return cb
	}

	// Note: for 16px full-res separable, 0.4.0 also uses a 2nd rg16Uint horiz scratch texture
	let extraHorizBytes = outlineWidth > 4.0 ? edgeFull040.allocatedSize : 0
	let extraHalfHorizBytes = outlineWidth > 8.0 ? edgeHalf040.allocatedSize : 0
	let baseMB = mb(auxLegacyBytes)
	let full040MB = mb(aux040FullBytes + extraHorizBytes)
	let half040MB = mb(aux040HalfOverlayBytes + extraHalfHorizBytes)

	return [
		TimingResult(
			label: "0.3.0 (2R+1)² brute-force (1×)",
			medianMs: tLegacy.median,
			minMs: tLegacy.min,
			p95Ms: tLegacy.p95,
			auxMemoryMB: baseMB,
			savedMemoryMB: 0
		),
		TimingResult(
			label: "0.4.0 O(R) tile-skipped (1× RP)",
			medianMs: t040Full.median,
			minMs: t040Full.min,
			p95Ms: t040Full.p95,
			auxMemoryMB: full040MB,
			savedMemoryMB: baseMB - full040MB
		),
		TimingResult(
			label: "0.4.0 0.5× mask + encodeOverlay",
			medianMs: t040HalfOverlay.median,
			minMs: t040HalfOverlay.min,
			p95Ms: t040HalfOverlay.p95,
			auxMemoryMB: half040MB,
			savedMemoryMB: baseMB - half040MB
		),
	]
}

// Secondary settled/occluded path (1x r8Uint + r32Float ray distances)
func runSettledOccludedSuite() throws -> (legacyMs: Double, v040Ms: Double) {
	let maskDepth = makeTexture(device: device, width: w, height: h, format: .r32Float, usage: .shaderRead)
	let sceneDepth = makeTexture(device: device, width: w, height: h, format: .r32Float, usage: .shaderRead)
	upload(device: device, queue: queue, values: [Float](repeating: 5.0, count: w * h), to: maskDepth)
	upload(device: device, queue: queue, values: [Float](repeating: 4.0, count: w * h), to: sceneDepth)

	try compositor.prepare(maskDepthFormat: .r32Float, sceneDepthFormat: .r32Float, colorAttachmentFormat: .bgra8Unorm)

	let styles: [SelectionCompositor.Style] = [
		.outline(color: outlineColor, width: 5.0, occludedOpacity: 0.3, antialiased: true)
	]
	var legacyStyles = [LegacyGPUStyle](
		repeating: LegacyGPUStyle(color: .zero, occludedOpacity: 1, strength: 0, kind: 0, width: 0),
		count: 128
	)
	legacyStyles[1] = LegacyGPUStyle(color: outlineLin, occludedOpacity: 0.3, strength: 1.0, kind: 0, width: 5)
	var maxW: Int32 = 5
	var legacyDepth = LegacyDepthParams(useSceneDepth: 1, reversedZ: 0, epsilon: 1e-3)
	var encodeOut: UInt32 = 1
	let tg = MTLSize(width: 16, height: 16, depth: 1)
	let gridFull = MTLSize(width: (w + 15) / 16, height: (h + 15) / 16, depth: 1)

	let tLeg = measureGPU(warmup: config.warmup, iterations: config.iterations) {
		let cb = queue.makeCommandBuffer()!
		let dEnc = cb.makeComputeCommandEncoder()!
		dEnc.setComputePipelineState(legacyDilatePSO)
		dEnc.setTexture(maskFull, index: 0)
		dEnc.setTexture(legacyEdgeFull, index: 1)
		dEnc.setTexture(maskDepth, index: 2)
		dEnc.setTexture(sceneDepth, index: 3)
		dEnc.setBytes(&maxW, length: MemoryLayout<Int32>.size, index: 0)
		legacyStyles.withUnsafeBytes { dEnc.setBytes($0.baseAddress!, length: $0.count, index: 1) }
		dEnc.setBytes(&legacyDepth, length: MemoryLayout<LegacyDepthParams>.stride, index: 2)
		dEnc.dispatchThreadgroups(gridFull, threadsPerThreadgroup: tg)
		dEnc.endEncoding()

		let cEnc = cb.makeComputeCommandEncoder()!
		cEnc.setComputePipelineState(legacyCompPSO)
		cEnc.setTexture(sourceTex, index: 0)
		cEnc.setTexture(legacyEdgeFull, index: 1)
		cEnc.setTexture(targetRW, index: 2)
		cEnc.setTexture(maskFull, index: 3)
		cEnc.setTexture(maskDepth, index: 4)
		cEnc.setTexture(sceneDepth, index: 5)
		legacyStyles.withUnsafeBytes { cEnc.setBytes($0.baseAddress!, length: $0.count, index: 0) }
		cEnc.setBytes(&encodeOut, length: MemoryLayout<UInt32>.size, index: 1)
		cEnc.setBytes(&legacyDepth, length: MemoryLayout<LegacyDepthParams>.stride, index: 2)
		cEnc.dispatchThreadgroups(gridFull, threadsPerThreadgroup: tg)
		cEnc.endEncoding()
		return cb
	}

	let rpd = MTLRenderPassDescriptor()
	rpd.colorAttachments[0].texture = targetRT
	rpd.colorAttachments[0].loadAction = .dontCare
	rpd.colorAttachments[0].storeAction = .store

	let t040 = measureGPU(warmup: config.warmup, iterations: config.iterations) {
		let cb = queue.makeCommandBuffer()!
		try! compositor.encode(
			commandBuffer: cb,
			source: sourceTex,
			renderPassDescriptor: rpd,
			mask: maskFull,
			maskDepth: maskDepth,
			sceneDepth: sceneDepth,
			styles: styles,
			depth: .distance(),
			colorEncoding: .srgb,
			scratch: scratch
		)
		return cb
	}
	return (tLeg.median, t040.median)
}

print("=== SelectionEffects 0.4.0 Apple Silicon Benchmark ===")
print("GPU: \(device.name)")
print("Resolution: \(w)×\(h) (.bgra8Unorm, .srgb, antialiased: true), iterations: \(config.iterations) (warmup: \(config.warmup))")
print(String(format: "Full-screen source RT allocatedSize: %.1f MB @ %d×%d | %.1f MB @ 5120×2880", mb(sourceTex.allocatedSize), w, h, mb(rt5K.allocatedSize)))
print("")

let rows5 = try runSuite(outlineWidth: 5.0)
let rows16 = try runSuite(outlineWidth: 16.0)
let settled = try runSettledOccludedSuite()

func printTable(title: String, rows: [TimingResult]) {
	print("## \(title)")
	print("| Mode | Median GPU | Min | p95 | Aux RT+Scratch | RT Saved |")
	print("| --- | ---: | ---: | ---: | ---: | ---: |")
	let base = rows.first?.medianMs ?? 1.0
	for r in rows {
		let speedup = r.medianMs > 0 ? base / r.medianMs : 1.0
		let savedStr = r.savedMemoryMB > 0.05 ? String(format: "%.1f MB", r.savedMemoryMB) : "—"
		print(String(
			format: "| %@ | %.2f ms (%.1f×) | %.2f ms | %.2f ms | %.1f MB | %@ |",
			r.label, r.medianMs, speedup, r.minMs, r.p95Ms, r.auxMemoryMB, savedStr
		))
	}
	print("")
}

printTable(title: "5 px Outline (2.5 pt @ 2× — Shapemoss Arm D hot path)", rows: rows5)
printTable(title: "16 px Outline (wide outline scaling)", rows: rows16)
print(String(
	format: "Settled occluded path (1× .r8Uint + .r32Float ray distance, 5 px): 0.3.0 %.2f ms → 0.4.0 %.2f ms (%.1f× faster)",
	settled.legacyMs, settled.v040Ms, settled.legacyMs / max(settled.v040Ms, 0.001)
))

// Generate visual artifacts
let cornerURL = config.outputDir.appendingPathComponent("half-res-corners.png")
let chartURL = config.outputDir.appendingPathComponent("benchmark-0.4.0.png")

try generateHalfResCornerPNG(
	device: device,
	queue: queue,
	compositor: compositor,
	naivePipeline: naiveHalfPSO,
	outputURL: cornerURL
)
try generateBenchmarkChartPNG(
	deviceName: device.name,
	width: w,
	height: h,
	rows5px: rows5,
	rows16px: rows16,
	outputURL: chartURL
)

print("")
print("Wrote PNG artifacts:")
print(" - \(cornerURL.path)")
print(" - \(chartURL.path)")
}

try runBench()
