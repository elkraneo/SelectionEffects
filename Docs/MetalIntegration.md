# Custom Metal & Metal 4 Integration Guide

`SelectionCompositor` is the renderer-agnostic half of `SelectionEffects`. It has no RealityKit dependency and works with any Metal rasterizer, ray marcher, or CAD viewport on iOS, macOS, tvOS, and visionOS.

## 1. Choosing an Encoding Path

| Path | Extra Full-Screen RT? | Best For |
| --- | :---: | --- |
| `prepareOverlay` + `encodeOverlay(into:)` | **No** | **Recommended for interactive renderers.** Draws inside your existing composite/finish render pass using hardware alpha blending and `discard_fragment()` on empty pixels. Eliminates the full-screen source RT (`15.3 MB` at `2360×1640`, `57.2 MB` at `5120×2880`). |
| `encodeDirectOverlay(into:)` | **No** | Thin half-res masks (`width <= 6` target pixels) when you want a single-pass fragment overlay with no compute pre-pass at all. |
| `encode(..., renderPassDescriptor:)` | Yes (`source`) | Writing directly into a `CAMetalDrawable` or render attachment that lacks `.shaderWrite`, when your scene already rendered into an offscreen `source` texture. |
| `encode(..., source:target:)` | Yes (`source` + `target`) | Compute-only post-processing pipelines (like RealityKit's `customPostProcessing`). |

## 2. Recommended Fast Path: `0.5×` Mask + `encodeOverlay(into:)`

Rendering your selection mask at half resolution (`(width + 1) / 2 × (height + 1) / 2`) cuts dilation work and scratch memory by ~4×. `SelectionCompositor` evaluates a `2×2` sub-pixel box-SDF at full target resolution so corners stay smooth and rounded.

```swift
let compositor = try SelectionCompositor(device: device)
let scratch = SelectionScratch(device: device)
let accent = SelectionCompositor.srgbComponents(of: NSColor.controlAccentColor.cgColor) ?? [0.22, 0.62, 1, 1]

// Pre-warm pipelines off the frame path (optional).
try compositor.prepare(
    maskDepthFormat: nil,
    sceneDepthFormat: nil,
    colorAttachmentFormat: .bgra8Unorm
)

// 1. Before starting your main/finish render pass, run fast mask-resolution dilation.
let overlay = try compositor.prepareOverlay(
    commandBuffer: commandBuffer,
    targetSize: (drawable.texture.width, drawable.texture.height),
    mask: halfResMask,                // .r8Uint (up to 255 styles) or .r16Uint (up to 4095)
    objectIDs: halfResObjectIDs,      // optional .r16Uint / .r32Uint for interior seams
    styles: [
        .outline(color: accent, points: 2.5, displayScale: 2.0, antialiased: true),
        .outlineAndHighlight(outlineColor: accent, width: 3, fillStrength: 0.15),
    ],
    colorAttachmentFormat: .bgra8Unorm,
    colorEncoding: .srgb,             // use .srgb when drawing sRGB-encoded pixels into .bgra8Unorm
    scratch: scratch
)

// 2. Inside your existing render pass, blend the selection directly onto the drawable.
try compositor.encodeOverlay(
    into: renderEncoder,
    overlay: overlay,
    colorAttachmentFormat: .bgra8Unorm
)
```

## 3. Per-Object ID Boundary Seams (`objectIDs:`)

By default, adjacent selected objects sharing the same style merge into a single silhouette. To draw crisp interior seams between distinct selected objects—useful in CAD and 3D multi-selection tools—pass an optional `objectIDs` texture (`.r8Uint`, `.r16Uint`, or `.r32Uint`, matching `mask`'s dimensions):

- **Distinct non-zero IDs** draw a crisp 2-target-pixel seam along their shared boundary (both at `1×` and `0.5×` mask resolution).
- **Same ID** (for example, boolean-blended or grouped parts sharing an owner ID) stays merged with no internal seam.
- **`objectIDs: nil`** skips all object-ID reads at zero extra bandwidth cost.

## 4. Dashed Occluded & Animated Outlines

`SelectionCompositor.Style` supports screen-space dashed outlines with zero extra GPU passes:

```swift
// Solid where visible, 6 px dashed at 35% opacity where hidden behind scene geometry.
let cadSelection = SelectionCompositor.Style.outline(
    color: accent,
    points: 2.5,
    displayScale: 2.0,
    occludedOpacity: 0.35,
    occludedDashLength: 6.0
)

// Animated marching-ants outline everywhere (advance `dashPhase` each frame).
let marchingAnts = SelectionCompositor.Style.outline(
    color: accent,
    width: 3.0,
    antialiased: true,
    dashLength: 6.0,
    dashPhase: Float(time * 24.0)
)
```

- Set `occludedDashLength > 0` with `dashLength = 0` for the classic CAD look (solid visible, dashed occluded).
- Set `dashLength > 0` to dash visible outlines too; when `occludedDashLength == 0`, occluded parts inherit `dashLength`.
- Requires `maskDepth` and `sceneDepth` (`DepthComparison.standard`, `.reversed`, or `.distance()`) to distinguish visible vs. occluded pixels.

## 5. Native Metal 4 (`iOS 26+` / `macOS 26+`)

On Metal 4 devices, `SelectionCompositor` encodes directly onto `MTL4CommandBuffer` and `MTL4RenderCommandEncoder` using `MTL4ArgumentTable` and `MTLResidencySet`.

1. **Precompile pipelines** with `MTL4Compiler`:
   ```swift
   try await compositor.prepare(
       maskDepthFormat: .r32Float,
       sceneDepthFormat: .r32Float,
       colorAttachmentFormat: .bgra8Unorm,
       compiler: compiler
   )
   ```
2. **Integrate with your frame lease** by conforming to `Metal4ResourceContext` (`commandBuffer`, `useAllocation(_:)`, `retainObject(_:)`, `makeArgumentTable(descriptor:)`) and calling `prepareOverlay(context:scratch:...)` + `encodeOverlay(into:context:overlay:...)` (or `encode(context:scratch:...)`).
3. **Standalone `MTL4CommandBuffer` overloads** are also available when you don't have a custom residency/lease wrapper.

## 6. Color Encoding & Wide-Gamut / EDR

- **`ColorEncoding.automatic`** (default): relies on hardware sRGB conversion for `_srgb` targets and stays linear on linear/float targets (`rgba16Float`).
- **`ColorEncoding.srgb`**: use when your renderer manually sRGB-encodes into a non-`_srgb` unorm target (such as a `.bgra8Unorm` `CAMetalDrawable`).
- **`ColorEncoding.linear`**: keeps all reads, blends, and writes in linear space.
- **`SelectionCompositor.srgbComponents(of:)`** converts `CGColor` through `CGColorSpace.extendedSRGB`, preserving Display P3 and extended-range (`> 1.0`) EDR values for `rgba16Float` targets.

## 7. Reproducing the Apple Silicon Benchmarks

Run the included headless benchmark and visual-comparison executable (`Benchmarks/SelectionEffectsBench`):

```bash
xcodebuild build -scheme SelectionEffectsBench -destination 'platform=macOS,arch=arm64'
# Run the built binary from DerivedData:
./SelectionEffectsBench --out Docs --iterations 40 --warmup 8
```

It prints real `MTLCommandBuffer.gpuStartTime`/`gpuEndTime` medians (`min`/`p95`) and `MTLTexture.allocatedSize` memory totals, and writes `Docs/benchmark-0.4.0.png` and `Docs/half-res-corners.png`.
