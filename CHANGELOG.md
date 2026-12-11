# Changelog

## 0.5.0

### Added
- **Per-object ID boundary seams**: Pass an optional `objectIDs` texture (`.r8Uint`, `.r16Uint`, or `.r32Uint`, matching `mask`'s size) to `SelectionCompositor.encode(...)`, `prepareOverlay(...)`, or `encodeDirectOverlay(...)` (including Metal 4 overloads) to draw crisp interior seams between adjacent selected objects that share the same style. Assign grouped shapes the same ID—or omit `objectIDs`—to keep merged silhouettes with zero extra bandwidth.
- **Dashed occluded & animated outlines**: Added `dashLength`, `occludedDashLength`, and `dashPhase` to `SelectionCompositor.Style` (all defaulting to `0` for solid outlines). Set `occludedDashLength` to draw solid outlines where visible and screen-space dashed outlines where hidden behind scene geometry, or `dashLength` + `dashPhase` for animated marching-ants contours—with zero extra GPU passes.
- **Apple Silicon benchmark & visual capture harness**: Added the `SelectionEffectsBench` executable target (`Benchmarks/SelectionEffectsBench`) to measure real Metal GPU timings (`gpuStartTime`/`gpuEndTime`), `MTLTexture.allocatedSize` memory savings, dark-mode comparison charts, and 400%-zoomed half-res corner PNGs.

### Changed
- **Wide-gamut & EDR color preservation**: `SelectionCompositor.srgbComponents(of:)` now converts through `CGColorSpace.extendedSRGB` (falling back to `.sRGB`), preserving Display P3 and extended-range (`> 1.0`) values for `rgba16Float` / EDR targets.

## 0.4.0

### Added
- **Fast `O(R)` GPU dilation & tile-skipping**: Replaced the full-screen `(2R+1)²` brute-force scan with empty-tile atomic skipping (`16×16` tiles), a single-pass `24×24` threadgroup-SRAM kernel for small radii (`r <= 4`), a two-pass separable `O(R)` horizontal/vertical pipeline for wider outlines (`r <= 64`, up to 2 distinct widths), and a tile-skipped fallback for `3+` distinct wide widths.
- **Half-resolution & mismatched-resolution mask support**: `SelectionCompositor` now accepts masks smaller than the target (such as `0.5×` Retina masks), measuring `Style.width` in target frame pixels and evaluating exact `2×2` sub-pixel box-SDF distance so diagonal corners remain smooth and rounded at full target resolution.
- **Zero-copy render-pass & in-pass alpha-blended overlays**:
  - `encode(commandBuffer:source:renderPassDescriptor:...)` composites directly into a render attachment (`CAMetalDrawable.texture`) without requiring `.shaderWrite` or a trailing copy pass.
  - `prepareOverlay(...)` + `encodeOverlay(into:overlay:...)` draws directly inside an active `MTLRenderCommandEncoder` / `MTL4RenderCommandEncoder` using hardware alpha blending and `discard_fragment()` on empty pixels.
  - `encodeDirectOverlay(...)` provides a zero-pre-pass single-pass fragment overlay for thin masks inside an active render encoder.
- **Native Metal 4 APIs** (`iOS 26.0`, `macOS 26.0`): Added `Metal4ResourceContext`, `MTL4Compiler` pipeline preparation, and native `MTL4CommandBuffer` / `MTL4RenderCommandEncoder` encoding overloads using `MTL4ArgumentTable` and `MTLResidencySet`.
- **`SelectionScratch`**: Reusable `.private` texture and `.shared` parameter-buffer pool supporting multi-frame in-flight retention and zero per-frame allocations across alternating resolutions.
- **Multi-style & styling upgrades**:
  - Added `.r16Uint` mask support (up to `4095` styles) and raised `.r8Uint` capacity from `127` to `255` styles (occluded state moved to the internal `rg16Uint` edge texture).
  - Added `Style.outlineAndHighlight(...)`, fractional `Float` widths (`maxWidth = 64`), `antialiased: Bool`, `Style.pixels(forPoints:displayScale:)`, point-sized `.outline(color:points:displayScale:)`, and `ColorEncoding` (`.automatic`, `.linear`, `.srgb`).

### Changed
- `SelectionCompositor.Style.width` is now `Float` (with `Int` convenience overloads retained for source compatibility).
- `SelectionCompositor.init(device:library:)` allows supplying a precompiled `MTLLibrary`.
- `SelectionEffectComponent.OutlineSelectionEffectStyle.maxWidth` increased from `32` to `64`; `SelectionEffectComponent` preserves fractional widths when passing styles to `SelectionRenderer`.

## 0.3.0

### Added
- `SelectionCompositor`: the outline and highlight passes as a renderer-agnostic Metal API. Give it a selection mask of style indices (`r8Uint`), an optional mask depth and scene depth, and a list of styles (color, width in pixels, highlight strength, occluded opacity); it composites the effects over your frame into a target texture. Use it from any Metal renderer, such as a ray marcher.
- Depth inputs can be depth textures (`depth32Float`, `depth32Float_stencil8`) or float color textures (`r32Float`, `r16Float`), compared as standard depth, reversed depth or ray distance (`SelectionCompositor.DepthComparison`). The scene depth can have a different size from the mask.
- `SelectionCompositor.srgbComponents(of:)` converts a `CGColor` for a style.

### Changed
- The RealityKit path (`installSelectionEffects()` on `RealityView` and `ARView`) draws its mask and hands it to `SelectionCompositor`. Its output is unchanged.
- The shaders decide whether a pixel is selected from the mask instead of the mask depth's clear value, so a mask depth needs no particular clear value.
- Mask indices with no style draw nothing (the styles buffer is padded to every index the mask can hold).

Earlier releases are described in their annotated tags (`git tag -n20`).
