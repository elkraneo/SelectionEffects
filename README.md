![SelectionEffects: selection effects for RealityKit, shaped like HoverEffectComponent](.github/banner.png)

Selection effects for RealityKit entities, shaped like RealityKit's `HoverEffectComponent`: add a component to select an entity, remove it to deselect. The outline and highlight are drawn as a Metal post-process: they keep a constant pixel width, follow moving entities, and leave your entities' meshes and materials untouched. The `.shader` effect drives an input of your own materials instead.

## Install

```swift
.package(url: "https://github.com/elkraneo/SelectionEffects.git", from: "0.5.0")
```

| | `RealityView` (SwiftUI) | `ARView` (UIKit / AppKit) |
|---|---|---|
| iOS | 26+ | 15+ |
| macOS | 26+ | 12+ |
| tvOS | 26+ | 26+ |
| visionOS | 1+, `.shader` only | — |

RealityKit has no post-processing on visionOS, so the outline and highlight aren't available there; `.shader` effects are. `.shader` needs iOS 18, macOS 15 or tvOS 26 (Shader Graph materials).

## Overview

Add a `SelectionEffectComponent` to an entity to show that it's selected; remove it to deselect. Unlike `HoverEffectComponent`, which reacts to the person's gaze or pointer, selection is your app's state, so the entity needs no `InputTargetComponent` or `CollisionComponent`.

```swift
entity.components.set(SelectionEffectComponent())   // default: outline in the system accent color
entity.components.remove(SelectionEffectComponent.self)
```

![Three white shapes on a gray floor, a cube, a sphere and a cylinder, the cube and cylinder slowly turning. Selection moves from one to the next: first the cube gets a yellow outline that follows its edges as it turns, then the sphere is tinted orange by the highlight, then the cylinder's own material fades from white to magenta through the shader effect. At the end all three are selected at once, then deselected, and the loop starts again.](https://elkraneo.com/content/images/2026/10/effects.gif)

### Hierarchical behavior

The effect applies to the entity's entire hierarchy: its descendants are drawn with it. For USD stages where a parent prim carries an aggregate mesh, `meshSelection:` can draw only the nearest meshes (`.nearestMeshes`) or the descendants first (`.preferDescendants`).

### Styles

`.outline` draws a pixel-exact ring around the silhouette. `width` is in pixels; `occludedOpacity` sets how visible the hidden parts are behind other geometry (`1` X-ray, `0` hidden, `0.3` Reality Composer Pro's look).

```swift
SelectionEffectComponent(.outline(.init(color: .systemYellow, width: 3, occludedOpacity: 0.3)))
```

![A navy wall stands on a gray floor. A white sphere and, below it, a white cube, both outlined in yellow, slide left and right behind the wall and out again. While the sphere is behind the wall, its outline still shows through as a dimmer yellow ring; the cube's outline disappears completely.](https://elkraneo.com/content/images/2026/10/occlusion-hidden-parts.gif)

*Sphere: `occludedOpacity: 0.3`. Cube: `0`.*

`.highlight` fills the silhouette with a translucent color. As with `HoverEffectComponent.HighlightHoverEffectStyle`, `strength` defaults to `1`; higher values are stronger.

```swift
SelectionEffectComponent(.highlight(.init(color: .systemOrange, strength: 1.5)))
```

A `nil` color uses the system accent color. Each entity can have its own effect, with a width of at most 64 pixels.

### Shader inputs

`.shader` is for your own look, like `HoverEffectComponent`'s `.shader`. While the entity is selected, the float input `SelectionIntensity` of its `ShaderGraphMaterial`s fades from 0 to 1, and back to 0 after you remove the component. Add that input to your material in Reality Composer Pro's Shader Graph and build any look from it.

```swift
let material = try await ShaderGraphMaterial(named: "/Root/SelectionMaterial", from: "Scene.usda", in: bundle)
entity.model?.materials = [material]
entity.components.set(SelectionEffectComponent(.shader(.init(fadeInDuration: 0.2, fadeOutDuration: 0.2))))
```

![Three white shapes on a gray floor: a cube, a sphere and a cylinder, each with its own Shader Graph material. Selection moves from one to the next and each one fades in its own look: yellow bands scroll up the turning cube, the sphere turns cyan and pulses, the cylinder blends to magenta. At the end all three are selected at once, then fade back to white.](https://elkraneo.com/content/images/2026/10/shader-looks.gif)

*Three Shader Graph materials, each reading `SelectionIntensity`: scrolling bands, a pulse, a tint.*

[Docs/SelectionShaderTemplate.usda](Docs/SelectionShaderTemplate.usda) is a minimal material that blends gray to orange. Set `parameterName:` to use a different input. Apple's `.shader` drives a built-in Hover State node; third-party code can't add Shader Graph nodes, so this effect writes the material input instead. Materials without the input are left unchanged.

### Differences from HoverEffectComponent

- No `spotlight`: it follows where the person looks, which has no meaning for selection.
- No `GroupID`: your code decides what's selected, so you choose the group when you add the components.
- No `OpacityFunction`: the outline and highlight are drawn after rendering and can't see material opacity, so on transparent materials they draw as if the material were opaque.

## Draw the effects

Install them once per view. On visionOS, `content.installSelectionEffects()` only starts the system that drives `.shader` effects.

**RealityView**, in the make closure. The scene needs a camera entity with `PerspectiveCameraComponent`; pass it as `camera:` if the scene can contain other cameras:

```swift
RealityView { content in
    content.installSelectionEffects()
    // add your camera and content
}
```

This sets the view's custom post-processing effect, replacing any other one. To capture the frame or add your own effect, pass a `frameHandler`: it runs on the render thread with each frame, after the selection effects are encoded. Encode your work into `frame.commandBuffer` before the handler returns, and don't keep the frame afterwards.

```swift
content.installSelectionEffects(frameHandler: { frame in
    // frame.commandBuffer, frame.texture (read or draw), frame.depthTexture
})
```

**ARView**:

```swift
arView.installSelectionEffects()
arView.removeSelectionEffects()
```

Render callbacks you've already set are kept and run before the effects.

## Use with your own Metal renderer

The outline and highlight passes don't depend on RealityKit. `SelectionCompositor` takes a selection mask your renderer draws and composites the effects over your frame, so a rasterizer or a ray marcher gets the same constant-width outlines:

- `mask`: an `r8Uint` (up to 255 styles) or `r16Uint` (up to 4095 styles) texture at full resolution or lower resolution (such as half-res `0.5×`), holding each selected texel's 1-based index into `styles` (0 elsewhere).
- `maskDepth` (optional): the nearest selected surface's depth at each masked texel (matching `mask`'s size).
- `sceneDepth` (optional): the depth of the whole frame; it can have a different size from the mask.
- `objectIDs` (optional): an `r8Uint`, `r16Uint`, or `r32Uint` texture matching `mask`'s size; draws crisp interior seams wherever two distinct non-zero object IDs meet (omit, or share an ID, to keep merged silhouettes).

Depths can be depth textures (`depth32Float`) or float color textures (`r32Float`, `r16Float`), such as a ray marcher's hit distances; `DepthComparison` says how they compare (`.standard`, `.reversed`, `.distance()`). With both depths, hidden parts are drawn at the style's `occludedOpacity`; without them, everything is drawn as visible.

```swift
let compositor = try SelectionCompositor(device: device)
let scratch = SelectionScratch(device: device)
let accent = SelectionCompositor.srgbComponents(of: NSColor.controlAccentColor.cgColor) ?? [0, 0.48, 1, 1]

// Recommended fast path: prepare dilation from a 0.5× mask, then draw
// inside your existing render pass with zero extra full-screen RT.
let overlay = try compositor.prepareOverlay(
    commandBuffer: commandBuffer,
    targetSize: (drawable.texture.width, drawable.texture.height),
    mask: selectionMask,        // full-res or half-res (.r8Uint / .r16Uint)
    maskDepth: selectionDistance,
    sceneDepth: sceneDistance,
    objectIDs: selectionIDs,    // optional: crisp interior seams between distinct IDs
    styles: [
        .outline(color: accent, points: 2.5, displayScale: 2.0, occludedOpacity: 0.35, occludedDashLength: 6),
        .highlight(color: accent, strength: 0.15),
    ],
    depth: .distance(),
    colorAttachmentFormat: .bgra8Unorm,
    colorEncoding: .srgb,
    scratch: scratch
)
try compositor.encodeOverlay(into: renderEncoder, overlay: overlay, colorAttachmentFormat: .bgra8Unorm)
```

`SelectionCompositor` supports four encoding paths depending on your renderer's frame graph:

| Path | Extra Full-Screen RT? | When to Use |
| --- | :---: | --- |
| `prepareOverlay` + `encodeOverlay(into:)` | **No** | Fastest path — blends directly inside your existing render pass (Metal 3 & Metal 4). |
| `encodeDirectOverlay(into:)` | **No** | Single-pass in-pass overlay with no compute pre-pass (ideal for thin `0.5×` masks). |
| `encode(..., renderPassDescriptor:)` | Yes (`source`) | Zero-copy composite into a `CAMetalDrawable` without `.shaderWrite`. |
| `encode(..., source:target:)` | Yes (`source` + `target`) | Compute-only post-process pipelines. |

See [Docs/MetalIntegration.md](Docs/MetalIntegration.md) for the complete custom Metal & Metal 4 guide (`Metal4ResourceContext`, `SelectionScratch`, `objectIDs:` seams, dashed/animated outlines, and wide-gamut/EDR `ColorEncoding`).

Colors are extended-sRGB RGBA (`srgbComponents(of:)` preserves Display P3 and EDR values); widths are in target frame pixels (fractional widths supported), up to 64 pixels. `encode` validates its inputs and throws before encoding anything when one is unusable. The compositor is safe to use from any thread and can serve several views. It's available on every supported platform, visionOS included (Metal 4 APIs require iOS 26 / macOS 26).

### Performance (Apple Silicon)

Measured on an Apple M1 at `2360×1640` (`.bgra8Unorm`, `colorEncoding: .srgb`, `antialiased: true`, median of 40 GPU runs via `SelectionEffectsBench`):

| Mode | 5 px (`2.5 pt @ 2×`) | 16 px (wide) | Aux RT + Scratch (`5 px`) | Memory Saved |
| --- | ---: | ---: | ---: | ---: |
| `0.3.0` `(2R+1)²` brute-force (`1×`) | 9.05 ms (`1.0×`) | 91.30 ms (`1.0×`) | 23.2 MB | — |
| `0.4.0` `O(R)` tile-skipped (`1×` zero-copy RP) | 2.47 ms (`3.7×`) | 3.10 ms (`29.5×`) | 49.5 MB | — |
| `0.4.0` `0.5×` mask + `encodeOverlay(into:)` | **0.70 ms (`13.0×`)** | **0.98 ms (`93.2×`)** | **5.0 MB** | **18.2 MB** |

Using `encodeOverlay(into:)` inside your existing render pass eliminates the separate full-screen source RT (`15.3 MB` at `2360×1640`, `57.2 MB` at `5120×2880`). On the `1×` occluded path (`r32Float` ray distance, `5 px`), `0.4.0` drops from `10.08 ms` to `2.92 ms` (`3.5×` faster).

![Apple M1 GPU benchmark comparing 0.3.0 brute-force, 0.4.0 O(R) tile-skipped, and 0.4.0 0.5x mask with encodeOverlay](Docs/benchmark-0.4.0.png)

Even with a `0.5×` mask, `SelectionCompositor` evaluates a `2×2` sub-pixel box-SDF at full target resolution so corners stay smooth and rounded instead of stair-stepping:

![600% zoomed side-by-side comparison of naive 0.5x mask upsampling vs 0.4.0+ 2x2 sub-pixel box-SDF on a curved silhouette](Docs/half-res-corners.png)

Reproduce both charts and timings on your own GPU with the `SelectionEffectsBench` executable target (`Benchmarks/SelectionEffectsBench`).

## Notes

- Call `SelectionEffectComponent.preloadGeometry(of:)` after loading selectable entities. The first read of a mesh is slow (~100 ms for 46k vertices); later frames reuse it.
- Mesh swaps and hierarchy changes are picked up automatically. After editing a mesh in place (`MeshResource.replace(with:)`, a `LowLevelMesh` buffer update), call `SelectionEffectComponent.reloadGeometry(of:)`.
- Cached geometry of released entities is dropped while any view draws selection effects. `SelectionEffectComponent.clearGeometryCache()` frees it all, for example after closing the last view.
- If your own systems move selected entities, run them before `SelectionEffectSystem` (`static var dependencies: [SystemDependency] { [.before(SelectionEffectSystem.self)] }`), or outlines lag a frame behind.
- `installSelectionEffects()` attaches the post-process on the first frame. On macOS 27, setting a `RealityView`'s `customPostProcessing` before the view has rendered crashes inside RealityKit, even with a pass-through effect. Reported as FB25173230; details and a standalone reproduction: [Docs/PostProcessTiming.md](Docs/PostProcessTiming.md).
- `installSelectionEffects()` adds one hidden entity named `SelectionEffects` to the view's content (it carries the view's renderer).
- Run-tested on macOS 27, with RealityView and ARView, including `.shader`. iOS, tvOS and visionOS are build-tested. `SelectionCompositor` is tested offscreen with pixel checks.

### Known limitations

- RealityKit's entity queries don't return the meshes USDKit's `USDStageComponent` generates (on macOS 27, USDKit marks them hidden through SPI). The system finds selected ones by walking the subtrees of `USDStageComponent` entities every few frames, so their selection can appear up to ~100 ms late. Deselecting is immediate. To find those entities in your own code, use `entity.descendants(where:)` on the stage entity. Reported as FB25173225; details and a standalone reproduction: [Docs/USDKitHiddenEntities.md](Docs/USDKitHiddenEntities.md).
- A USDKit-generated entity that your code moves out of its stage before the next scan isn't found. (Removing `USDStageComponent` removes the generated entities, so this only happens when you reparent them yourself.)
- Instanced meshes (`MeshInstancesComponent`) are outlined once, at the entity's transform, not at each instance.
- Skinned and blend-shape meshes are outlined in their rest pose: the outline doesn't follow skeletal or vertex deformation.
- In the RealityKit path, all selections share one silhouette mask so overlapping selected entities merge their silhouettes. When using `SelectionCompositor` directly, pass `objectIDs:` to draw interior seams between adjacent selected objects.
- At most 255 distinct styles can be drawn at once with an `r8Uint` mask (4095 with `r16Uint`); extra styles reuse the last slot (a warning is logged in the RealityKit path).
- Dilation uses tile-skipped threadgroup-cached `O(R)` separable passes (or single-pass `24×24` threadgroup SRAM for small widths) at the mask's resolution; widths are capped at 64 target pixels.
- Every frame, the system walks each selected entity's hierarchy (to pick up mesh, material and hierarchy changes). Very large or deeply nested selections cost main-thread time in proportion.
- `.shader` effects are driven in every scene once the system is registered, like hover effects; `removeSelectionEffects()` stops only the post-process. Remove the component to stop a shader effect.

Custom Metal & Metal 4 integration: [Docs/MetalIntegration.md](Docs/MetalIntegration.md). How the API relates to hover effects, Hydra and Reality Composer Pro: [Docs/Precedents.md](Docs/Precedents.md). The outline technique is explained in [RealityKit Outline Selection](https://elkraneo.com/realitykit-outline-selection/). It began as [PostProcessOutline](https://github.com/elkraneo/PostProcessOutline), which remains available as a standalone renderer.

See [`Examples/`](Examples) for a working app with both views.

## License

This project is available under the MIT license.
See the LICENSE file for more info.
