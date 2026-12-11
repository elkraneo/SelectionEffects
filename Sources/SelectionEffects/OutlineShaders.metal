//
//  OutlineShaders.metal
//  SelectionEffects
//

#include <metal_stdlib>
using namespace metal;

// One entry per selection style, indexed by style (index 0 is unused).
// Matches `SelectionCompositor.GPUStyle` (64 bytes, 16-byte aligned).
struct SelectionStyle {
    float4 color;              // linear RGB + blend alpha (outline color, or highlight color for kind == 1)
    float4 fillColor;          // linear RGB + blend alpha (fill color for kind == 2)
    float  occludedOpacity;    // alpha multiplier where the selection is hidden
    float  strength;           // highlight: multiplies fill alpha
    float  width;              // outline width in target pixels (0 for highlight)
    uint   kind;               // 0 = outline, 1 = highlight, 2 = outlineAndHighlight
    uint   antialiased;        // 0 = crisp step (dist <= width), 1 = smooth 1px AA falloff
    float  dashLength;         // visible outline dash length in target pixels (0 = solid)
    float  occludedDashLength; // occluded outline dash length in target pixels (0 = solid / falls back to dashLength)
    float  dashPhase;          // animated dash phase offset in target pixels
};

// Matches `SelectionCompositor.DilateParams` (48 bytes).
struct DilateParams {
    uint2  maskSize;
    uint2  targetSize;
    float2 slotWidths;       // distinct effective outline widths for 2-slot separable mode (0 = unused)
    int    rx;               // search radius X in mask texels
    int    ry;               // search radius Y in mask texels
    uint   styleCount;       // total entries in styles buffer (including unused index 0)
    uint   useSceneDepth;    // 0: no scene depth, treat everything as visible
    uint   reversedZ;        // 1: nearer is larger
    float  epsilon;          // tolerance when comparing the two depths
};

// Matches `SelectionCompositor.CompositeParams` (64 bytes).
struct CompositeParams {
    uint2  targetSize;
    uint2  maskSize;
    uint   styleCount;
    uint   hasEdge;          // 1 if edgeTex holds dilated outline info, 0 if no outlines
    uint   colorMode;        // 0 = linear, 1 = encode linear->sRGB on write, 2 = decode sRGB source + encode sRGB target
    uint   useSceneDepth;
    uint   reversedZ;
    float  epsilon;
    int    directRadiusX;    // search radius X for single-pass direct overlay
    int    directRadiusY;    // search radius Y for single-pass direct overlay
    uint   hasObjectIDs;     // 1 if objectIDTex is bound for per-object boundary seams
    uint   _pad0;
    uint   _pad1;
    uint   _pad2;
};

constant uint kEdgeOccludedBit = 0x8000u;
constant uint kEdgeStyleMask   = 0x7FFFu;
constant int  kMaxSeparableRadius = 64;
constant int  kFast2DRadius = 4;

// How the two depth inputs of the dilate and composite shaders are stored
// (set per pipeline by `SelectionCompositor`):
// false: a depth texture (`depth32Float`, `depth32Float_stencil8`), read as depth2d;
// true:  a float color texture (`r32Float`, `r16Float`; e.g. a ray-march
//        distance), read as texture2d, its red channel holding the depth.
constant bool kMaskDepthIsFloat  [[function_constant(0)]];
constant bool kSceneDepthIsFloat [[function_constant(1)]];
constant bool kMaskDepthIsDepth  = !kMaskDepthIsFloat;
constant bool kSceneDepthIsDepth = !kSceneDepthIsFloat;

static inline float loadDepth(depth2d<float, access::read> t, uint2 p) { return t.read(p); }
static inline float loadDepth(texture2d<float, access::read> t, uint2 p) { return t.read(p).r; }

// MARK: - Pass 1: Mask (RealityKit path)

struct MaskUniforms {
    float4x4 mvp;
};

vertex float4 outlineMaskVertex(
    const device float3* positions       [[buffer(0)]],
    constant MaskUniforms& u             [[buffer(1)]],
    uint vid                             [[vertex_id]]
) {
    return u.mvp * float4(positions[vid], 1.0);
}

fragment uint outlineMaskFragment(
    float4 position           [[position]],
    constant uint& styleIndex [[buffer(0)]]
) {
    return styleIndex;
}

// MARK: - Depth Occlusion Helper

// Is the selected surface at `p` (in mask texel coordinates) hidden behind scene geometry?
//
// Takes the nearest selected depth in a 3x3 neighborhood and the farthest scene
// depth around the same spot before comparing, suppressing silhouette-edge
// rasterization and TAA mismatches.
template <typename MaskDepth, typename SceneDepth>
static bool isOccluded(
    uint2 p,
    texture2d<uint, access::read> maskTex,
    MaskDepth maskDepth,
    SceneDepth sceneDepth,
    uint useSceneDepth,
    uint reversedZ,
    float epsilon
) {
    if (useSceneDepth == 0u) return false;
    const bool rev = reversedZ != 0u;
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
                const float m = loadDepth(maskDepth, uint2(q));
                selected = !found ? m : (rev ? max(selected, m) : min(selected, m));
                found = true;
            }
            const int2 sq = clamp(int2((float2(q) + 0.5f) * scale), int2(0), int2(sw - 1, sh - 1));
            const float d = loadDepth(sceneDepth, uint2(sq));
            scene = rev ? min(scene, d) : max(scene, d);
        }
    }
    if (!found) return false;
    return rev ? selected < scene - epsilon
               : selected > scene + epsilon;
}

#define SELECTION_IS_OCCLUDED(p, useD, revZ, eps) ( \
    kMaskDepthIsFloat \
        ? (kSceneDepthIsFloat ? isOccluded(p, maskTex, maskDepthF, sceneDepthF, useD, revZ, eps) \
                              : isOccluded(p, maskTex, maskDepthF, sceneDepthD, useD, revZ, eps)) \
        : (kSceneDepthIsFloat ? isOccluded(p, maskTex, maskDepthD, sceneDepthF, useD, revZ, eps) \
                              : isOccluded(p, maskTex, maskDepthD, sceneDepthD, useD, revZ, eps)))

// MARK: - Distance & Edge Packing Helpers

static inline float effectiveWidth(SelectionStyle s) {
    return s.width + (s.antialiased != 0u ? 0.5f : 0.0f);
}

static inline bool isOutlineStyle(uint s, constant DilateParams& params, constant SelectionStyle* styles) {
    return s != 0u && s < params.styleCount && styles[s].kind != 1u && styles[s].width > 0.0f;
}

static inline float targetDistanceSq(int dx, int dy, float2 scale, bool isFullRes) {
    if (isFullRes) {
        return float(dx * dx + dy * dy);
    }
    const float2 boxOffset = max(abs(float2(dx, dy)) - 0.5f, float2(0.0f)) * scale;
    const float d = length(boxOffset) + 0.5f;
    return d * d;
}

static inline uint2 packEdge(int dx, int dy, uint style, bool occluded) {
    const uint packedOffset = (uint(dx + 128) & 0xFFu) | ((uint(dy + 128) & 0xFFu) << 8);
    const uint packedStyle = (style & kEdgeStyleMask) | (occluded ? kEdgeOccludedBit : 0u);
    return uint2(packedOffset, packedStyle);
}

// MARK: - Pass 2A: Fast Single-Pass Threadgroup-Tiled 2D Dilate (rx, ry <= 4)

// Loads a (16+8)x(16+8) = 24x24 mask tile into threadgroup memory (1,152 bytes).
// Skips empty tiles in O(1) via atomic_uint; active border pixels scan the
// small neighborhood in on-chip SRAM with zero global texture reads in the loop.
kernel void outlineDilateFast2D(
    texture2d<uint, access::read>  maskTex     [[texture(0)]],
    texture2d<uint, access::write> edgeTex     [[texture(1)]],
    depth2d<float, access::read>   maskDepthD  [[texture(2), function_constant(kMaskDepthIsDepth)]],
    depth2d<float, access::read>   sceneDepthD [[texture(3), function_constant(kSceneDepthIsDepth)]],
    texture2d<float, access::read> maskDepthF  [[texture(6), function_constant(kMaskDepthIsFloat)]],
    texture2d<float, access::read> sceneDepthF [[texture(7), function_constant(kSceneDepthIsFloat)]],
    constant DilateParams&         params      [[buffer(0)]],
    constant SelectionStyle*       styles      [[buffer(1)]],
    uint2 gid                                  [[thread_position_in_grid]],
    uint2 tid                                  [[thread_position_in_threadgroup]],
    uint2 tgid                                 [[threadgroup_position_in_grid]]
) {
    threadgroup uint16_t tgMask[24][24];
    threadgroup atomic_uint tgHasOutline;

    const int mw = int(params.maskSize.x);
    const int mh = int(params.maskSize.y);
    const int rx = min(params.rx, kFast2DRadius);
    const int ry = min(params.ry, kFast2DRadius);
    const int tileW = 16 + 2 * rx;
    const int tileH = 16 + 2 * ry;
    const int baseX = int(tgid.x) * 16 - rx;
    const int baseY = int(tgid.y) * 16 - ry;

    if (tid.x == 0u && tid.y == 0u) {
        atomic_store_explicit(&tgHasOutline, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool localHasOutline = false;
    for (int ly = int(tid.y); ly < tileH; ly += 16) {
        const int my = baseY + ly;
        for (int lx = int(tid.x); lx < tileW; lx += 16) {
            const int mx = baseX + lx;
            uint16_t val = 0u;
            if (mx >= 0 && mx < mw && my >= 0 && my < mh) {
                const uint s = maskTex.read(uint2(mx, my)).r;
                if (s < params.styleCount) {
                    val = uint16_t(s);
                    if (s != 0u && styles[s].kind != 1u && styles[s].width > 0.0f) {
                        localHasOutline = true;
                    }
                }
            }
            tgMask[ly][lx] = val;
        }
    }
    if (localHasOutline) {
        atomic_fetch_or_explicit(&tgHasOutline, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gid.x >= params.maskSize.x || gid.y >= params.maskSize.y) return;

    if (atomic_load_explicit(&tgHasOutline, memory_order_relaxed) == 0u) {
        edgeTex.write(uint4(0), gid);
        return;
    }

    const int cx = int(tid.x) + rx;
    const int cy = int(tid.y) + ry;
    if (tgMask[cy][cx] != 0u) {
        edgeTex.write(uint4(0), gid);
        return;
    }

    const bool isFullRes = (params.maskSize.x == params.targetSize.x && params.maskSize.y == params.targetSize.y);
    const float2 scale = isFullRes ? float2(1.0f) : float2(params.targetSize) / float2(params.maskSize);
    const float margin = isFullRes ? 0.0f : 0.75f * max(scale.x, scale.y);

    uint bestStyle = 0u;
    int bestDx = 0;
    int bestDy = 0;
    float bestDist2 = FLT_MAX;

    for (int dy = -ry; dy <= ry; ++dy) {
        for (int dx = -rx; dx <= rx; ++dx) {
            const uint s = uint(tgMask[cy + dy][cx + dx]);
            if (s == 0u) continue;
            const SelectionStyle st = styles[s];
            if (st.kind == 1u || st.width <= 0.0f) continue;

            const float d2 = targetDistanceSq(dx, dy, scale, isFullRes);
            if (d2 >= bestDist2) continue;
            const float limit = effectiveWidth(st) + margin;
            if (d2 > limit * limit) continue;

            bestStyle = s;
            bestDx = dx;
            bestDy = dy;
            bestDist2 = d2;
        }
    }

    if (bestStyle == 0u) {
        edgeTex.write(uint4(0), gid);
        return;
    }

    const uint2 seedPixel = uint2(int2(gid) + int2(bestDx, bestDy));
    const bool hidden = SELECTION_IS_OCCLUDED(seedPixel, params.useSceneDepth, params.reversedZ, params.epsilon);
    edgeTex.write(uint4(packEdge(bestDx, bestDy, bestStyle, hidden), 0u, 0u), gid);
}

// MARK: - Pass 2B: Separable O(R) Two-Slot Horizontal + Vertical Dilate (rx, ry <= 64)

// Horizontal pass: computes nearest horizontal outline seed per active slot
// (up to 2 distinct effective widths) in threadgroup SRAM (16 x 144 x 2B = 4.6 KB).
kernel void outlineDilateH(
    texture2d<uint, access::read>  maskTex  [[texture(0)]],
    texture2d<uint, access::write> edgeHTex [[texture(1)]],
    constant DilateParams&         params   [[buffer(0)]],
    constant SelectionStyle*       styles   [[buffer(1)]],
    uint2 gid                               [[thread_position_in_grid]],
    uint2 tid                               [[thread_position_in_threadgroup]],
    uint2 tgid                              [[threadgroup_position_in_grid]]
) {
    threadgroup uint16_t tgRow[16][144];
    threadgroup atomic_uint tgHasOutline;

    const int mw = int(params.maskSize.x);
    const int mh = int(params.maskSize.y);
    const int rx = min(params.rx, kMaxSeparableRadius);
    const int stripW = 16 + 2 * rx;
    const int baseX = int(tgid.x) * 16 - rx;
    const int my = int(gid.y);

    if (tid.x == 0u && tid.y == 0u) {
        atomic_store_explicit(&tgHasOutline, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool localHasOutline = false;
    if (my < mh) {
        for (int lx = int(tid.x); lx < stripW; lx += 16) {
            const int mx = baseX + lx;
            uint16_t val = 0u;
            if (mx >= 0 && mx < mw) {
                const uint s = maskTex.read(uint2(mx, my)).r;
                if (isOutlineStyle(s, params, styles)) {
                    val = uint16_t(s);
                    localHasOutline = true;
                }
            }
            tgRow[tid.y][lx] = val;
        }
    }
    if (localHasOutline) {
        atomic_fetch_or_explicit(&tgHasOutline, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gid.x >= params.maskSize.x || gid.y >= params.maskSize.y) return;

    if (atomic_load_explicit(&tgHasOutline, memory_order_relaxed) == 0u) {
        edgeHTex.write(uint4(0), gid);
        return;
    }

    const float w0 = params.slotWidths.x;
    const float w1 = params.slotWidths.y;
    const bool hasSlot1 = w1 > 0.0f;
    const int cx = int(tid.x) + rx;

    int dx0 = 0;
    uint style0 = 0u;
    int dx1 = 0;
    uint style1 = 0u;

    // Outward scan from d = 0..rx: negative side checked before positive side
    // to preserve tie-breaking order. Stops as soon as all active slots find a seed.
    const uint centerS = uint(tgRow[tid.y][cx]);
    if (centerS != 0u) {
        if (!hasSlot1 || abs(effectiveWidth(styles[centerS]) - w0) < 1e-4f) {
            style0 = centerS;
            dx0 = 0;
        } else {
            style1 = centerS;
            dx1 = 0;
        }
    }

    for (int d = 1; d <= rx; ++d) {
        if (style0 != 0u && (!hasSlot1 || style1 != 0u)) break;

        // Check -d first, then +d.
        const int offsets[2] = { -d, d };
        for (int k = 0; k < 2; ++k) {
            const int dx = offsets[k];
            const uint s = uint(tgRow[tid.y][cx + dx]);
            if (s == 0u) continue;
            if (!hasSlot1 || abs(effectiveWidth(styles[s]) - w0) < 1e-4f) {
                if (style0 == 0u) { style0 = s; dx0 = dx; }
            } else {
                if (style1 == 0u) { style1 = s; dx1 = dx; }
            }
        }
    }

    edgeHTex.write(uint4(
        uint(dx0 + 32768),
        style0,
        uint(dx1 + 32768),
        style1
    ), gid);
}

// Vertical pass: combines horizontal candidates vertically in O(R) using
// an 8x16 threadgroup (144 x 8 x 8B = 9.2 KB threadgroup SRAM).
kernel void outlineDilateV(
    texture2d<uint, access::read>  maskTex     [[texture(0)]],
    texture2d<uint, access::read>  edgeHTex    [[texture(1)]],
    texture2d<uint, access::write> edgeTex     [[texture(4)]],
    depth2d<float, access::read>   maskDepthD  [[texture(2), function_constant(kMaskDepthIsDepth)]],
    depth2d<float, access::read>   sceneDepthD [[texture(3), function_constant(kSceneDepthIsDepth)]],
    texture2d<float, access::read> maskDepthF  [[texture(6), function_constant(kMaskDepthIsFloat)]],
    texture2d<float, access::read> sceneDepthF [[texture(7), function_constant(kSceneDepthIsFloat)]],
    constant DilateParams&         params      [[buffer(0)]],
    constant SelectionStyle*       styles      [[buffer(1)]],
    uint2 gid                                  [[thread_position_in_grid]],
    uint2 tid                                  [[thread_position_in_threadgroup]],
    uint2 tgid                                 [[threadgroup_position_in_grid]]
) {
    threadgroup ushort4 tgCol[144][8];
    threadgroup atomic_uint tgHasCandidate;

    const int mw = int(params.maskSize.x);
    const int mh = int(params.maskSize.y);
    const int ry = min(params.ry, kMaxSeparableRadius);
    const int stripH = 16 + 2 * ry;
    const int baseY = int(tgid.y) * 16 - ry;
    const int mx = int(gid.x);

    if (tid.x == 0u && tid.y == 0u) {
        atomic_store_explicit(&tgHasCandidate, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool localHasCandidate = false;
    if (mx < mw) {
        for (int ly = int(tid.y); ly < stripH; ly += 16) {
            const int my = baseY + ly;
            ushort4 val = ushort4(0);
            if (my >= 0 && my < mh) {
                const uint4 readVal = edgeHTex.read(uint2(mx, my));
                val = ushort4(readVal);
                if (val.y != 0u || val.w != 0u) {
                    localHasCandidate = true;
                }
            }
            tgCol[ly][tid.x] = val;
        }
    }
    if (localHasCandidate) {
        atomic_fetch_or_explicit(&tgHasCandidate, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gid.x >= params.maskSize.x || gid.y >= params.maskSize.y) return;

    if (atomic_load_explicit(&tgHasCandidate, memory_order_relaxed) == 0u) {
        edgeTex.write(uint4(0), gid);
        return;
    }

    if (maskTex.read(gid).r != 0u) {
        edgeTex.write(uint4(0), gid);
        return;
    }

    const bool isFullRes = (params.maskSize.x == params.targetSize.x && params.maskSize.y == params.targetSize.y);
    const float2 scale = isFullRes ? float2(1.0f) : float2(params.targetSize) / float2(params.maskSize);
    const float margin = isFullRes ? 0.0f : 0.75f * max(scale.x, scale.y);
    const int cy = int(tid.y) + ry;

    uint bestStyle = 0u;
    int bestDx = 0;
    int bestDy = 0;
    float bestDist2 = FLT_MAX;

    for (int dy = -ry; dy <= ry; ++dy) {
        const ushort4 entry = tgCol[cy + dy][tid.x];
        if (entry.y != 0u) {
            const uint s = uint(entry.y);
            const int dx = int(entry.x) - 32768;
            const float d2 = targetDistanceSq(dx, dy, scale, isFullRes);
            if (d2 < bestDist2) {
                const float limit = effectiveWidth(styles[s]) + margin;
                if (d2 <= limit * limit) {
                    bestStyle = s;
                    bestDx = dx;
                    bestDy = dy;
                    bestDist2 = d2;
                }
            }
        }
        if (entry.w != 0u) {
            const uint s = uint(entry.w);
            const int dx = int(entry.z) - 32768;
            const float d2 = targetDistanceSq(dx, dy, scale, isFullRes);
            if (d2 < bestDist2) {
                const float limit = effectiveWidth(styles[s]) + margin;
                if (d2 <= limit * limit) {
                    bestStyle = s;
                    bestDx = dx;
                    bestDy = dy;
                    bestDist2 = d2;
                }
            }
        }
    }

    if (bestStyle == 0u) {
        edgeTex.write(uint4(0), gid);
        return;
    }

    const uint2 seedPixel = uint2(int2(gid) + int2(bestDx, bestDy));
    const bool hidden = SELECTION_IS_OCCLUDED(seedPixel, params.useSceneDepth, params.reversedZ, params.epsilon);
    edgeTex.write(uint4(packEdge(bestDx, bestDy, bestStyle, hidden), 0u, 0u), gid);
}

// MARK: - Pass 2C: Multi-Width Fallback Tiled 2D Dilate (>2 distinct outline widths with R > 4)

// Uses a 16x16 threadgroup tile scan to skip empty regions immediately, and
// limits 2D global reads strictly to pixels within active border tiles.
kernel void outlineDilateTiled2D(
    texture2d<uint, access::read>  maskTex     [[texture(0)]],
    texture2d<uint, access::write> edgeTex     [[texture(1)]],
    depth2d<float, access::read>   maskDepthD  [[texture(2), function_constant(kMaskDepthIsDepth)]],
    depth2d<float, access::read>   sceneDepthD [[texture(3), function_constant(kSceneDepthIsDepth)]],
    texture2d<float, access::read> maskDepthF  [[texture(6), function_constant(kMaskDepthIsFloat)]],
    texture2d<float, access::read> sceneDepthF [[texture(7), function_constant(kSceneDepthIsFloat)]],
    constant DilateParams&         params      [[buffer(0)]],
    constant SelectionStyle*       styles      [[buffer(1)]],
    uint2 gid                                  [[thread_position_in_grid]],
    uint2 tid                                  [[thread_position_in_threadgroup]],
    uint2 tgid                                 [[threadgroup_position_in_grid]]
) {
    threadgroup atomic_uint tgHasOutline;

    const int mw = int(params.maskSize.x);
    const int mh = int(params.maskSize.y);
    const int rx = params.rx;
    const int ry = params.ry;
    const int tileW = 16 + 2 * rx;
    const int tileH = 16 + 2 * ry;
    const int baseX = int(tgid.x) * 16 - rx;
    const int baseY = int(tgid.y) * 16 - ry;

    if (tid.x == 0u && tid.y == 0u) {
        atomic_store_explicit(&tgHasOutline, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool localHasOutline = false;
    for (int ly = int(tid.y); ly < tileH && !localHasOutline; ly += 16) {
        const int my = baseY + ly;
        if (my < 0 || my >= mh) continue;
        for (int lx = int(tid.x); lx < tileW; lx += 16) {
            const int mx = baseX + lx;
            if (mx < 0 || mx >= mw) continue;
            const uint s = maskTex.read(uint2(mx, my)).r;
            if (isOutlineStyle(s, params, styles)) {
                localHasOutline = true;
                break;
            }
        }
    }
    if (localHasOutline) {
        atomic_fetch_or_explicit(&tgHasOutline, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gid.x >= params.maskSize.x || gid.y >= params.maskSize.y) return;

    if (atomic_load_explicit(&tgHasOutline, memory_order_relaxed) == 0u) {
        edgeTex.write(uint4(0), gid);
        return;
    }

    if (maskTex.read(gid).r != 0u) {
        edgeTex.write(uint4(0), gid);
        return;
    }

    const bool isFullRes = (params.maskSize.x == params.targetSize.x && params.maskSize.y == params.targetSize.y);
    const float2 scale = isFullRes ? float2(1.0f) : float2(params.targetSize) / float2(params.maskSize);
    const float margin = isFullRes ? 0.0f : 0.75f * max(scale.x, scale.y);

    uint bestStyle = 0u;
    int bestDx = 0;
    int bestDy = 0;
    float bestDist2 = FLT_MAX;

    for (int dy = -ry; dy <= ry; ++dy) {
        const int ny = int(gid.y) + dy;
        if (ny < 0 || ny >= mh) continue;
        for (int dx = -rx; dx <= rx; ++dx) {
            const int nx = int(gid.x) + dx;
            if (nx < 0 || nx >= mw) continue;
            const uint s = maskTex.read(uint2(nx, ny)).r;
            if (!isOutlineStyle(s, params, styles)) continue;

            const float d2 = targetDistanceSq(dx, dy, scale, isFullRes);
            if (d2 >= bestDist2) continue;
            const float limit = effectiveWidth(styles[s]) + margin;
            if (d2 > limit * limit) continue;

            bestStyle = s;
            bestDx = dx;
            bestDy = dy;
            bestDist2 = d2;
        }
    }

    if (bestStyle == 0u) {
        edgeTex.write(uint4(0), gid);
        return;
    }

    const uint2 seedPixel = uint2(int2(gid) + int2(bestDx, bestDy));
    const bool hidden = SELECTION_IS_OCCLUDED(seedPixel, params.useSceneDepth, params.reversedZ, params.epsilon);
    edgeTex.write(uint4(packEdge(bestDx, bestDy, bestStyle, hidden), 0u, 0u), gid);
}

// MARK: - Color Space & Overlay Evaluation Helpers

static inline float3 encodeSRGB(float3 c) {
    c = saturate(c);
    return select(1.055f * pow(c, 1.0f / 2.4f) - 0.055f, 12.92f * c, c <= 0.0031308f);
}

static inline float3 decodeSRGB(float3 c) {
    float3 a = abs(c);
    float3 lin = select(pow((a + 0.055f) / 1.055f, 2.4f), a / 12.92f, a <= 0.04045f);
    return copysign(lin, c);
}

// Screen-space diagonal dash factor in 0...1 (0 = gap, 1 = dash).
// When occluded, prefers `occludedDashLength` if > 0, otherwise falls back to `dashLength`.
static inline float dashFactor(uint2 pix, thread const SelectionStyle& s, bool hidden) {
    const float dLen = hidden
        ? (s.occludedDashLength > 0.0f ? s.occludedDashLength : s.dashLength)
        : s.dashLength;
    if (dLen <= 0.0f) return 1.0f;
    const float period = dLen * 2.0f;
    const float coord = float(pix.x) + float(pix.y) + s.dashPhase;
    const float phase = coord - floor(coord / period) * period;
    if (s.antialiased != 0u && dLen >= 2.0f) {
        const float edgeIn = smoothstep(0.0f, 1.0f, phase);
        const float edgeOut = 1.0f - smoothstep(dLen - 1.0f, dLen, phase);
        return edgeIn * edgeOut;
    }
    return phase < dLen ? 1.0f : 0.0f;
}

// True when `p` sits on an interior boundary between two distinct non-zero object IDs.
static inline bool isObjectSeamFullRes(uint2 p, int2 maxM, texture2d<uint, access::read> objectIDTex) {
    const uint myID = objectIDTex.read(p).r;
    if (myID == 0u) return false;
    const int2 ip = int2(p);
    const int2 n0 = clamp(ip + int2(-1,  0), int2(0), maxM);
    const int2 n1 = clamp(ip + int2( 1,  0), int2(0), maxM);
    const int2 n2 = clamp(ip + int2( 0, -1), int2(0), maxM);
    const int2 n3 = clamp(ip + int2( 0,  1), int2(0), maxM);
    const uint id0 = objectIDTex.read(uint2(n0)).r;
    const uint id1 = objectIDTex.read(uint2(n1)).r;
    const uint id2 = objectIDTex.read(uint2(n2)).r;
    const uint id3 = objectIDTex.read(uint2(n3)).r;
    return (id0 != 0u && id0 != myID) ||
           (id1 != 0u && id1 != myID) ||
           (id2 != 0u && id2 != myID) ||
           (id3 != 0u && id3 != myID);
}

// True when the 2x2 bilinear cell around `mCoord` straddles two distinct non-zero object IDs.
static inline bool isObjectSeamHalfRes(int2 c, float2 mCoord, int2 maxM, texture2d<uint, access::read> objectIDTex) {
    const uint myID = objectIDTex.read(uint2(c)).r;
    if (myID == 0u) return false;
    const int2 f0 = int2(floor(mCoord));
    for (int oy = 0; oy <= 1; ++oy) {
        for (int ox = 0; ox <= 1; ++ox) {
            const int2 q = clamp(f0 + int2(ox, oy), int2(0), maxM);
            const uint nID = objectIDTex.read(uint2(q)).r;
            if (nID != 0u && nID != myID) return true;
        }
    }
    return false;
}

// Evaluates the overlay color (linear RGB + coverage alpha) at target pixel `pix`.
// Returns alpha == 0 when no outline or highlight affects `pix`.
template <typename MaskDepth, typename SceneDepth>
static float4 evaluateOverlay(
    uint2 pix,
    texture2d<uint, access::read> edgeTex,
    texture2d<uint, access::read> maskTex,
    texture2d<uint, access::read> objectIDTex,
    MaskDepth maskDepth,
    SceneDepth sceneDepth,
    constant SelectionStyle* styles,
    constant CompositeParams& params
) {
    const bool isFullRes = (params.maskSize.x == params.targetSize.x && params.maskSize.y == params.targetSize.y);

    if (isFullRes) {
        const uint rawFill = maskTex.read(pix).r;
        const uint fillStyle = rawFill < params.styleCount ? rawFill : 0u;
        if (fillStyle != 0u) {
            const SelectionStyle s = styles[fillStyle];
            if (params.hasObjectIDs != 0u && s.kind != 1u && s.width > 0.0f) {
                const int2 maxM = int2(params.maskSize) - 1;
                if (isObjectSeamFullRes(pix, maxM, objectIDTex)) {
                    const bool hidden = isOccluded(pix, maskTex, maskDepth, sceneDepth,
                                                   params.useSceneDepth, params.reversedZ, params.epsilon);
                    const float dash = dashFactor(pix, s, hidden);
                    const float alpha = saturate(s.color.a * dash * (hidden ? s.occludedOpacity : 1.0f));
                    if (alpha > 0.0f) {
                        return float4(s.color.rgb, alpha);
                    }
                }
            }
            if (s.kind == 1u || s.kind == 2u) {
                const bool hidden = isOccluded(pix, maskTex, maskDepth, sceneDepth,
                                               params.useSceneDepth, params.reversedZ, params.epsilon);
                const float4 fc = (s.kind == 2u) ? s.fillColor : s.color;
                const float alpha = saturate(fc.a * s.strength * (hidden ? s.occludedOpacity : 1.0f));
                return float4(fc.rgb, alpha);
            }
            return float4(0.0f);
        }

        if (params.hasEdge == 0u) return float4(0.0f);

        const uint2 edgeVal = edgeTex.read(pix).rg;
        const uint ringStyle = edgeVal.y & kEdgeStyleMask;
        if (ringStyle == 0u || ringStyle >= params.styleCount) return float4(0.0f);

        const SelectionStyle s = styles[ringStyle];
        float cov = 1.0f;
        if (s.antialiased != 0u) {
            const int dx = int(edgeVal.x & 0xFFu) - 128;
            const int dy = int((edgeVal.x >> 8) & 0xFFu) - 128;
            const float dist = sqrt(float(dx * dx + dy * dy));
            cov = saturate(s.width + 0.5f - dist);
        }
        const bool hidden = (edgeVal.y & kEdgeOccludedBit) != 0u;
        const float dash = dashFactor(pix, s, hidden);
        const float alpha = saturate(s.color.a * cov * dash * (hidden ? s.occludedOpacity : 1.0f));
        return float4(s.color.rgb, alpha);
    }

    // Mismatched / half-res mask: map pixel center into continuous mask coordinates.
    const float2 scale = float2(params.targetSize) / float2(params.maskSize);
    const float2 mCoord = ((float2(pix) + 0.5f) / float2(params.targetSize)) * float2(params.maskSize) - 0.5f;
    const int2 maxM = int2(params.maskSize) - 1;
    const int2 c = clamp(int2(round(mCoord)), int2(0), maxM);

    const uint rawFill = maskTex.read(uint2(c)).r;
    const uint fillStyle = rawFill < params.styleCount ? rawFill : 0u;
    if (fillStyle != 0u) {
        const SelectionStyle s = styles[fillStyle];
        if (params.hasObjectIDs != 0u && s.kind != 1u && s.width > 0.0f) {
            if (isObjectSeamHalfRes(c, mCoord, maxM, objectIDTex)) {
                const bool hidden = isOccluded(uint2(c), maskTex, maskDepth, sceneDepth,
                                               params.useSceneDepth, params.reversedZ, params.epsilon);
                const float dash = dashFactor(pix, s, hidden);
                const float alpha = saturate(s.color.a * dash * (hidden ? s.occludedOpacity : 1.0f));
                if (alpha > 0.0f) {
                    return float4(s.color.rgb, alpha);
                }
            }
        }
        if (s.kind == 1u || s.kind == 2u) {
            const bool hidden = isOccluded(uint2(c), maskTex, maskDepth, sceneDepth,
                                           params.useSceneDepth, params.reversedZ, params.epsilon);
            const float4 fc = (s.kind == 2u) ? s.fillColor : s.color;
            const float alpha = saturate(fc.a * s.strength * (hidden ? s.occludedOpacity : 1.0f));
            return float4(fc.rgb, alpha);
        }
        return float4(0.0f);
    }

    if (params.hasEdge == 0u) return float4(0.0f);

    // Quick reject: Dilate stores any seed within `limit + 0.75 * maxScale` of `c`.
    // If `c` has no edge candidate, no point in this sub-pixel cell can be within `limit`.
    const uint2 centerEdge = edgeTex.read(uint2(c)).rg;
    if ((centerEdge.y & kEdgeStyleMask) == 0u) return float4(0.0f);

    // Evaluate the 2x2 bilinear mask corners around mCoord for exact sub-pixel rounding.
    const int2 f0 = int2(floor(mCoord));
    uint bestStyle = 0u;
    float bestDist = FLT_MAX;
    bool bestHidden = false;
    bool bestNeedsDepthCheck = false;
    uint2 bestSeedPixel = uint2(0);

    for (int oy = 0; oy <= 1; ++oy) {
        for (int ox = 0; ox <= 1; ++ox) {
            const int2 q = clamp(f0 + int2(ox, oy), int2(0), maxM);
            const uint ms = maskTex.read(uint2(q)).r;
            float2 seedPos;
            uint candStyle = 0u;
            bool candHidden = false;
            bool fromMask = false;

            if (ms != 0u && ms < params.styleCount && styles[ms].kind != 1u && styles[ms].width > 0.0f) {
                seedPos = float2(q);
                candStyle = ms;
                fromMask = true;
            } else {
                const uint2 ev = edgeTex.read(uint2(q)).rg;
                const uint rs = ev.y & kEdgeStyleMask;
                if (rs != 0u && rs < params.styleCount) {
                    const int dx = int(ev.x & 0xFFu) - 128;
                    const int dy = int((ev.x >> 8) & 0xFFu) - 128;
                    seedPos = float2(q + int2(dx, dy));
                    candStyle = rs;
                    candHidden = (ev.y & kEdgeOccludedBit) != 0u;
                }
            }

            if (candStyle == 0u) continue;

            const SelectionStyle st = styles[candStyle];
            const float2 boxOffset = max(abs(seedPos - mCoord) - 0.5f, float2(0.0f)) * scale;
            const float dPx = length(boxOffset) + 0.5f;
            const float limit = effectiveWidth(st);
            if (dPx <= limit && dPx < bestDist) {
                bestDist = dPx;
                bestStyle = candStyle;
                bestHidden = candHidden;
                bestNeedsDepthCheck = fromMask;
                bestSeedPixel = uint2(q);
            }
        }
    }

    if (bestStyle == 0u) return float4(0.0f);

    if (bestNeedsDepthCheck) {
        bestHidden = isOccluded(bestSeedPixel, maskTex, maskDepth, sceneDepth,
                                params.useSceneDepth, params.reversedZ, params.epsilon);
    }

    const SelectionStyle s = styles[bestStyle];
    const float cov = (s.antialiased != 0u) ? saturate(s.width + 0.5f - bestDist) : 1.0f;
    const float dash = dashFactor(pix, s, bestHidden);
    const float alpha = saturate(s.color.a * cov * dash * (bestHidden ? s.occludedOpacity : 1.0f));
    return float4(s.color.rgb, alpha);
}

#define EVALUATE_OVERLAY(pix) ( \
    kMaskDepthIsFloat \
        ? (kSceneDepthIsFloat ? evaluateOverlay(pix, edgeTex, maskTex, objectIDTex, maskDepthF, sceneDepthF, styles, params) \
                              : evaluateOverlay(pix, edgeTex, maskTex, objectIDTex, maskDepthF, sceneDepthD, styles, params)) \
        : (kSceneDepthIsFloat ? evaluateOverlay(pix, edgeTex, maskTex, objectIDTex, maskDepthD, sceneDepthF, styles, params) \
                              : evaluateOverlay(pix, edgeTex, maskTex, objectIDTex, maskDepthD, sceneDepthD, styles, params)))

static inline float4 blendCompositeColor(float4 sourceColor, float4 overlay, uint colorMode) {
    float4 color = sourceColor;
    if (colorMode == 2u) {
        color.rgb = decodeSRGB(color.rgb);
    }
    if (overlay.a > 0.0f) {
        color = mix(color, float4(overlay.rgb, 1.0f), overlay.a);
    }
    if (colorMode != 0u) {
        color.rgb = encodeSRGB(color.rgb);
    }
    return color;
}

// MARK: - Pass 3A: Compute Composite (source -> target)

kernel void outlineComposite(
    texture2d<float, access::read>  sourceColor  [[texture(0)]],
    texture2d<uint, access::read>   edgeTex      [[texture(1)]],
    texture2d<float, access::write> targetColor  [[texture(2)]],
    texture2d<uint, access::read>   maskTex      [[texture(3)]],
    depth2d<float, access::read>    maskDepthD   [[texture(4), function_constant(kMaskDepthIsDepth)]],
    depth2d<float, access::read>    sceneDepthD  [[texture(5), function_constant(kSceneDepthIsDepth)]],
    texture2d<float, access::read>  maskDepthF   [[texture(6), function_constant(kMaskDepthIsFloat)]],
    texture2d<float, access::read>  sceneDepthF  [[texture(7), function_constant(kSceneDepthIsFloat)]],
    texture2d<uint, access::read>   objectIDTex  [[texture(8)]],
    constant SelectionStyle*        styles       [[buffer(0)]],
    constant CompositeParams&       params       [[buffer(1)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    if (gid.x >= params.targetSize.x || gid.y >= params.targetSize.y) return;

    const float4 source = sourceColor.read(gid);
    const float4 overlay = EVALUATE_OVERLAY(gid);
    targetColor.write(blendCompositeColor(source, overlay, params.colorMode), gid);
}

// MARK: - Pass 3B: Zero-Copy Fragment Shaders (Render Pass / CAMetalDrawable)

struct FullscreenOut {
    float4 position [[position]];
};

vertex FullscreenOut outlineFullscreenVertex(uint vid [[vertex_id]]) {
    const float2 pos = float2((vid << 1) & 2, vid & 2);
    FullscreenOut out;
    out.position = float4(pos * 2.0f - 1.0f, 0.0f, 1.0f);
    return out;
}

// Source-to-target render-pass composite (draws directly into CAMetalDrawable
// or render attachment with loadAction = .dontCare; no .shaderWrite needed).
fragment float4 outlineCompositeFragment(
    FullscreenOut in                            [[stage_in]],
    texture2d<float, access::read>  sourceColor [[texture(0)]],
    texture2d<uint, access::read>   edgeTex     [[texture(1)]],
    texture2d<uint, access::read>   maskTex     [[texture(3)]],
    depth2d<float, access::read>    maskDepthD  [[texture(4), function_constant(kMaskDepthIsDepth)]],
    depth2d<float, access::read>    sceneDepthD [[texture(5), function_constant(kSceneDepthIsDepth)]],
    texture2d<float, access::read>  maskDepthF  [[texture(6), function_constant(kMaskDepthIsFloat)]],
    texture2d<float, access::read>  sceneDepthF [[texture(7), function_constant(kSceneDepthIsFloat)]],
    texture2d<uint, access::read>   objectIDTex [[texture(8)]],
    constant SelectionStyle*        styles      [[buffer(0)]],
    constant CompositeParams&       params      [[buffer(1)]]
) {
    const uint2 maxPix = max(uint2(1u), params.targetSize) - 1u;
    const uint2 pix = min(uint2(in.position.xy), maxPix);
    const float4 source = sourceColor.read(pix);
    const float4 overlay = EVALUATE_OVERLAY(pix);
    return blendCompositeColor(source, overlay, params.colorMode);
}

// In-pass alpha-blended overlay using pre-computed edgeTex (no source texture read).
// Discards non-effect pixels immediately so empty tiles touch zero color bandwidth.
fragment float4 outlineOverlayFragment(
    FullscreenOut in                            [[stage_in]],
    texture2d<uint, access::read>   edgeTex     [[texture(1)]],
    texture2d<uint, access::read>   maskTex     [[texture(3)]],
    depth2d<float, access::read>    maskDepthD  [[texture(4), function_constant(kMaskDepthIsDepth)]],
    depth2d<float, access::read>    sceneDepthD [[texture(5), function_constant(kSceneDepthIsDepth)]],
    texture2d<float, access::read>  maskDepthF  [[texture(6), function_constant(kMaskDepthIsFloat)]],
    texture2d<float, access::read>  sceneDepthF [[texture(7), function_constant(kSceneDepthIsFloat)]],
    texture2d<uint, access::read>   objectIDTex [[texture(8)]],
    constant SelectionStyle*        styles      [[buffer(0)]],
    constant CompositeParams&       params      [[buffer(1)]]
) {
    const uint2 maxPix = max(uint2(1u), params.targetSize) - 1u;
    const uint2 pix = min(uint2(in.position.xy), maxPix);
    float4 overlay = EVALUATE_OVERLAY(pix);
    if (overlay.a <= 0.0f) {
        discard_fragment();
    }
    if (params.colorMode != 0u) {
        overlay.rgb = encodeSRGB(overlay.rgb);
    }
    return overlay;
}

// Single-pass direct overlay directly from `maskTex` (no compute pre-pass).
// Intended for thin half-res masks inside an already-open render pass.
template <typename MaskDepth, typename SceneDepth>
static float4 evaluateDirectOverlay(
    uint2 pix,
    texture2d<uint, access::read> maskTex,
    texture2d<uint, access::read> objectIDTex,
    MaskDepth maskDepth,
    SceneDepth sceneDepth,
    constant SelectionStyle* styles,
    constant CompositeParams& params
) {
    const bool isFullRes = (params.maskSize.x == params.targetSize.x && params.maskSize.y == params.targetSize.y);
    const float2 scale = isFullRes ? float2(1.0f) : float2(params.targetSize) / float2(params.maskSize);
    const float2 mCoord = isFullRes
        ? float2(pix)
        : ((float2(pix) + 0.5f) / float2(params.targetSize)) * float2(params.maskSize) - 0.5f;
    const int2 maxM = int2(params.maskSize) - 1;
    const int2 c = clamp(int2(round(mCoord)), int2(0), maxM);

    const uint rawFill = maskTex.read(uint2(c)).r;
    const uint fillStyle = rawFill < params.styleCount ? rawFill : 0u;
    if (fillStyle != 0u) {
        const SelectionStyle s = styles[fillStyle];
        if (params.hasObjectIDs != 0u && s.kind != 1u && s.width > 0.0f) {
            const bool isSeam = isFullRes
                ? isObjectSeamFullRes(pix, maxM, objectIDTex)
                : isObjectSeamHalfRes(c, mCoord, maxM, objectIDTex);
            if (isSeam) {
                const bool hidden = isOccluded(uint2(c), maskTex, maskDepth, sceneDepth,
                                               params.useSceneDepth, params.reversedZ, params.epsilon);
                const float dash = dashFactor(pix, s, hidden);
                const float alpha = saturate(s.color.a * dash * (hidden ? s.occludedOpacity : 1.0f));
                if (alpha > 0.0f) {
                    return float4(s.color.rgb, alpha);
                }
            }
        }
        if (s.kind == 1u || s.kind == 2u) {
            const bool hidden = isOccluded(uint2(c), maskTex, maskDepth, sceneDepth,
                                           params.useSceneDepth, params.reversedZ, params.epsilon);
            const float4 fc = (s.kind == 2u) ? s.fillColor : s.color;
            const float alpha = saturate(fc.a * s.strength * (hidden ? s.occludedOpacity : 1.0f));
            return float4(fc.rgb, alpha);
        }
        return float4(0.0f);
    }

    if (params.directRadiusX <= 0 && params.directRadiusY <= 0) return float4(0.0f);

    uint bestStyle = 0u;
    int2 bestSeed = c;
    float bestDist = FLT_MAX;

    for (int dy = -params.directRadiusY; dy <= params.directRadiusY; ++dy) {
        const int ny = c.y + dy;
        if (ny < 0 || ny > maxM.y) continue;
        for (int dx = -params.directRadiusX; dx <= params.directRadiusX; ++dx) {
            const int nx = c.x + dx;
            if (nx < 0 || nx > maxM.x) continue;
            const uint s = maskTex.read(uint2(nx, ny)).r;
            if (s == 0u || s >= params.styleCount) continue;
            const SelectionStyle st = styles[s];
            if (st.kind == 1u || st.width <= 0.0f) continue;

            float dPx;
            if (isFullRes) {
                dPx = sqrt(float(dx * dx + dy * dy));
            } else {
                const float2 boxOffset = max(abs(float2(nx, ny) - mCoord) - 0.5f, float2(0.0f)) * scale;
                dPx = length(boxOffset) + 0.5f;
            }
            const float limit = effectiveWidth(st);
            if (dPx <= limit && dPx < bestDist) {
                bestDist = dPx;
                bestStyle = s;
                bestSeed = int2(nx, ny);
            }
        }
    }

    if (bestStyle == 0u) return float4(0.0f);

    const SelectionStyle s = styles[bestStyle];
    const float cov = (s.antialiased != 0u) ? saturate(s.width + 0.5f - bestDist) : 1.0f;
    const bool hidden = isOccluded(uint2(bestSeed), maskTex, maskDepth, sceneDepth,
                                   params.useSceneDepth, params.reversedZ, params.epsilon);
    const float dash = dashFactor(pix, s, hidden);
    const float alpha = saturate(s.color.a * cov * dash * (hidden ? s.occludedOpacity : 1.0f));
    return float4(s.color.rgb, alpha);
}

fragment float4 outlineDirectOverlayFragment(
    FullscreenOut in                            [[stage_in]],
    texture2d<uint, access::read>   maskTex     [[texture(3)]],
    depth2d<float, access::read>    maskDepthD  [[texture(4), function_constant(kMaskDepthIsDepth)]],
    depth2d<float, access::read>    sceneDepthD [[texture(5), function_constant(kSceneDepthIsDepth)]],
    texture2d<float, access::read>  maskDepthF  [[texture(6), function_constant(kMaskDepthIsFloat)]],
    texture2d<float, access::read>  sceneDepthF [[texture(7), function_constant(kSceneDepthIsFloat)]],
    texture2d<uint, access::read>   objectIDTex [[texture(8)]],
    constant SelectionStyle*        styles      [[buffer(0)]],
    constant CompositeParams&       params      [[buffer(1)]]
) {
    const uint2 maxPix = max(uint2(1u), params.targetSize) - 1u;
    const uint2 pix = min(uint2(in.position.xy), maxPix);
    float4 overlay = kMaskDepthIsFloat
        ? (kSceneDepthIsFloat ? evaluateDirectOverlay(pix, maskTex, objectIDTex, maskDepthF, sceneDepthF, styles, params)
                              : evaluateDirectOverlay(pix, maskTex, objectIDTex, maskDepthF, sceneDepthD, styles, params))
        : (kSceneDepthIsFloat ? evaluateDirectOverlay(pix, maskTex, objectIDTex, maskDepthD, sceneDepthF, styles, params)
                              : evaluateDirectOverlay(pix, maskTex, objectIDTex, maskDepthD, sceneDepthD, styles, params));
    if (overlay.a <= 0.0f) {
        discard_fragment();
    }
    if (params.colorMode != 0u) {
        overlay.rgb = encodeSRGB(overlay.rgb);
    }
    return overlay;
}
