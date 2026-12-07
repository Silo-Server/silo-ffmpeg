/*
 * Silo event-driven libass dirty-rect GPU subtitle burn-in Metal shaders for
 * VideoToolbox NV12 / P010 IOSurface frames.
 *
 * Uses 16x16 tile-binned dirty-rect compositing:
 *   - 1 threadgroup (8x8 threads) per active 16x16 luma tile (each thread handles
 *     a 2x2 luma quad + 1 UV chroma sample).
 *   - Exact Porter-Duff paint-order blending across arbitrary overlapping libass
 *     shadow/outline/fill layers in ONE single Metal compute dispatch.
 *   - Zero memory traffic on untouched screen regions.
 *
 * Copyright (c) 2026 Silo Contributors
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include <metal_stdlib>
#include <metal_texture>

using namespace metal;

struct SiloSubRect {
    uint  dst_x;
    uint  dst_y;
    uint  w;
    uint  h;
    uint  alpha_offset;
    float y;
    float cb;
    float cr;
    float a_scale;
    uint  _pad;
};

struct SiloSubTile {
    ushort tx;
    ushort ty;
    uint   list_offset;
    uint   list_count;
};

struct SiloSubParams {
    uint frame_w;
    uint frame_h;
    uint num_tiles;
    uint _pad;
};

static inline float sample_rect_alpha(device const uchar *alpha_buf,
                                      SiloSubRect r,
                                      uint px, uint py)
{
    if (px < r.dst_x || py < r.dst_y)
        return 0.0f;
    uint lx = px - r.dst_x;
    uint ly = py - r.dst_y;
    if (lx >= r.w || ly >= r.h)
        return 0.0f;
    return float(alpha_buf[r.alpha_offset + ly * r.w + lx]) * r.a_scale;
}

/*
 * Fast Apple Silicon in-place read-write dirty-rect tile compositor.
 * Requires MTLReadWriteTextureTier2 (supported on all Apple Silicon GPUs).
 * Grid: threadgroups = (num_tiles, 1, 1), threadsPerThreadgroup = (8, 8, 1).
 */
kernel void silo_sub_blend_tiles_rw(texture2d<half, access::read_write> tex_y  [[texture(0)]],
                                    texture2d<half, access::read_write> tex_uv [[texture(1)]],
                                    device const SiloSubRect *rects            [[buffer(0)]],
                                    device const uchar *alpha_buf              [[buffer(1)]],
                                    device const SiloSubTile *tiles            [[buffer(2)]],
                                    device const uint *tile_indices            [[buffer(3)]],
                                    constant SiloSubParams &p                  [[buffer(4)]],
                                    uint2 tg_id [[threadgroup_position_in_grid]],
                                    uint2 lid   [[thread_position_in_threadgroup]])
{
    if (tg_id.x >= p.num_tiles)
        return;

    SiloSubTile tile = tiles[tg_id.x];
    uint x0 = uint(tile.tx) * 16u + (lid.x << 1);
    uint y0 = uint(tile.ty) * 16u + (lid.y << 1);
    if (x0 >= p.frame_w || y0 >= p.frame_h)
        return;

    uint x1 = min(x0 + 1u, p.frame_w - 1u);
    uint y1 = min(y0 + 1u, p.frame_h - 1u);
    uint2 uv_pos = uint2(x0 >> 1, y0 >> 1);

    float y00 = float(tex_y.read(uint2(x0, y0)).x);
    float y10 = float(tex_y.read(uint2(x1, y0)).x);
    float y01 = float(tex_y.read(uint2(x0, y1)).x);
    float y11 = float(tex_y.read(uint2(x1, y1)).x);
    float2 uv = float2(tex_uv.read(uv_pos).xy);

    bool touched = false;

    for (uint k = 0; k < tile.list_count; k++) {
        SiloSubRect r = rects[tile_indices[tile.list_offset + k]];
        if (x0 + 1u < r.dst_x || x0 >= r.dst_x + r.w ||
            y0 + 1u < r.dst_y || y0 >= r.dst_y + r.h)
            continue;

        float a00 = sample_rect_alpha(alpha_buf, r, x0,      y0     );
        float a10 = sample_rect_alpha(alpha_buf, r, x0 + 1u, y0     );
        float a01 = sample_rect_alpha(alpha_buf, r, x0,      y0 + 1u);
        float a11 = sample_rect_alpha(alpha_buf, r, x0 + 1u, y0 + 1u);

        float a_sum = a00 + a10 + a01 + a11;
        if (a_sum <= 0.0f)
            continue;

        touched = true;
        if (a00 > 0.0f) y00 = mix(y00, r.y, a00);
        if (a10 > 0.0f) y10 = mix(y10, r.y, a10);
        if (a01 > 0.0f) y01 = mix(y01, r.y, a01);
        if (a11 > 0.0f) y11 = mix(y11, r.y, a11);

        float a_uv = 0.25f * a_sum;
        uv = mix(uv, float2(r.cb, r.cr), a_uv);
    }

    if (touched) {
        tex_y.write(half4(half(y00), 0.0h, 0.0h, 1.0h), uint2(x0, y0));
        if (x0 + 1u < p.frame_w)
            tex_y.write(half4(half(y10), 0.0h, 0.0h, 1.0h), uint2(x1, y0));
        if (y0 + 1u < p.frame_h) {
            tex_y.write(half4(half(y01), 0.0h, 0.0h, 1.0h), uint2(x0, y1));
            if (x0 + 1u < p.frame_w)
                tex_y.write(half4(half(y11), 0.0h, 0.0h, 1.0h), uint2(x1, y1));
        }
        tex_uv.write(half4(half(uv.x), half(uv.y), 0.0h, 1.0h), uv_pos);
    }
}

/*
 * Portable fallback for GPUs without MTLReadWriteTextureTier2:
 * reads background from src_y/src_uv and writes blended tiles into pre-blitted dst_y/dst_uv.
 */
kernel void silo_sub_blend_tiles_ro(texture2d<half, access::read>  src_y  [[texture(0)]],
                                    texture2d<half, access::read>  src_uv [[texture(1)]],
                                    texture2d<half, access::write> dst_y  [[texture(2)]],
                                    texture2d<half, access::write> dst_uv [[texture(3)]],
                                    device const SiloSubRect *rects       [[buffer(0)]],
                                    device const uchar *alpha_buf         [[buffer(1)]],
                                    device const SiloSubTile *tiles       [[buffer(2)]],
                                    device const uint *tile_indices       [[buffer(3)]],
                                    constant SiloSubParams &p             [[buffer(4)]],
                                    uint2 tg_id [[threadgroup_position_in_grid]],
                                    uint2 lid   [[thread_position_in_threadgroup]])
{
    if (tg_id.x >= p.num_tiles)
        return;

    SiloSubTile tile = tiles[tg_id.x];
    uint x0 = uint(tile.tx) * 16u + (lid.x << 1);
    uint y0 = uint(tile.ty) * 16u + (lid.y << 1);
    if (x0 >= p.frame_w || y0 >= p.frame_h)
        return;

    uint x1 = min(x0 + 1u, p.frame_w - 1u);
    uint y1 = min(y0 + 1u, p.frame_h - 1u);
    uint2 uv_pos = uint2(x0 >> 1, y0 >> 1);

    float y00 = float(src_y.read(uint2(x0, y0)).x);
    float y10 = float(src_y.read(uint2(x1, y0)).x);
    float y01 = float(src_y.read(uint2(x0, y1)).x);
    float y11 = float(src_y.read(uint2(x1, y1)).x);
    float2 uv = float2(src_uv.read(uv_pos).xy);

    bool touched = false;

    for (uint k = 0; k < tile.list_count; k++) {
        SiloSubRect r = rects[tile_indices[tile.list_offset + k]];
        if (x0 + 1u < r.dst_x || x0 >= r.dst_x + r.w ||
            y0 + 1u < r.dst_y || y0 >= r.dst_y + r.h)
            continue;

        float a00 = sample_rect_alpha(alpha_buf, r, x0,      y0     );
        float a10 = sample_rect_alpha(alpha_buf, r, x0 + 1u, y0     );
        float a01 = sample_rect_alpha(alpha_buf, r, x0,      y0 + 1u);
        float a11 = sample_rect_alpha(alpha_buf, r, x0 + 1u, y0 + 1u);

        float a_sum = a00 + a10 + a01 + a11;
        if (a_sum <= 0.0f)
            continue;

        touched = true;
        if (a00 > 0.0f) y00 = mix(y00, r.y, a00);
        if (a10 > 0.0f) y10 = mix(y10, r.y, a10);
        if (a01 > 0.0f) y01 = mix(y01, r.y, a01);
        if (a11 > 0.0f) y11 = mix(y11, r.y, a11);

        float a_uv = 0.25f * a_sum;
        uv = mix(uv, float2(r.cb, r.cr), a_uv);
    }

    if (touched) {
        dst_y.write(half4(half(y00), 0.0h, 0.0h, 1.0h), uint2(x0, y0));
        if (x0 + 1u < p.frame_w)
            dst_y.write(half4(half(y10), 0.0h, 0.0h, 1.0h), uint2(x1, y0));
        if (y0 + 1u < p.frame_h) {
            dst_y.write(half4(half(y01), 0.0h, 0.0h, 1.0h), uint2(x0, y1));
            if (x0 + 1u < p.frame_w)
                dst_y.write(half4(half(y11), 0.0h, 0.0h, 1.0h), uint2(x1, y1));
        }
        dst_uv.write(half4(half(uv.x), half(uv.y), 0.0h, 1.0h), uv_pos);
    }
}
