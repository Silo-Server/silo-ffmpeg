/*
 * Silo CUDA GPU subtitle burn-in kernels (event-driven active-tile compositing).
 *
 * Each thread block covers one active 32x32 pixel tile (16x16 threads, each
 * processing a 2x2 luma quad + 1 chroma sample) that intersects at least one
 * visible libass ASS_Image rectangle. Pixels with zero alpha across all rects
 * skip video VRAM access entirely. Multiple overlapping rects (shadow, outline,
 * fill, multi-layer animated ASS) composite in exact back-to-front order in a
 * single pass.
 *
 * Supports CUDA NV12 (8-bit), P010 (10-bit), and YUV420P (8-bit planar).
 *
 * Copyright (c) 2026 Silo Contributors
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

typedef struct SiloSubRect {
    int dst_x;
    int dst_y;
    int w;
    int h;
    unsigned int atlas_offset;
    float y_col;
    float cb_col;
    float cr_col;
    float alpha_scale; /* (255 - transparency) / (255.0f * 255.0f) */
} SiloSubRect;

typedef struct SiloSubTile {
    unsigned short tx;
    unsigned short ty;
    unsigned int start;
    unsigned int count;
    unsigned int pad;
} SiloSubTile;

static __inline__ __device__ unsigned char clamp_u8(float v)
{
    int i = (int)(v + 0.5f);
    return (unsigned char)(i < 0 ? 0 : (i > 255 ? 255 : i));
}

static __inline__ __device__ unsigned short clamp_p010(float v)
{
    int i = (int)(v + 0.5f);
    i = (i < 0 ? 0 : (i > 1023 ? 1023 : i));
    return (unsigned short)(i << 6);
}

extern "C" {

__global__ void silo_sub_blend_nv12(
    unsigned char *dst_y, int y_linesize,
    unsigned char *dst_uv, int uv_linesize,
    int frame_w, int frame_h,
    const SiloSubRect *rects,
    const SiloSubTile *tiles,
    const unsigned int *tile_rect_ids,
    const unsigned char *atlas)
{
    SiloSubTile tile = tiles[blockIdx.x];
    int x0 = ((int)tile.tx << 5) + ((int)threadIdx.x << 1);
    int y0 = ((int)tile.ty << 5) + ((int)threadIdx.y << 1);
    if (x0 >= frame_w || y0 >= frame_h)
        return;

    int has_x1 = (x0 + 1 < frame_w);
    int has_y1 = (y0 + 1 < frame_h);

    int loaded = 0;
    float py00 = 0.0f, py10 = 0.0f, py01 = 0.0f, py11 = 0.0f;
    float pcb = 0.0f, pcr = 0.0f;

    unsigned char *y_row0 = dst_y + (long long)y0 * y_linesize + x0;
    unsigned char *y_row1 = has_y1 ? (y_row0 + y_linesize) : y_row0;
    uchar2 *uv_ptr = (uchar2 *)(dst_uv + (long long)(y0 >> 1) * uv_linesize) + (x0 >> 1);

    unsigned int end = tile.start + tile.count;
    for (unsigned int i = tile.start; i < end; i++) {
        SiloSubRect r = rects[tile_rect_ids[i]];
        int rx0 = x0 - r.dst_x;
        int ry0 = y0 - r.dst_y;

        if (rx0 + 1 < 0 || rx0 >= r.w || ry0 + 1 < 0 || ry0 >= r.h)
            continue;

        const unsigned char *bm = atlas + r.atlas_offset;
        unsigned char m00 = 0, m10 = 0, m01 = 0, m11 = 0;
        int in_x0 = (rx0 >= 0 && rx0 < r.w);
        int in_x1 = (has_x1 && rx0 + 1 >= 0 && rx0 + 1 < r.w);

        if (ry0 >= 0 && ry0 < r.h) {
            int row = ry0 * r.w;
            if (in_x0) m00 = bm[row + rx0];
            if (in_x1) m10 = bm[row + rx0 + 1];
        }
        if (has_y1 && ry0 + 1 >= 0 && ry0 + 1 < r.h) {
            int row = (ry0 + 1) * r.w;
            if (in_x0) m01 = bm[row + rx0];
            if (in_x1) m11 = bm[row + rx0 + 1];
        }

        if ((m00 | m10 | m01 | m11) == 0)
            continue;

        if (!loaded) {
            py00 = (float)y_row0[0];
            py10 = has_x1 ? (float)y_row0[1] : py00;
            py01 = has_y1 ? (float)y_row1[0] : py00;
            py11 = (has_x1 && has_y1) ? (float)y_row1[1] : py01;
            uchar2 uv = *uv_ptr;
            pcb = (float)uv.x;
            pcr = (float)uv.y;
            loaded = 1;
        }

        float sc = r.alpha_scale;
        float a00 = (float)m00 * sc;
        float a10 = (float)m10 * sc;
        float a01 = (float)m01 * sc;
        float a11 = (float)m11 * sc;

        py00 += a00 * (r.y_col - py00);
        py10 += a10 * (r.y_col - py10);
        py01 += a01 * (r.y_col - py01);
        py11 += a11 * (r.y_col - py11);

        float a_uv = 0.25f * (a00 + a10 + a01 + a11);
        pcb += a_uv * (r.cb_col - pcb);
        pcr += a_uv * (r.cr_col - pcr);
    }

    if (!loaded)
        return;

    if (has_x1) {
        *(uchar2 *)y_row0 = make_uchar2(clamp_u8(py00), clamp_u8(py10));
        if (has_y1)
            *(uchar2 *)y_row1 = make_uchar2(clamp_u8(py01), clamp_u8(py11));
    } else {
        y_row0[0] = clamp_u8(py00);
        if (has_y1)
            y_row1[0] = clamp_u8(py01);
    }
    *uv_ptr = make_uchar2(clamp_u8(pcb), clamp_u8(pcr));
}

__global__ void silo_sub_blend_p010(
    unsigned char *dst_y, int y_linesize,
    unsigned char *dst_uv, int uv_linesize,
    int frame_w, int frame_h,
    const SiloSubRect *rects,
    const SiloSubTile *tiles,
    const unsigned int *tile_rect_ids,
    const unsigned char *atlas)
{
    SiloSubTile tile = tiles[blockIdx.x];
    int x0 = ((int)tile.tx << 5) + ((int)threadIdx.x << 1);
    int y0 = ((int)tile.ty << 5) + ((int)threadIdx.y << 1);
    if (x0 >= frame_w || y0 >= frame_h)
        return;

    int has_x1 = (x0 + 1 < frame_w);
    int has_y1 = (y0 + 1 < frame_h);

    int loaded = 0;
    float py00 = 0.0f, py10 = 0.0f, py01 = 0.0f, py11 = 0.0f;
    float pcb = 0.0f, pcr = 0.0f;

    unsigned short *y_row0 = (unsigned short *)(dst_y + (long long)y0 * y_linesize) + x0;
    unsigned short *y_row1 = has_y1 ? (unsigned short *)(dst_y + (long long)(y0 + 1) * y_linesize) + x0 : y_row0;
    ushort2 *uv_ptr = (ushort2 *)(dst_uv + (long long)(y0 >> 1) * uv_linesize) + (x0 >> 1);

    unsigned int end = tile.start + tile.count;
    for (unsigned int i = tile.start; i < end; i++) {
        SiloSubRect r = rects[tile_rect_ids[i]];
        int rx0 = x0 - r.dst_x;
        int ry0 = y0 - r.dst_y;

        if (rx0 + 1 < 0 || rx0 >= r.w || ry0 + 1 < 0 || ry0 >= r.h)
            continue;

        const unsigned char *bm = atlas + r.atlas_offset;
        unsigned char m00 = 0, m10 = 0, m01 = 0, m11 = 0;
        int in_x0 = (rx0 >= 0 && rx0 < r.w);
        int in_x1 = (has_x1 && rx0 + 1 >= 0 && rx0 + 1 < r.w);

        if (ry0 >= 0 && ry0 < r.h) {
            int row = ry0 * r.w;
            if (in_x0) m00 = bm[row + rx0];
            if (in_x1) m10 = bm[row + rx0 + 1];
        }
        if (has_y1 && ry0 + 1 >= 0 && ry0 + 1 < r.h) {
            int row = (ry0 + 1) * r.w;
            if (in_x0) m01 = bm[row + rx0];
            if (in_x1) m11 = bm[row + rx0 + 1];
        }

        if ((m00 | m10 | m01 | m11) == 0)
            continue;

        if (!loaded) {
            py00 = (float)(y_row0[0] >> 6);
            py10 = has_x1 ? (float)(y_row0[1] >> 6) : py00;
            py01 = has_y1 ? (float)(y_row1[0] >> 6) : py00;
            py11 = (has_x1 && has_y1) ? (float)(y_row1[1] >> 6) : py01;
            ushort2 uv = *uv_ptr;
            pcb = (float)(uv.x >> 6);
            pcr = (float)(uv.y >> 6);
            loaded = 1;
        }

        float sc = r.alpha_scale;
        float a00 = (float)m00 * sc;
        float a10 = (float)m10 * sc;
        float a01 = (float)m01 * sc;
        float a11 = (float)m11 * sc;

        py00 += a00 * (r.y_col - py00);
        py10 += a10 * (r.y_col - py10);
        py01 += a01 * (r.y_col - py01);
        py11 += a11 * (r.y_col - py11);

        float a_uv = 0.25f * (a00 + a10 + a01 + a11);
        pcb += a_uv * (r.cb_col - pcb);
        pcr += a_uv * (r.cr_col - pcr);
    }

    if (!loaded)
        return;

    if (has_x1) {
        *(ushort2 *)y_row0 = make_ushort2(clamp_p010(py00), clamp_p010(py10));
        if (has_y1)
            *(ushort2 *)y_row1 = make_ushort2(clamp_p010(py01), clamp_p010(py11));
    } else {
        y_row0[0] = clamp_p010(py00);
        if (has_y1)
            y_row1[0] = clamp_p010(py01);
    }
    *uv_ptr = make_ushort2(clamp_p010(pcb), clamp_p010(pcr));
}

__global__ void silo_sub_blend_yuv420p(
    unsigned char *dst_y, int y_linesize,
    unsigned char *dst_u, int u_linesize,
    unsigned char *dst_v, int v_linesize,
    int frame_w, int frame_h,
    const SiloSubRect *rects,
    const SiloSubTile *tiles,
    const unsigned int *tile_rect_ids,
    const unsigned char *atlas)
{
    SiloSubTile tile = tiles[blockIdx.x];
    int x0 = ((int)tile.tx << 5) + ((int)threadIdx.x << 1);
    int y0 = ((int)tile.ty << 5) + ((int)threadIdx.y << 1);
    if (x0 >= frame_w || y0 >= frame_h)
        return;

    int has_x1 = (x0 + 1 < frame_w);
    int has_y1 = (y0 + 1 < frame_h);

    int loaded = 0;
    float py00 = 0.0f, py10 = 0.0f, py01 = 0.0f, py11 = 0.0f;
    float pcb = 0.0f, pcr = 0.0f;

    unsigned char *y_row0 = dst_y + (long long)y0 * y_linesize + x0;
    unsigned char *y_row1 = has_y1 ? (y_row0 + y_linesize) : y_row0;
    unsigned char *u_ptr = dst_u + (long long)(y0 >> 1) * u_linesize + (x0 >> 1);
    unsigned char *v_ptr = dst_v + (long long)(y0 >> 1) * v_linesize + (x0 >> 1);

    unsigned int end = tile.start + tile.count;
    for (unsigned int i = tile.start; i < end; i++) {
        SiloSubRect r = rects[tile_rect_ids[i]];
        int rx0 = x0 - r.dst_x;
        int ry0 = y0 - r.dst_y;

        if (rx0 + 1 < 0 || rx0 >= r.w || ry0 + 1 < 0 || ry0 >= r.h)
            continue;

        const unsigned char *bm = atlas + r.atlas_offset;
        unsigned char m00 = 0, m10 = 0, m01 = 0, m11 = 0;
        int in_x0 = (rx0 >= 0 && rx0 < r.w);
        int in_x1 = (has_x1 && rx0 + 1 >= 0 && rx0 + 1 < r.w);

        if (ry0 >= 0 && ry0 < r.h) {
            int row = ry0 * r.w;
            if (in_x0) m00 = bm[row + rx0];
            if (in_x1) m10 = bm[row + rx0 + 1];
        }
        if (has_y1 && ry0 + 1 >= 0 && ry0 + 1 < r.h) {
            int row = (ry0 + 1) * r.w;
            if (in_x0) m01 = bm[row + rx0];
            if (in_x1) m11 = bm[row + rx0 + 1];
        }

        if ((m00 | m10 | m01 | m11) == 0)
            continue;

        if (!loaded) {
            py00 = (float)y_row0[0];
            py10 = has_x1 ? (float)y_row0[1] : py00;
            py01 = has_y1 ? (float)y_row1[0] : py00;
            py11 = (has_x1 && has_y1) ? (float)y_row1[1] : py01;
            pcb = (float)(*u_ptr);
            pcr = (float)(*v_ptr);
            loaded = 1;
        }

        float sc = r.alpha_scale;
        float a00 = (float)m00 * sc;
        float a10 = (float)m10 * sc;
        float a01 = (float)m01 * sc;
        float a11 = (float)m11 * sc;

        py00 += a00 * (r.y_col - py00);
        py10 += a10 * (r.y_col - py10);
        py01 += a01 * (r.y_col - py01);
        py11 += a11 * (r.y_col - py11);

        float a_uv = 0.25f * (a00 + a10 + a01 + a11);
        pcb += a_uv * (r.cb_col - pcb);
        pcr += a_uv * (r.cr_col - pcr);
    }

    if (!loaded)
        return;

    if (has_x1) {
        *(uchar2 *)y_row0 = make_uchar2(clamp_u8(py00), clamp_u8(py10));
        if (has_y1)
            *(uchar2 *)y_row1 = make_uchar2(clamp_u8(py01), clamp_u8(py11));
    } else {
        y_row0[0] = clamp_u8(py00);
        if (has_y1)
            y_row1[0] = clamp_u8(py01);
    }
    *u_ptr = clamp_u8(pcb);
    *v_ptr = clamp_u8(pcr);
}

} /* extern "C" */
