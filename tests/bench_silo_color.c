/*
 * Standalone accuracy & LUT-size validation harness for silo_color.
 * Reads raw 4K yuv420p10le frame(s), applies exact eval or 3D LUT (trilinear / tetrahedral),
 * writes raw 8-bit yuv420p for exact PSNR/SSIM scoring against libplacebo.
 *
 * Copyright (c) 2026 Silo Contributors
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#define _POSIX_C_SOURCE 200809L
#include "../src/libavfilter/silo_color.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline float clamp01(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }

static inline void sample_lut3d_trilinear(const float *lut, int ny, int nc,
                                          float y, float cb, float cr,
                                          float *oy, float *ocb, float *ocr)
{
    float fy = clamp01(y) * (float)(ny - 1);
    float fcb = clamp01(cb) * (float)(nc - 1);
    float fcr = clamp01(cr) * (float)(nc - 1);

    int y0 = (int)fy, cb0 = (int)fcb, cr0 = (int)fcr;
    int y1 = y0 < ny - 1 ? y0 + 1 : y0;
    int cb1 = cb0 < nc - 1 ? cb0 + 1 : cb0;
    int cr1 = cr0 < nc - 1 ? cr0 + 1 : cr0;
    float wy = fy - (float)y0, wcb = fcb - (float)cb0, wcr = fcr - (float)cr0;

    const float *c000 = lut + ((size_t)(y0 * nc + cr0) * nc + cb0) * 4;
    const float *c001 = lut + ((size_t)(y0 * nc + cr0) * nc + cb1) * 4;
    const float *c010 = lut + ((size_t)(y0 * nc + cr1) * nc + cb0) * 4;
    const float *c011 = lut + ((size_t)(y0 * nc + cr1) * nc + cb1) * 4;
    const float *c100 = lut + ((size_t)(y1 * nc + cr0) * nc + cb0) * 4;
    const float *c101 = lut + ((size_t)(y1 * nc + cr0) * nc + cb1) * 4;
    const float *c110 = lut + ((size_t)(y1 * nc + cr1) * nc + cb0) * 4;
    const float *c111 = lut + ((size_t)(y1 * nc + cr1) * nc + cb1) * 4;

    float out[3];
    for (int k = 0; k < 3; k++) {
        float c00 = c000[k] + (c001[k] - c000[k]) * wcb;
        float c01 = c010[k] + (c011[k] - c010[k]) * wcb;
        float c10 = c100[k] + (c101[k] - c100[k]) * wcb;
        float c11 = c110[k] + (c111[k] - c110[k]) * wcb;
        float c0 = c00 + (c01 - c00) * wcr;
        float c1 = c10 + (c11 - c10) * wcr;
        out[k] = c0 + (c1 - c0) * wy;
    }
    *oy = out[0]; *ocb = out[1]; *ocr = out[2];
}

static inline void sample_lut3d_tetra(const float *lut, int ny, int nc,
                                      float y, float cb, float cr,
                                      float *oy, float *ocb, float *ocr)
{
    float fy = clamp01(y) * (float)(ny - 1);
    float fcb = clamp01(cb) * (float)(nc - 1);
    float fcr = clamp01(cr) * (float)(nc - 1);

    int y0 = (int)fy, cb0 = (int)fcb, cr0 = (int)fcr;
    int y1 = y0 < ny - 1 ? y0 + 1 : y0;
    int cb1 = cb0 < nc - 1 ? cb0 + 1 : cb0;
    int cr1 = cr0 < nc - 1 ? cr0 + 1 : cr0;
    float dy = fy - (float)y0, dcb = fcb - (float)cb0, dcr = fcr - (float)cr0;

    size_t sy = (size_t)nc * (size_t)nc * 4;
    size_t scr = (size_t)nc * 4;
    size_t scb = 4;
    const float *base = lut + (size_t)y0 * sy + (size_t)cr0 * scr + (size_t)cb0 * scb;
    size_t dy_s = (y1 > y0) ? sy : 0;
    size_t dcr_s = (cr1 > cr0) ? scr : 0;
    size_t dcb_s = (cb1 > cb0) ? scb : 0;

    const float *c000 = base;
    const float *c111 = base + dy_s + dcr_s + dcb_s;
    const float *ca, *cb_p;
    float w0, w1, w2, w3;

    if (dy >= dcb) {
        if (dcb >= dcr) {
            ca = base + dy_s; cb_p = ca + dcb_s;
            w0 = 1.0f - dy; w1 = dy - dcb; w2 = dcb - dcr; w3 = dcr;
        } else if (dy >= dcr) {
            ca = base + dy_s; cb_p = ca + dcr_s;
            w0 = 1.0f - dy; w1 = dy - dcr; w2 = dcr - dcb; w3 = dcb;
        } else {
            ca = base + dcr_s; cb_p = ca + dy_s;
            w0 = 1.0f - dcr; w1 = dcr - dy; w2 = dy - dcb; w3 = dcb;
        }
    } else {
        if (dcr >= dcb) {
            ca = base + dcr_s; cb_p = ca + dcb_s;
            w0 = 1.0f - dcr; w1 = dcr - dcb; w2 = dcb - dy; w3 = dy;
        } else if (dcr >= dy) {
            ca = base + dcb_s; cb_p = ca + dcr_s;
            w0 = 1.0f - dcb; w1 = dcb - dcr; w2 = dcr - dy; w3 = dy;
        } else {
            ca = base + dcb_s; cb_p = ca + dy_s;
            w0 = 1.0f - dcb; w1 = dcb - dy; w2 = dy - dcr; w3 = dcr;
        }
    }
    *oy  = c000[0] * w0 + ca[0] * w1 + cb_p[0] * w2 + c111[0] * w3;
    *ocb = c000[1] * w0 + ca[1] * w1 + cb_p[1] * w2 + c111[1] * w3;
    *ocr = c000[2] * w0 + ca[2] * w1 + cb_p[2] * w2 + c111[2] * w3;
}

int main(int argc, char **argv)
{
    if (argc < 8) {
        fprintf(stderr, "Usage: %s <in.yuv420p10> <out.yuv420p> <W> <H> <pq|hlg> <exact|tri|tetra> <ny> [nc] [peak_nits]\n", argv[0]);
        return 1;
    }
    const char *in_path = argv[1];
    const char *out_path = argv[2];
    int W = atoi(argv[3]), H = atoi(argv[4]);
    const char *trc_s = argv[5];
    const char *mode = argv[6];
    int ny = atoi(argv[7]);
    int nc = argc > 8 ? atoi(argv[8]) : ny;
    float peak_nits = argc > 9 ? (float)atof(argv[9]) : 0.0f;

    size_t y_cnt = (size_t)W * H;
    size_t c_cnt = (size_t)(W / 2) * (H / 2);
    uint16_t *in_y = malloc(y_cnt * 2);
    uint16_t *in_u = malloc(c_cnt * 2);
    uint16_t *in_v = malloc(c_cnt * 2);
    FILE *fi = fopen(in_path, "rb");
    if (!fi || fread(in_y, 2, y_cnt, fi) != y_cnt ||
        fread(in_u, 2, c_cnt, fi) != c_cnt ||
        fread(in_v, 2, c_cnt, fi) != c_cnt) {
        fprintf(stderr, "failed reading %s\n", in_path);
        return 1;
    }
    fclose(fi);

    SiloColorState st;
    silo_color_state_init(&st);
    SiloFrameColorDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.src_trc = strcmp(trc_s, "hlg") == 0 ? SILO_TRC_HLG : SILO_TRC_PQ;
    desc.src_prim = SILO_PRIM_BT2020;
    desc.src_matrix = SILO_MAT_BT2020NC;
    desc.src_range = SILO_RANGE_LIMITED;
    desc.src_bit_depth = 10;
    desc.dst_prim = SILO_PRIM_BT709;
    desc.dst_trc = SILO_OUT_TRC_BT1886;
    desc.dst_matrix = SILO_MAT_BT709;
    desc.dst_range = SILO_RANGE_LIMITED;
    desc.curve = SILO_TM_BT2390;
    desc.gamut_mode = SILO_GAMUT_PERCEPTUAL;
    desc.curve_param = NAN;
    desc.mdcv_max_nits = peak_nits;

    SiloColorResolved r;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    silo_color_resolve(&st, &desc, &r);
    float *lut = NULL;
    if (strcmp(mode, "exact") != 0) {
        lut = malloc((size_t)ny * nc * nc * 4 * sizeof(float));
        silo_color_build_lut3d_f32(&r, ny, nc, lut);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double lut_ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
    printf("LUT/init (%s %dx%dx%d): %.2f ms\n", mode, ny, nc, nc, lut_ms);

    uint8_t *out_y = malloc(y_cnt);
    uint8_t *out_u = malloc(c_cnt);
    uint8_t *out_v = malloc(c_cnt);

    const float inv1023 = 1.0f / 1023.0f;
    int cw = W / 2, ch = H / 2;

    for (int cy = 0; cy < ch; cy++) {
        int cym = (cy > 0) ? cy - 1 : 0;
        int cyp = (cy + 1 < ch) ? cy + 1 : cy;
        for (int cx = 0; cx < cw; cx++) {
            int cx1 = (cx + 1 < cw) ? cx + 1 : cx;
            /* Proper AVCHROMA_LOC_LEFT (MPEG-2/H.264/HEVC) bilinear 4:2:0 chroma upsampling:
             * horizontally aligned with even luma cols (0.0, 0.5), vertically centered (-0.25, +0.25). */
            float um0 = in_u[cym * cw + cx] * inv1023, um1 = in_u[cym * cw + cx1] * inv1023;
            float u00 = in_u[cy  * cw + cx] * inv1023, u10 = in_u[cy  * cw + cx1] * inv1023;
            float up0 = in_u[cyp * cw + cx] * inv1023, up1 = in_u[cyp * cw + cx1] * inv1023;

            float vm0 = in_v[cym * cw + cx] * inv1023, vm1 = in_v[cym * cw + cx1] * inv1023;
            float v00 = in_v[cy  * cw + cx] * inv1023, v10 = in_v[cy  * cw + cx1] * inv1023;
            float vp0 = in_v[cyp * cw + cx] * inv1023, vp1 = in_v[cyp * cw + cx1] * inv1023;

            float ut0 = 0.75f * u00 + 0.25f * um0, ut1 = 0.75f * u10 + 0.25f * um1;
            float ub0 = 0.75f * u00 + 0.25f * up0, ub1 = 0.75f * u10 + 0.25f * up1;
            float vt0 = 0.75f * v00 + 0.25f * vm0, vt1 = 0.75f * v10 + 0.25f * vm1;
            float vb0 = 0.75f * v00 + 0.25f * vp0, vb1 = 0.75f * v10 + 0.25f * vp1;

            float uc[4] = { ut0, 0.5f * (ut0 + ut1), ub0, 0.5f * (ub0 + ub1) };
            float vc[4] = { vt0, 0.5f * (vt0 + vt1), vb0, 0.5f * (vb0 + vb1) };

            float ocb_q[4], ocr_q[4];
            int ys[4] = {cy * 2, cy * 2, cy * 2 + 1, cy * 2 + 1};
            int xs[4] = {cx * 2, cx * 2 + 1, cx * 2, cx * 2 + 1};
            for (int q = 0; q < 4; q++) {
                float y_in = in_y[(size_t)ys[q] * W + xs[q]] * inv1023;
                float oy, ocb, ocr;
                float yt = y_in * r.lut_scale[0] + r.lut_offset[0];
                float cbt = uc[q] * r.lut_scale[1] + r.lut_offset[1];
                float crt = vc[q] * r.lut_scale[2] + r.lut_offset[2];
                if (strcmp(mode, "exact") == 0)
                    silo_color_eval_ycbcr(&r, y_in, uc[q], vc[q], &oy, &ocb, &ocr);
                else if (strcmp(mode, "tri") == 0)
                    sample_lut3d_trilinear(lut, ny, nc, yt, cbt, crt, &oy, &ocb, &ocr);
                else
                    sample_lut3d_tetra(lut, ny, nc, yt, cbt, crt, &oy, &ocb, &ocr);
                out_y[(size_t)ys[q] * W + xs[q]] = (uint8_t)(clamp01(oy) * 255.0f + 0.5f);
                ocb_q[q] = ocb;
                ocr_q[q] = ocr;
            }
            /* Left-sited chroma output: vertically averaged across (2*cy, 2*cy+1) at col 2*cx */
            out_u[cy * cw + cx] = (uint8_t)(clamp01(0.5f * (ocb_q[0] + ocb_q[2])) * 255.0f + 0.5f);
            out_v[cy * cw + cx] = (uint8_t)(clamp01(0.5f * (ocr_q[0] + ocr_q[2])) * 255.0f + 0.5f);
        }
    }

    FILE *fo = fopen(out_path, "wb");
    fwrite(out_y, 1, y_cnt, fo);
    fwrite(out_u, 1, c_cnt, fo);
    fwrite(out_v, 1, c_cnt, fo);
    fclose(fo);
    free(lut); free(in_y); free(in_u); free(in_v); free(out_y); free(out_u); free(out_v);
    return 0;
}
