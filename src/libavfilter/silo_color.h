/*
 * Silo unified HDR-to-SDR color science core.
 *
 * Implements ITU-R BT.2408 (203-nit SDR reference white), ITU-R BT.2100
 * PQ/HLG OOTF, Dolby Vision Profile 5/8 RPU reshaping (polynomial + MMR),
 * SMPTE ST 2094-40 (HDR10+) dynamic Bezier tone mapping, perceptual IPT
 * tone mapping and gamut mapping, and 12 selectable tone-mapping curves.
 *
 * Shared single source of truth across CPU (AVX-512/AVX2/NEON), CUDA,
 * OpenCL, and Apple Metal filters.
 *
 * Copyright (c) 2026 Silo Contributors
 *
 * Portions adapted from libplacebo v7.351 (src/tone_mapping.c,
 * src/gamut_mapping.c, src/colorspace.c),
 * https://code.videolan.org/videolan/libplacebo, which carries this notice:
 *
 *   This file is part of libplacebo.
 *
 *   libplacebo is free software; you can redistribute it and/or
 *   modify it under the terms of the GNU Lesser General Public
 *   License as published by the Free Software Foundation; either
 *   version 2.1 of the License, or (at your option) any later version.
 *
 * Modified for silo-ffmpeg in 2026.
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#ifndef AVFILTER_SILO_COLOR_H
#define AVFILTER_SILO_COLOR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SILO_SDR_WHITE_NITS    203.0f
#define SILO_SDR_CONTRAST      1000.0f
#define SILO_HDR_BLACK_NITS    1e-6f
#define SILO_HLG_PEAK_NITS     1000.0f

#define SILO_EETF_LUT_SIZE     256
#define SILO_HUE_LUT_SIZE      256
#define SILO_DOVI_MAX_PIVOTS   9
#define SILO_DOVI_MAX_SEGMENTS 8

typedef enum SiloTonemapCurve {
    SILO_TM_NONE = 0,
    SILO_TM_LINEAR,
    SILO_TM_GAMMA,
    SILO_TM_CLIP,
    SILO_TM_REINHARD,
    SILO_TM_HABLE,
    SILO_TM_MOBIUS,
    SILO_TM_BT2390,
    SILO_TM_ST2094_40,
    SILO_TM_ST2094_10,
    SILO_TM_BT2446A,
    SILO_TM_SPLINE,
    SILO_TM_COUNT
} SiloTonemapCurve;

typedef enum SiloGamutMode {
    SILO_GAMUT_PERCEPTUAL = 0,
    SILO_GAMUT_SOFTCLIP,
    SILO_GAMUT_DESATURATE,
    SILO_GAMUT_CLIP
} SiloGamutMode;

typedef enum SiloInputTransfer {
    SILO_TRC_PQ = 0,
    SILO_TRC_HLG,
    SILO_TRC_DOVI_IPT,
    SILO_TRC_BT709
} SiloInputTransfer;

typedef enum SiloPrimaries {
    SILO_PRIM_BT709 = 0,
    SILO_PRIM_BT2020,
    SILO_PRIM_P3D65
} SiloPrimaries;

typedef enum SiloMatrix {
    SILO_MAT_BT709 = 0,
    SILO_MAT_BT2020NC,
    SILO_MAT_DOVI_IPT
} SiloMatrix;

typedef enum SiloRange {
    SILO_RANGE_LIMITED = 0,
    SILO_RANGE_FULL
} SiloRange;

typedef enum SiloOutputTransfer {
    SILO_OUT_TRC_BT1886 = 0, /* Matches libplacebo AVCOL_TRC_BT709 */
    SILO_OUT_TRC_BT709,
    SILO_OUT_TRC_SRGB,
    SILO_OUT_TRC_GAMMA22
} SiloOutputTransfer;

typedef struct SiloPrimariesXY {
    float rx, ry;
    float gx, gy;
    float bx, by;
    float wx, wy;
} SiloPrimariesXY;

typedef struct SiloDoviComp {
    int num_pivots;
    float pivots[SILO_DOVI_MAX_PIVOTS];
    uint8_t method[SILO_DOVI_MAX_SEGMENTS];      /* 0 = poly, 1 = mmr */
    uint8_t mmr_order[SILO_DOVI_MAX_SEGMENTS];   /* 1..3 */
    float poly_coeffs[SILO_DOVI_MAX_SEGMENTS][3];
    float mmr_constant[SILO_DOVI_MAX_SEGMENTS];
    float mmr_coeffs[SILO_DOVI_MAX_SEGMENTS][3][7];
} SiloDoviComp;

typedef struct SiloDoviParams {
    int active;
    int profile;
    int bl_full_range;
    int has_mmr;
    float source_min_pq;
    float source_max_pq;
    float l1_min_pq;
    float l1_max_pq;
    float l1_avg_pq;
    float ycc_to_rgb[3][3];
    float ycc_to_rgb_offset[3];
    float rgb_to_lms[3][3];
    SiloDoviComp comp[3];
} SiloDoviParams;

typedef struct SiloHDR10PlusParams {
    int active;
    float scene_max[3];        /* nits */
    float scene_avg;           /* nits */
    float ootf_target_luma;    /* nits */
    float ootf_knee_x;         /* [0, 1] */
    float ootf_knee_y;         /* [0, 1] */
    int ootf_num_anchors;      /* 0..15 */
    float ootf_anchors[15];    /* [0, 1] */
} SiloHDR10PlusParams;

typedef struct SiloFrameColorDesc {
    SiloInputTransfer src_trc;
    SiloPrimaries src_prim;
    SiloMatrix src_matrix;
    SiloRange src_range;
    int src_bit_depth; /* 8, 10, 12 */

    SiloPrimaries dst_prim;
    SiloOutputTransfer dst_trc;
    SiloMatrix dst_matrix;
    SiloRange dst_range;

    SiloTonemapCurve curve;
    SiloGamutMode gamut_mode;
    float curve_param;        /* NAN for curve default */
    float peak_override_nits; /* 0 = auto from metadata */

    /* Static HDR10 metadata (nits, 0 = unset) */
    float mdcv_min_nits;
    float mdcv_max_nits;
    float max_cll_nits;
    float max_fall_nits;
    int has_mdcv_primaries;
    SiloPrimariesXY mdcv_prim;

    int apply_dovi;
    int apply_hdr10p;

    SiloHDR10PlusParams hdr10p;
    SiloDoviParams dovi;
} SiloFrameColorDesc;

/*
 * Compact POD parameter block shared byte-for-byte with GPU LUT-generation
 * kernels (CUDA, OpenCL, Metal) and CPU LUT builders.
 */
typedef struct SiloColorResolved {
    uint64_t hash;

    int src_trc;
    int src_is_dovi_ipt;
    int gamut_mode;
    int dst_trc;
    int need_tone_map;
    int need_gamut_map;
    int dovi_active;

    /* Input YCbCr [0..1] -> R'G'B' (or DV reshaped -> LMS_PQ) */
    float yuv_to_rgb[3][3];
    float yuv_to_rgb_offset[3];

    /* Linear BT.2020 -> LMS (HPE + 4% crosstalk) */
    float src_rgb_to_lms[3][3];
    /* LMS -> linear dst RGB (BT.709) */
    float dst_lms_to_rgb[3][3];
    /* Linear dst RGB -> LMS (for perceptual gamut mapping) */
    float dst_rgb_to_lms[3][3];
    /* LMS -> linear src RGB (for perceptual gamut mapping) */
    float src_lms_to_rgb[3][3];

    /* Dolby Vision linear LMS -> linear BT.2020 RGB: k_dovi_lms2rgb * dovi.rgb_to_lms */
    float dovi_lms_to_bt2020[3][3];
    /* Full DV reshaping metadata */
    SiloDoviParams dovi;

    /* Tight LUT input domain [lut_min[c] .. lut_max[c]] -> [0..1] via fma(v, lut_scale, lut_offset) */
    float lut_min[3];
    float lut_max[3];
    float lut_scale[3];
    float lut_offset[3];

    /* Output R'G'B' [0..1] -> YCbCr [0..1] */
    float rgb_to_yuv[3][3];
    float rgb_to_yuv_offset[3];

    /* BT.2020 / source linear luma weights (for HLG OOTF) */
    float src_luma_coeffs[3];
    float hlg_gamma;
    float hlg_black_lift;
    float hlg_peak_norm; /* csp_max in SDR-white-normalized units */

    /* Output BT.1886 transfer params */
    float dst_min_norm;
    float dst_max_norm;
    float bt1886_inv_a;
    float bt1886_b;

    /* Tone-mapping LUT in PQ space */
    float tm_input_min_pq;
    float tm_input_max_pq;
    float tm_output_min_pq;
    float tm_output_max_pq;
    float tm_lut_scale;
    float tm_lut_offset;
    float eetf_lut[SILO_EETF_LUT_SIZE];

    /* Perceptual gamut mapping parameters & precomputed hue peak table */
    float gamut_min_pq;
    float gamut_max_pq;
    float gamut_min_rgb; /* 10k normalized */
    float gamut_max_rgb; /* 10k normalized */
    float perceptual_deadzone;
    float perceptual_strength;
    float softclip_knee;
    float hue_max_c[SILO_HUE_LUT_SIZE];
    uint32_t _pad; /* Explicit 8-byte alignment tail padding (must be 0 before hashing) */
} SiloColorResolved;

#if defined(__cplusplus)
static_assert(sizeof(SiloColorResolved) == 5192, "SiloColorResolved ABI size mismatch");
static_assert(offsetof(SiloColorResolved, dovi) == 264, "SiloColorResolved.dovi offset mismatch");
static_assert(offsetof(SiloColorResolved, eetf_lut) == 3112, "SiloColorResolved.eetf_lut offset mismatch");
static_assert(offsetof(SiloColorResolved, hue_max_c) == 4164, "SiloColorResolved.hue_max_c offset mismatch");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(SiloColorResolved) == 5192, "SiloColorResolved ABI size mismatch");
_Static_assert(offsetof(SiloColorResolved, dovi) == 264, "SiloColorResolved.dovi offset mismatch");
_Static_assert(offsetof(SiloColorResolved, eetf_lut) == 3112, "SiloColorResolved.eetf_lut offset mismatch");
_Static_assert(offsetof(SiloColorResolved, hue_max_c) == 4164, "SiloColorResolved.hue_max_c offset mismatch");
#endif

/* Static cache for expensive one-time gamut hue tables */
typedef struct SiloColorState {
    int initialized;
    SiloPrimariesXY cached_src_prim_xy;
    SiloPrimaries cached_dst_prim;
    float cached_dst_min_pq;
    float cached_dst_max_pq;
    float hue_max_c[SILO_HUE_LUT_SIZE];
} SiloColorState;

void silo_color_state_init(SiloColorState *st);

/* Resolves metadata, matrices, tone-map EETF LUT, perceptual hue table, and hash. */
bool silo_dovi_is_bt2020_pq(const SiloFrameColorDesc *desc);

void silo_color_resolve(SiloColorState *st,
                        const SiloFrameColorDesc *desc,
                        SiloColorResolved *out);

/* Recomputes deterministic 64-bit hash after any post-resolve LUT domain override. */
uint64_t silo_color_rehash(SiloColorResolved *r);

/* Evaluates one normalized [0..1] input YCbCr triple -> normalized [0..1] output YCbCr. */
void silo_color_eval_ycbcr(const SiloColorResolved *r,
                           float y_in, float cb_in, float cr_in,
                           float *y_out, float *cb_out, float *cr_out);

/*
 * Builds a 3D YCbCr LUT of dimensions (ny x nc x nc).
 * Memory layout: index = ((iy * nc + icr) * nc + icb) * 4
 * Channels: [Y_out, Cb_out, Cr_out, 0].
 *   - f32: normalized [0..1] floats
 *   - f16: IEEE 754 half-precision floats (for GPU RGBA16F 3D textures)
 *   - u16: Q15 fixed-point [0..32767] (for fast SIMD integer tetrahedral lookup)
 */
void silo_color_build_lut3d_f32_slice(const SiloColorResolved *r,
                                      int ny, int nc, int y_start, int y_end,
                                      float *out_rgba);
void silo_color_build_lut3d_f32(const SiloColorResolved *r,
                                int ny, int nc, float *out_rgba);
void silo_color_build_lut3d_f16(const SiloColorResolved *r,
                                int ny, int nc, uint16_t *out_rgba16f);
void silo_color_build_lut3d_u16_slice(const SiloColorResolved *r,
                                      int ny, int nc, int y_start, int y_end,
                                      uint16_t *out_rgba16);
void silo_color_build_lut3d_u16(const SiloColorResolved *r,
                                int ny, int nc, uint16_t *out_rgba16);

/* Helper: float32 -> IEEE 754 binary16 (round-to-nearest-even) */
uint16_t silo_float_to_f16(float f);

#ifdef __cplusplus
}
#endif

#endif /* AVFILTER_SILO_COLOR_H */
