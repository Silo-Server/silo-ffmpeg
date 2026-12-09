/*
 * Shared SDR scaling kernel definitions, chroma siting math, and 1D tap-table
 * builders for Silo SDR scaling filters (CPU, CUDA, OpenCL).
 *
 * Copyright (c) 2026 Silo Contributors
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#ifndef AVFILTER_SILO_SCALE_COMMON_H
#define AVFILTER_SILO_SCALE_COMMON_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#ifndef SILO_SCALE_STANDALONE
#include "libavutil/common.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixfmt.h"

#include "silo_ff_common.h"
#endif

enum SiloScaleAlgo {
    SILO_SCALE_LANCZOS  = 0, /* Lanczos-3 (radius 3, sharpest, highest VMAF) */
    SILO_SCALE_MITCHELL = 1, /* Mitchell-Netravali B=1/3, C=1/3 (radius 2, balanced/low-ringing) */
    SILO_SCALE_CATMULL  = 2, /* Catmull-Rom B=0, C=0.5 (radius 2, crisp bicubic) */
    SILO_SCALE_SPLINE36 = 3, /* Spline36 (radius 3, reference zimg/libplacebo piecewise cubic) */
    SILO_SCALE_BICUBIC  = 4, /* Keys bicubic A=-0.75 (radius 2) */
    SILO_SCALE_BILINEAR = 5, /* Bilinear / area-box (radius 1, fastest) */
    SILO_SCALE_ALGO_COUNT
};

#ifndef SILO_SCALE_STANDALONE
#define SILO_SCALE_OPT_FLAGS (AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_FILTERING_PARAM)

#define SILO_SCALE_ALGO_OPTIONS(ctx_type, algo_field) \
    { "algo", "Scaling kernel algorithm", offsetof(ctx_type, algo_field), AV_OPT_TYPE_INT, { .i64 = SILO_SCALE_LANCZOS }, 0, SILO_SCALE_ALGO_COUNT - 1, SILO_SCALE_OPT_FLAGS, .unit = "algo" }, \
        { "lanczos",  "Lanczos-3 (sharpest)",               0, AV_OPT_TYPE_CONST, { .i64 = SILO_SCALE_LANCZOS },  0, 0, SILO_SCALE_OPT_FLAGS, .unit = "algo" }, \
        { "mitchell", "Mitchell-Netravali (balanced)",      0, AV_OPT_TYPE_CONST, { .i64 = SILO_SCALE_MITCHELL }, 0, 0, SILO_SCALE_OPT_FLAGS, .unit = "algo" }, \
        { "catmull",  "Catmull-Rom (crisp bicubic)",        0, AV_OPT_TYPE_CONST, { .i64 = SILO_SCALE_CATMULL },  0, 0, SILO_SCALE_OPT_FLAGS, .unit = "algo" }, \
        { "spline36", "Spline36 (reference cubic spline)",  0, AV_OPT_TYPE_CONST, { .i64 = SILO_SCALE_SPLINE36 }, 0, 0, SILO_SCALE_OPT_FLAGS, .unit = "algo" }, \
        { "bicubic",  "Keys bicubic (A=-0.75)",             0, AV_OPT_TYPE_CONST, { .i64 = SILO_SCALE_BICUBIC },  0, 0, SILO_SCALE_OPT_FLAGS, .unit = "algo" }, \
        { "bilinear", "Bilinear / area box (fastest)",      0, AV_OPT_TYPE_CONST, { .i64 = SILO_SCALE_BILINEAR }, 0, 0, SILO_SCALE_OPT_FLAGS, .unit = "algo" }
#endif

static inline float silo_scale_kernel_radius(enum SiloScaleAlgo algo)
{
    switch (algo) {
    case SILO_SCALE_LANCZOS:
    case SILO_SCALE_SPLINE36:
        return 3.0f;
    case SILO_SCALE_MITCHELL:
    case SILO_SCALE_CATMULL:
    case SILO_SCALE_BICUBIC:
        return 2.0f;
    case SILO_SCALE_BILINEAR:
    default:
        return 1.0f;
    }
}

static inline double silo_scale_kernel_weight(enum SiloScaleAlgo algo, double x)
{
    x = fabs(x);
    switch (algo) {
    case SILO_SCALE_LANCZOS: {
        if (x < 1e-9)
            return 1.0;
        if (x >= 3.0)
            return 0.0;
        const double pi_x = 3.14159265358979323846 * x;
        const double pi_x3 = pi_x * (1.0 / 3.0);
        return (sin(pi_x) * sin(pi_x3)) / (pi_x * pi_x3);
    }
    case SILO_SCALE_MITCHELL: {
        if (x < 1.0)
            return ((21.0 * x - 36.0) * x * x + 16.0) * (1.0 / 18.0);
        if (x < 2.0)
            return (((-7.0 * x + 36.0) * x - 60.0) * x + 32.0) * (1.0 / 18.0);
        return 0.0;
    }
    case SILO_SCALE_CATMULL: {
        if (x < 1.0)
            return (1.5 * x - 2.5) * x * x + 1.0;
        if (x < 2.0)
            return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
        return 0.0;
    }
    case SILO_SCALE_SPLINE36: {
        if (x < 1.0) {
            return ((13.0 / 11.0 * x - 453.0 / 209.0) * x - 3.0 / 209.0) * x + 1.0;
        }
        if (x < 2.0) {
            double t = x - 1.0;
            return ((-6.0 / 11.0 * t + 270.0 / 209.0) * t - 156.0 / 209.0) * t;
        }
        if (x < 3.0) {
            double t = x - 2.0;
            return ((1.0 / 11.0 * t - 45.0 / 209.0) * t + 26.0 / 209.0) * t;
        }
        return 0.0;
    }
    case SILO_SCALE_BICUBIC: {
        /* Keys cubic with A = -0.75 */
        if (x < 1.0)
            return (1.25 * x - 2.25) * x * x + 1.0;
        if (x < 2.0)
            return ((-0.75 * x + 3.75) * x - 6.0) * x + 3.0;
        return 0.0;
    }
    case SILO_SCALE_BILINEAR:
    default:
        return (x < 1.0) ? (1.0 - x) : 0.0;
    }
}

#ifndef SILO_SCALE_STANDALONE
/*
 * Exact 4:2:0 -> 4:2:0 chroma sample coordinate shift in input chroma pixel units
 * so input & output chroma preserve identical siting relative to luma.
 *
 * For chroma siting offset s_luma relative to bin center (e.g. LEFT has x_off = -0.25
 * chroma pixels, i.e. co-sited with even luma):
 *   c_in = (o + 0.5 - 0.25) * scale - 0.5 + 0.25
 *        = ((o + 0.5) * scale - 0.5) + 0.25 * (1.0 - scale)
 */
static inline void silo_scale_chroma_shifts_420(enum AVChromaLocation loc,
                                                double scale_x, double scale_y,
                                                double *shift_x, double *shift_y)
{
    double ox = 0.25; /* LEFT default for MPEG-2 / H.264 / HEVC */
    double oy = 0.0;
    switch (loc) {
    case AVCHROMA_LOC_TOPLEFT:
        ox = 0.25; oy =  0.25; break;
    case AVCHROMA_LOC_CENTER:
        ox = 0.0;  oy =  0.0;  break;
    case AVCHROMA_LOC_TOP:
        ox = 0.0;  oy =  0.25; break;
    case AVCHROMA_LOC_BOTTOMLEFT:
        ox = 0.25; oy = -0.25; break;
    case AVCHROMA_LOC_BOTTOM:
        ox = 0.0;  oy = -0.25; break;
    case AVCHROMA_LOC_LEFT:
    case AVCHROMA_LOC_UNSPECIFIED:
    default:
        ox = 0.25; oy =  0.0;  break;
    }
    *shift_x = ox * (1.0 - scale_x);
    *shift_y = oy * (1.0 - scale_y);
}
#endif /* !SILO_SCALE_STANDALONE */

#endif /* AVFILTER_SILO_SCALE_COMMON_H */
