/*
 * Shared FFmpeg AVFrame metadata extraction, option parsing, and output framing
 * for Silo tone-mapping filters (CPU, CUDA, OpenCL, Apple Metal).
 *
 * Copyright (c) 2026 Silo Contributors
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#ifndef AVFILTER_SILO_FF_COMMON_H
#define AVFILTER_SILO_FF_COMMON_H

#include <float.h>
#include <math.h>
#include <string.h>

#include "libavutil/common.h"
#include "libavutil/dovi_meta.h"
#include "libavutil/error.h"
#include "libavutil/frame.h"
#include "libavutil/hdr_dynamic_metadata.h"
#include "libavutil/log.h"
#include "libavutil/mastering_display_metadata.h"
#include "libavutil/mathematics.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"
#include "libavutil/pixfmt.h"
#include "libavutil/rational.h"

#include "silo_color.h"

enum SiloQualityPreset {
    SILO_QUALITY_FAST = 0,
    SILO_QUALITY_HIGH = 1,
    SILO_QUALITY_ULTRA = 2,
    SILO_QUALITY_BALANCED = 3,   /* anti-aliased triangle resize + 3D LUT tone map */
};

typedef struct SiloTonemapOptions {
    int tonemap;       /* SiloTonemapCurve */
    int gamut_mode;    /* SiloGamutMode */
    int quality;       /* SiloQualityPreset */
    int lut_size;      /* 0 = auto from quality preset, else explicit N (17..65) */
    int out_w;         /* 0 = same as input, -2 = aspect-preserving even */
    int out_h;         /* 0 = same as input, -2 = aspect-preserving even */
    int transfer;      /* AVColorTransferCharacteristic */
    int matrix;        /* AVColorSpace */
    int primaries;     /* AVColorPrimaries */
    int range;         /* AVColorRange */
    int apply_dovi;
    int apply_hdr10p;
    int dither;
    double peak;
    double param;
} SiloTonemapOptions;

#define SILO_TONEMAP_OPT_FLAGS (AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_FILTERING_PARAM)

#define SILO_TONEMAP_COMMON_OPTIONS(ctx_type, opt_field) \
    { "tonemap", "Tone-mapping curve", offsetof(ctx_type, opt_field.tonemap), AV_OPT_TYPE_INT, { .i64 = SILO_TM_BT2390 }, 0, SILO_TM_COUNT - 1, SILO_TONEMAP_OPT_FLAGS, .unit = "tonemap" }, \
        { "none",       0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_TM_NONE },       0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "tonemap" }, \
        { "linear",     0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_TM_LINEAR },     0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "tonemap" }, \
        { "gamma",      0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_TM_GAMMA },      0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "tonemap" }, \
        { "clip",       0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_TM_CLIP },       0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "tonemap" }, \
        { "reinhard",   0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_TM_REINHARD },   0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "tonemap" }, \
        { "hable",      0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_TM_HABLE },      0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "tonemap" }, \
        { "mobius",     0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_TM_MOBIUS },     0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "tonemap" }, \
        { "bt2390",     0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_TM_BT2390 },     0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "tonemap" }, \
        { "bt.2390",    0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_TM_BT2390 },     0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "tonemap" }, \
        { "st2094-40",  0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_TM_ST2094_40 },  0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "tonemap" }, \
        { "st2094_40",  0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_TM_ST2094_40 },  0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "tonemap" }, \
        { "st2094-10",  0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_TM_ST2094_10 },  0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "tonemap" }, \
        { "st2094_10",  0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_TM_ST2094_10 },  0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "tonemap" }, \
        { "bt2446a",    0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_TM_BT2446A },    0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "tonemap" }, \
        { "bt.2446a",   0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_TM_BT2446A },    0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "tonemap" }, \
        { "spline",     0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_TM_SPLINE },     0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "tonemap" }, \
    { "gamut_mode", "Gamut-mapping mode", offsetof(ctx_type, opt_field.gamut_mode), AV_OPT_TYPE_INT, { .i64 = SILO_GAMUT_PERCEPTUAL }, 0, SILO_GAMUT_CLIP, SILO_TONEMAP_OPT_FLAGS, .unit = "gamut_mode" }, \
        { "perceptual", 0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_GAMUT_PERCEPTUAL }, 0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "gamut_mode" }, \
        { "softclip",   0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_GAMUT_SOFTCLIP },   0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "gamut_mode" }, \
        { "desaturate", 0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_GAMUT_DESATURATE }, 0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "gamut_mode" }, \
        { "clip",       0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_GAMUT_CLIP },       0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "gamut_mode" }, \
    { "quality", "Quality preset (fast, balanced, high, ultra)", offsetof(ctx_type, opt_field.quality), AV_OPT_TYPE_INT, { .i64 = SILO_QUALITY_HIGH }, SILO_QUALITY_FAST, SILO_QUALITY_BALANCED, SILO_TONEMAP_OPT_FLAGS, .unit = "quality" }, \
        { "fast",       0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_QUALITY_FAST },  0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "quality" }, \
        { "balanced",   0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_QUALITY_BALANCED }, 0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "quality" }, \
        { "high",       0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_QUALITY_HIGH },  0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "quality" }, \
        { "ultra",      0, 0, AV_OPT_TYPE_CONST, { .i64 = SILO_QUALITY_ULTRA }, 0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "quality" }, \
    { "lut_size", "Override 3D LUT grid size (0=auto, 17..65)", offsetof(ctx_type, opt_field.lut_size), AV_OPT_TYPE_INT, { .i64 = 0 }, 0, 65, SILO_TONEMAP_OPT_FLAGS }, \
    { "w", "Optional fused output width (0=same, -2=preserve aspect)", offsetof(ctx_type, opt_field.out_w), AV_OPT_TYPE_INT, { .i64 = 0 }, -2, 16384, SILO_TONEMAP_OPT_FLAGS }, \
    { "h", "Optional fused output height (0=same, -2=preserve aspect)", offsetof(ctx_type, opt_field.out_h), AV_OPT_TYPE_INT, { .i64 = 0 }, -2, 16384, SILO_TONEMAP_OPT_FLAGS }, \
    { "transfer", "Output transfer characteristic", offsetof(ctx_type, opt_field.transfer), AV_OPT_TYPE_INT, { .i64 = AVCOL_TRC_BT709 }, -1, INT_MAX, SILO_TONEMAP_OPT_FLAGS, .unit = "transfer" }, \
    { "t",        "Output transfer characteristic", offsetof(ctx_type, opt_field.transfer), AV_OPT_TYPE_INT, { .i64 = AVCOL_TRC_BT709 }, -1, INT_MAX, SILO_TONEMAP_OPT_FLAGS, .unit = "transfer" }, \
        { "bt709",      0, 0, AV_OPT_TYPE_CONST, { .i64 = AVCOL_TRC_BT709 },        0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "transfer" }, \
        { "bt1886",     0, 0, AV_OPT_TYPE_CONST, { .i64 = AVCOL_TRC_BT709 },        0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "transfer" }, \
        { "srgb",       0, 0, AV_OPT_TYPE_CONST, { .i64 = AVCOL_TRC_IEC61966_2_1 }, 0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "transfer" }, \
        { "gamma22",    0, 0, AV_OPT_TYPE_CONST, { .i64 = AVCOL_TRC_GAMMA22 },      0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "transfer" }, \
    { "matrix",   "Output color matrix", offsetof(ctx_type, opt_field.matrix), AV_OPT_TYPE_INT, { .i64 = AVCOL_SPC_BT709 }, -1, INT_MAX, SILO_TONEMAP_OPT_FLAGS, .unit = "matrix" }, \
    { "m",        "Output color matrix", offsetof(ctx_type, opt_field.matrix), AV_OPT_TYPE_INT, { .i64 = AVCOL_SPC_BT709 }, -1, INT_MAX, SILO_TONEMAP_OPT_FLAGS, .unit = "matrix" }, \
        { "bt709",      0, 0, AV_OPT_TYPE_CONST, { .i64 = AVCOL_SPC_BT709 },      0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "matrix" }, \
        { "bt2020nc",   0, 0, AV_OPT_TYPE_CONST, { .i64 = AVCOL_SPC_BT2020_NCL }, 0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "matrix" }, \
    { "primaries","Output color primaries", offsetof(ctx_type, opt_field.primaries), AV_OPT_TYPE_INT, { .i64 = AVCOL_PRI_BT709 }, -1, INT_MAX, SILO_TONEMAP_OPT_FLAGS, .unit = "primaries" }, \
    { "p",        "Output color primaries", offsetof(ctx_type, opt_field.primaries), AV_OPT_TYPE_INT, { .i64 = AVCOL_PRI_BT709 }, -1, INT_MAX, SILO_TONEMAP_OPT_FLAGS, .unit = "primaries" }, \
        { "bt709",      0, 0, AV_OPT_TYPE_CONST, { .i64 = AVCOL_PRI_BT709 },  0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "primaries" }, \
        { "bt2020",     0, 0, AV_OPT_TYPE_CONST, { .i64 = AVCOL_PRI_BT2020 }, 0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "primaries" }, \
    { "range",    "Output color range", offsetof(ctx_type, opt_field.range), AV_OPT_TYPE_INT, { .i64 = AVCOL_RANGE_MPEG }, -1, INT_MAX, SILO_TONEMAP_OPT_FLAGS, .unit = "range" }, \
    { "r",        "Output color range", offsetof(ctx_type, opt_field.range), AV_OPT_TYPE_INT, { .i64 = AVCOL_RANGE_MPEG }, -1, INT_MAX, SILO_TONEMAP_OPT_FLAGS, .unit = "range" }, \
        { "tv",         0, 0, AV_OPT_TYPE_CONST, { .i64 = AVCOL_RANGE_MPEG }, 0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "range" }, \
        { "limited",    0, 0, AV_OPT_TYPE_CONST, { .i64 = AVCOL_RANGE_MPEG }, 0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "range" }, \
        { "pc",         0, 0, AV_OPT_TYPE_CONST, { .i64 = AVCOL_RANGE_JPEG }, 0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "range" }, \
        { "full",       0, 0, AV_OPT_TYPE_CONST, { .i64 = AVCOL_RANGE_JPEG }, 0, 0, SILO_TONEMAP_OPT_FLAGS, .unit = "range" }, \
    { "apply_dovi",   "Apply Dolby Vision RPU metadata if present", offsetof(ctx_type, opt_field.apply_dovi), AV_OPT_TYPE_BOOL, { .i64 = 1 }, 0, 1, SILO_TONEMAP_OPT_FLAGS }, \
    { "apply_hdr10p", "Apply HDR10+ dynamic metadata if present", offsetof(ctx_type, opt_field.apply_hdr10p), AV_OPT_TYPE_BOOL, { .i64 = 1 }, 0, 1, SILO_TONEMAP_OPT_FLAGS }, \
    { "dither",       "Apply ordered Bayer dithering on 8-bit output", offsetof(ctx_type, opt_field.dither), AV_OPT_TYPE_BOOL, { .i64 = 0 }, 0, 1, SILO_TONEMAP_OPT_FLAGS }, \
    { "peak",         "Signal peak override in nits (0=auto from metadata)", offsetof(ctx_type, opt_field.peak), AV_OPT_TYPE_DOUBLE, { .dbl = 0.0 }, 0.0, 10000.0, SILO_TONEMAP_OPT_FLAGS }, \
    { "param",        "Curve-specific tuning parameter", offsetof(ctx_type, opt_field.param), AV_OPT_TYPE_DOUBLE, { .dbl = NAN }, -1e6, 1e6, SILO_TONEMAP_OPT_FLAGS }

static inline double silo_q2d_safe(AVRational q)
{
    return (q.den > 0) ? av_q2d(q) : 0.0;
}

static inline int silo_ff_validate_options(void *log_ctx, const SiloTonemapOptions *opt)
{
    if (opt->lut_size != 0 && (opt->lut_size < 17 || opt->lut_size > 65)) {
        av_log(log_ctx, AV_LOG_ERROR, "Invalid lut_size %d (expected 0 or 17..65)\n", opt->lut_size);
        return AVERROR(EINVAL);
    }
    if (opt->transfer != -1 &&
        opt->transfer != AVCOL_TRC_BT709 &&
        opt->transfer != AVCOL_TRC_IEC61966_2_1 &&
        opt->transfer != AVCOL_TRC_GAMMA22) {
        av_log(log_ctx, AV_LOG_ERROR, "Unsupported output transfer %d (supported: bt709/bt1886, srgb, gamma22)\n", opt->transfer);
        return AVERROR(EINVAL);
    }
    if (opt->matrix != -1 &&
        opt->matrix != AVCOL_SPC_BT709 &&
        opt->matrix != AVCOL_SPC_BT2020_NCL) {
        av_log(log_ctx, AV_LOG_ERROR, "Unsupported output matrix %d (supported: bt709, bt2020nc)\n", opt->matrix);
        return AVERROR(EINVAL);
    }
    if (opt->primaries != -1 &&
        opt->primaries != AVCOL_PRI_BT709 &&
        opt->primaries != AVCOL_PRI_BT2020) {
        av_log(log_ctx, AV_LOG_ERROR, "Unsupported output primaries %d (supported: bt709, bt2020)\n", opt->primaries);
        return AVERROR(EINVAL);
    }
    if (opt->range != -1 &&
        opt->range != AVCOL_RANGE_MPEG &&
        opt->range != AVCOL_RANGE_JPEG) {
        av_log(log_ctx, AV_LOG_ERROR, "Unsupported output range %d (supported: tv/limited, pc/full)\n", opt->range);
        return AVERROR(EINVAL);
    }
    return 0;
}

static inline int silo_ff_resolve_scale_dims(int in_w, int in_h,
                                             int opt_w, int opt_h,
                                             int *out_w, int *out_h)
{
    int64_t w = opt_w, h = opt_h;
    if (in_w <= 0 || in_h <= 0)
        return AVERROR(EINVAL);
    if (w < -2 || h < -2)
        return AVERROR(EINVAL);

    if (w == 0 && h == 0) {
        w = in_w;
        h = in_h;
    } else if (w < 0 && h <= 0) {
        return AVERROR(EINVAL);
    } else if (h < 0 && w <= 0) {
        return AVERROR(EINVAL);
    } else if (w == 0 && h > 0) {
        w = in_w;
    } else if (h == 0 && w > 0) {
        h = in_h;
    } else if (w < 0 && h > 0) {
        /* Match scale=-2 by rounding in units of two pixels. Rounding
         * to a whole pixel first can exceed the requested frame size. */
        int64_t align = -w;
        w = av_rescale(h, in_w, in_h * align) * align;
        if (w < 2) w = 2;
    } else if (h < 0 && w > 0) {
        int64_t align = -h;
        h = av_rescale(w, in_h, in_w * align) * align;
        if (h < 2) h = 2;
    }

    if (w <= 0 || h <= 0 || w > 16384 || h > 16384)
        return AVERROR(EINVAL);

    /* Ensure even dimensions for 4:2:0 */
    w &= ~1;
    h &= ~1;
    if (w < 2) w = 2;
    if (h < 2) h = 2;
    *out_w = w;
    *out_h = h;
    return 0;
}

static inline void silo_ff_extract_frame_color_desc(const AVFrame *in,
                                                    enum AVPixelFormat sw_fmt,
                                                    const SiloTonemapOptions *opt,
                                                    SiloFrameColorDesc *desc)
{
    memset(desc, 0, sizeof(*desc));

    const AVPixFmtDescriptor *pdesc = av_pix_fmt_desc_get(sw_fmt);
    desc->src_bit_depth = (pdesc && pdesc->nb_components > 0) ? pdesc->comp[0].depth : 10;

    switch (in->color_trc) {
    case AVCOL_TRC_ARIB_STD_B67: desc->src_trc = SILO_TRC_HLG; break;
    case AVCOL_TRC_SMPTE2084:    desc->src_trc = SILO_TRC_PQ;  break;
    case AVCOL_TRC_BT709:        desc->src_trc = SILO_TRC_BT709; break;
    default:                     desc->src_trc = SILO_TRC_PQ;  break;
    }

    switch (in->color_primaries) {
    case AVCOL_PRI_BT709:       desc->src_prim = SILO_PRIM_BT709; break;
    case AVCOL_PRI_SMPTE432:    desc->src_prim = SILO_PRIM_P3D65; break;
    case AVCOL_PRI_BT2020:
    default:                    desc->src_prim = SILO_PRIM_BT2020; break;
    }

    switch (in->colorspace) {
    case AVCOL_SPC_BT709:       desc->src_matrix = SILO_MAT_BT709; break;
    case AVCOL_SPC_BT2020_NCL:
    default:                    desc->src_matrix = SILO_MAT_BT2020NC; break;
    }

    desc->src_range = (in->color_range == AVCOL_RANGE_JPEG) ? SILO_RANGE_FULL : SILO_RANGE_LIMITED;

    /* Output color space */
    desc->dst_prim = (opt->primaries == AVCOL_PRI_BT2020) ? SILO_PRIM_BT2020 : SILO_PRIM_BT709;
    desc->dst_matrix = (opt->matrix == AVCOL_SPC_BT2020_NCL) ? SILO_MAT_BT2020NC : SILO_MAT_BT709;
    desc->dst_range = (opt->range == AVCOL_RANGE_JPEG) ? SILO_RANGE_FULL : SILO_RANGE_LIMITED;
    switch (opt->transfer) {
    case AVCOL_TRC_IEC61966_2_1: desc->dst_trc = SILO_OUT_TRC_SRGB; break;
    case AVCOL_TRC_GAMMA22:      desc->dst_trc = SILO_OUT_TRC_GAMMA22; break;
    case AVCOL_TRC_BT709:
    default:                     desc->dst_trc = SILO_OUT_TRC_BT1886; break;
    }

    desc->curve = (SiloTonemapCurve)opt->tonemap;
    desc->gamut_mode = (SiloGamutMode)opt->gamut_mode;
    desc->curve_param = (float)opt->param;
    desc->peak_override_nits = (float)opt->peak;
    desc->apply_dovi = opt->apply_dovi;
    desc->apply_hdr10p = opt->apply_hdr10p;

    /* Static HDR10 mastering display metadata */
    const AVFrameSideData *sd_mdcv = av_frame_get_side_data(in, AV_FRAME_DATA_MASTERING_DISPLAY_METADATA);
    if (sd_mdcv && sd_mdcv->size >= sizeof(AVMasteringDisplayMetadata)) {
        const AVMasteringDisplayMetadata *mdm = (const AVMasteringDisplayMetadata *)sd_mdcv->data;
        if (mdm->has_luminance) {
            double max_l = silo_q2d_safe(mdm->max_luminance);
            double min_l = silo_q2d_safe(mdm->min_luminance);
            if (max_l >= 5.0 && min_l >= 0.0 && min_l < max_l) {
                desc->mdcv_max_nits = (float)max_l;
                desc->mdcv_min_nits = (float)min_l;
            }
        }
        if (mdm->has_primaries) {
            desc->has_mdcv_primaries = 1;
            desc->mdcv_prim.rx = (float)silo_q2d_safe(mdm->display_primaries[0][0]);
            desc->mdcv_prim.ry = (float)silo_q2d_safe(mdm->display_primaries[0][1]);
            desc->mdcv_prim.gx = (float)silo_q2d_safe(mdm->display_primaries[1][0]);
            desc->mdcv_prim.gy = (float)silo_q2d_safe(mdm->display_primaries[1][1]);
            desc->mdcv_prim.bx = (float)silo_q2d_safe(mdm->display_primaries[2][0]);
            desc->mdcv_prim.by = (float)silo_q2d_safe(mdm->display_primaries[2][1]);
            desc->mdcv_prim.wx = (float)silo_q2d_safe(mdm->white_point[0]);
            desc->mdcv_prim.wy = (float)silo_q2d_safe(mdm->white_point[1]);
        }
    }

    /* Static HDR10 content light level */
    const AVFrameSideData *sd_cll = av_frame_get_side_data(in, AV_FRAME_DATA_CONTENT_LIGHT_LEVEL);
    if (sd_cll && sd_cll->size >= sizeof(AVContentLightMetadata)) {
        const AVContentLightMetadata *clm = (const AVContentLightMetadata *)sd_cll->data;
        if (clm->MaxCLL > 0)
            desc->max_cll_nits = (float)clm->MaxCLL;
        if (clm->MaxFALL > 0)
            desc->max_fall_nits = (float)clm->MaxFALL;
    }

    /* HDR10+ dynamic metadata (SMPTE ST 2094-40) */
    if (opt->apply_hdr10p) {
        const AVFrameSideData *sd_dhp = av_frame_get_side_data(in, AV_FRAME_DATA_DYNAMIC_HDR_PLUS);
        if (sd_dhp && sd_dhp->size >= sizeof(AVDynamicHDRPlus)) {
            const AVDynamicHDRPlus *dhp = (const AVDynamicHDRPlus *)sd_dhp->data;
            if (dhp->application_version < 2 && dhp->num_windows > 0) {
                const AVHDRPlusColorTransformParams *pars = &dhp->params[0];
                desc->hdr10p.active = 1;
                desc->hdr10p.scene_max[0] = (float)(10000.0 * silo_q2d_safe(pars->maxscl[0]));
                desc->hdr10p.scene_max[1] = (float)(10000.0 * silo_q2d_safe(pars->maxscl[1]));
                desc->hdr10p.scene_max[2] = (float)(10000.0 * silo_q2d_safe(pars->maxscl[2]));
                desc->hdr10p.scene_avg    = (float)(10000.0 * silo_q2d_safe(pars->average_maxrgb));

                float hist_max = 0.0f;
                for (int i = 0; i < pars->num_distribution_maxrgb_percentiles; i++) {
                    float hv = (float)silo_q2d_safe(pars->distribution_maxrgb[i].percentile);
                    if (hv > hist_max)
                        hist_max = hv;
                }
                hist_max *= 10000.0f;
                for (int c = 0; c < 3; c++) {
                    if (desc->hdr10p.scene_max[c] <= 0.0f)
                        desc->hdr10p.scene_max[c] = hist_max;
                }

                if (pars->tone_mapping_flag == 1) {
                    desc->hdr10p.ootf_target_luma = (float)silo_q2d_safe(dhp->targeted_system_display_maximum_luminance);
                    desc->hdr10p.ootf_knee_x = (float)silo_q2d_safe(pars->knee_point_x);
                    desc->hdr10p.ootf_knee_y = (float)silo_q2d_safe(pars->knee_point_y);
                    int n = pars->num_bezier_curve_anchors;
                    if (n > 15) n = 15;
                    desc->hdr10p.ootf_num_anchors = n;
                    for (int i = 0; i < n; i++)
                        desc->hdr10p.ootf_anchors[i] = (float)silo_q2d_safe(pars->bezier_curve_anchors[i]);
                }
            }
        }
    }

    /* Dolby Vision RPU metadata */
    if (opt->apply_dovi) {
        const AVFrameSideData *sd_dovi = av_frame_get_side_data(in, AV_FRAME_DATA_DOVI_METADATA);
        if (sd_dovi && sd_dovi->size > 0) {
            const AVDOVIMetadata *meta = (const AVDOVIMetadata *)sd_dovi->data;
            const AVDOVIRpuDataHeader *hdr = av_dovi_get_header(meta);
            const AVDOVIDataMapping *map = av_dovi_get_mapping(meta);
            const AVDOVIColorMetadata *col = av_dovi_get_color(meta);
            if (hdr && map && col && hdr->disable_residual_flag &&
                hdr->bl_bit_depth >= 8 && hdr->bl_bit_depth <= 16 &&
                hdr->coef_log2_denom <= 32) {
                desc->dovi.active = 1;
                desc->dovi.profile = hdr->vdr_rpu_profile;
                desc->dovi.bl_full_range = hdr->bl_video_full_range_flag;
                desc->dovi.source_min_pq = (float)col->source_min_pq / 4095.0f;
                desc->dovi.source_max_pq = (float)col->source_max_pq / 4095.0f;

                const AVDOVIDmData *l1 = av_dovi_find_level(meta, 1);
                if (l1) {
                    desc->dovi.l1_min_pq = (float)l1->l1.min_pq / 4095.0f;
                    desc->dovi.l1_max_pq = (float)l1->l1.max_pq / 4095.0f;
                    desc->dovi.l1_avg_pq = (float)l1->l1.avg_pq / 4095.0f;
                }

                for (int i = 0; i < 3; i++) {
                    desc->dovi.ycc_to_rgb_offset[i] = (float)silo_q2d_safe(col->ycc_to_rgb_offset[i]);
                    for (int j = 0; j < 3; j++) {
                        desc->dovi.ycc_to_rgb[i][j] = (float)silo_q2d_safe(col->ycc_to_rgb_matrix[i * 3 + j]);
                        desc->dovi.rgb_to_lms[i][j] = (float)silo_q2d_safe(col->rgb_to_lms_matrix[i * 3 + j]);
                    }
                }

                const float pscale = 1.0f / (float)((1u << hdr->bl_bit_depth) - 1u);
                const float cscale = ldexpf(1.0f, -(int)hdr->coef_log2_denom);
                for (int c = 0; c < 3; c++) {
                    const AVDOVIReshapingCurve *csrc = &map->curves[c];
                    SiloDoviComp *cdst = &desc->dovi.comp[c];
                    int np = csrc->num_pivots;
                    if (np > SILO_DOVI_MAX_PIVOTS) np = SILO_DOVI_MAX_PIVOTS;
                    cdst->num_pivots = np;
                    for (int i = 0; i < np; i++)
                        cdst->pivots[i] = pscale * (float)csrc->pivots[i];
                    for (int i = 0; i < np - 1; i++) {
                        cdst->method[i] = (uint8_t)csrc->mapping_idc[i];
                        if (csrc->mapping_idc[i] == AV_DOVI_MAPPING_POLYNOMIAL) {
                            for (int k = 0; k < 3; k++) {
                                cdst->poly_coeffs[i][k] = (k <= csrc->poly_order[i])
                                    ? (cscale * (float)csrc->poly_coef[i][k]) : 0.0f;
                            }
                        } else if (csrc->mapping_idc[i] == AV_DOVI_MAPPING_MMR) {
                            int ord = csrc->mmr_order[i];
                            if (ord > 3) ord = 3;
                            cdst->mmr_order[i] = (uint8_t)ord;
                            cdst->mmr_constant[i] = cscale * (float)csrc->mmr_constant[i];
                            for (int j = 0; j < ord; j++) {
                                for (int k = 0; k < 7; k++)
                                    cdst->mmr_coeffs[i][j][k] = cscale * (float)csrc->mmr_coef[i][j][k];
                            }
                        }
                    }
                }
            }
        }
    }
}

static inline float silo_mitchell_weight(float x)
{
    x = fabsf(x);
    if (x < 1.0f)
        return ((21.0f * x - 36.0f) * x * x + 16.0f) * (1.0f / 18.0f);
    if (x < 2.0f)
        return (((-7.0f * x + 36.0f) * x - 60.0f) * x + 32.0f) * (1.0f / 18.0f);
    return 0.0f;
}

static inline void silo_ff_update_output_frame_props(AVFrame *out,
                                                     const SiloTonemapOptions *opt)
{
    out->color_trc       = (enum AVColorTransferCharacteristic)(opt->transfer >= 0 ? opt->transfer : AVCOL_TRC_BT709);
    out->colorspace      = (enum AVColorSpace)(opt->matrix >= 0 ? opt->matrix : AVCOL_SPC_BT709);
    out->color_primaries = (enum AVColorPrimaries)(opt->primaries >= 0 ? opt->primaries : AVCOL_PRI_BT709);
    out->color_range     = (enum AVColorRange)(opt->range >= 0 ? opt->range : AVCOL_RANGE_MPEG);

    av_frame_remove_side_data(out, AV_FRAME_DATA_MASTERING_DISPLAY_METADATA);
    av_frame_remove_side_data(out, AV_FRAME_DATA_CONTENT_LIGHT_LEVEL);
    av_frame_remove_side_data(out, AV_FRAME_DATA_DYNAMIC_HDR_PLUS);
    av_frame_remove_side_data(out, AV_FRAME_DATA_DOVI_METADATA);
    av_frame_remove_side_data(out, AV_FRAME_DATA_DOVI_RPU_BUFFER);
}

#endif /* AVFILTER_SILO_FF_COMMON_H */
