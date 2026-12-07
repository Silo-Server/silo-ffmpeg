/*
 * Silo event-driven GPU subtitle burn-in filter for CUDA frames.
 *
 * Renders ASS/SSA/SRT subtitles with libass and composites only changed
 * dirty-rect alpha bitmaps directly onto CUDA NV12/P010/YUV420P surfaces:
 *   - Zero hwdownload / hwupload round-trips.
 *   - Case 0 (no active subtitle): zero GPU work, zero copy.
 *   - Case 1 (detect_change == 0): zero CPU packing, zero PCIe upload.
 *   - Case 2 (detect_change != 0): single pinned HtoD upload via 4-slot
 *     async ring buffer + active 32x32 tile-binned CUDA dispatch.
 *   - In-place compositing when AVFrame is writable; async CoW otherwise.
 *
 * Copyright (c) 2026 Silo Contributors
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <ass/ass.h>

#include "libavutil/avstring.h"
#include "libavutil/bprint.h"
#include "libavutil/common.h"
#include "libavutil/cuda_check.h"
#include "libavutil/hwcontext.h"
#include "libavutil/hwcontext_cuda_internal.h"
#include "libavutil/imgutils.h"
#include "libavutil/log.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"

#include "avfilter.h"
#include "filters.h"
#include "formats.h"
#include "video.h"

#include "cuda/load_helper.h"
#include "silo_srt.h"

extern const unsigned char ff_silo_subtitles_ptx_data[];
extern const unsigned int  ff_silo_subtitles_ptx_len;

#define CHECK_CU(x) FF_CUDA_CHECK_DL(ctx, s->hwctx->internal->cuda_dl, x)

#define SILO_SUB_RING_SLOTS 4
#define SILO_SUB_TILE_SHIFT 5 /* 32x32 pixel tiles */
#define SILO_SUB_TILE_SIZE  (1 << SILO_SUB_TILE_SHIFT)
#define SILO_SUB_ALIGN16(n) (((size_t)(n) + 15u) & ~(size_t)15u)
#define SILO_SUB_MAX_RECTS       (1u << 20)
#define SILO_SUB_MAX_TILE_IDS    (16u * 1024u * 1024u)
#define SILO_SUB_MAX_ATLAS_BYTES (256u * 1024u * 1024u)

/* Must match cuda/silo_subtitles.cu byte-for-byte */
typedef struct SiloSubRect {
    int dst_x;
    int dst_y;
    int w;
    int h;
    uint32_t atlas_offset;
    float y_col;
    float cb_col;
    float cr_col;
    float alpha_scale;
} SiloSubRect;

typedef struct SiloSubTile {
    uint16_t tx;
    uint16_t ty;
    uint32_t start;
    uint32_t count;
    uint32_t pad;
} SiloSubTile;

typedef struct SiloSubRingSlot {
    uint8_t    *h_buf;    /* Pinned host staging buffer */
    CUdeviceptr d_buf;    /* Matching GPU device buffer */
    size_t      capacity;
    CUevent     done_ev;
    int         ev_recorded;

    /* Offsets inside d_buf for the active upload */
    size_t      off_rects;
    size_t      off_tiles;
    size_t      off_ids;
    size_t      off_atlas;
    uint32_t    num_active_tiles;
} SiloSubRingSlot;

typedef struct SiloSubtitlesCUDAContext {
    const AVClass *class;

    /* Options */
    char *filename;
    char *fontsdir;
    char *force_style;
    int   original_w;
    int   original_h;
    int   alpha;
    int   shaping;

    /* libass state */
    ASS_Library  *library;
    ASS_Renderer *renderer;
    ASS_Track    *track;
    char         *force_style_copy;

    /* Frame format & tile grid */
    enum AVPixelFormat sw_fmt;
    int width, height;
    int ntx, nty;
    uint32_t *tile_counts;
    uint32_t *tile_write_pos;

    /* CUDA state */
    AVBufferRef         *hw_device_ctx;
    AVCUDADeviceContext *hwctx;
    CUmodule             cu_module;
    CUfunction           cu_func;
    CUstream             cu_stream;

    /* 4-slot async ring buffer for changed subtitle bitmaps */
    SiloSubRingSlot slots[SILO_SUB_RING_SLOTS];
    int             cur_slot;
    int             has_active_subs;
    enum AVColorSpace last_colorspace;
    enum AVColorRange last_color_range;
} SiloSubtitlesCUDAContext;

static const int ass_log_level_map[] = {
    [0] = AV_LOG_FATAL,
    [1] = AV_LOG_ERROR,
    [2] = AV_LOG_WARNING,
    [3] = AV_LOG_WARNING,
    [4] = AV_LOG_INFO,
    [5] = AV_LOG_INFO,
    [6] = AV_LOG_VERBOSE,
    [7] = AV_LOG_DEBUG,
};

static void silo_ass_log_cb(int ass_level, const char *fmt, va_list args, void *ctx)
{
    int clipped = av_clip(ass_level, 0, FF_ARRAY_ELEMS(ass_log_level_map) - 1);
    av_vlog(ctx, ass_log_level_map[clipped], fmt, args);
    av_log(ctx, ass_log_level_map[clipped], "\n");
}

static int file_looks_like_ass(const char *filename, const char *data, size_t len)
{
    const char *dot = strrchr(filename, '.');
    if (dot && (!av_strcasecmp(dot, ".ass") || !av_strcasecmp(dot, ".ssa")))
        return 1;

    /* Peek at first ~1KB for ASS section headers */
    size_t scan = FFMIN(len, (size_t)1024);
    for (size_t i = 0; i + 12 <= scan; i++) {
        if (!av_strncasecmp(data + i, "[Script Info]", 13) ||
            !av_strncasecmp(data + i, "[V4+ Styles]", 12) ||
            !av_strncasecmp(data + i, "[V4 Styles]", 11))
            return 1;
    }
    return 0;
}

static int load_subtitle_track(AVFilterContext *ctx)
{
    SiloSubtitlesCUDAContext *s = ctx->priv;
    FILE *fp;
    long fsize;
    char *raw = NULL;
    size_t nread;
    const char *text;
    size_t text_len;
    int ret = 0;

    fp = fopen(s->filename, "rb");
    if (!fp) {
        av_log(ctx, AV_LOG_ERROR, "Unable to open subtitle file '%s'\n", s->filename);
        return AVERROR(ENOENT);
    }

    if (fseek(fp, 0, SEEK_END) != 0 || (fsize = ftell(fp)) < 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        av_log(ctx, AV_LOG_ERROR, "Unable to determine size of '%s'\n", s->filename);
        return AVERROR(EIO);
    }
    if (fsize > 64 * 1024 * 1024) {
        fclose(fp);
        av_log(ctx, AV_LOG_ERROR, "Subtitle file '%s' exceeds 64 MB limit\n", s->filename);
        return AVERROR(EINVAL);
    }

    raw = av_malloc((size_t)fsize + 1);
    if (!raw) {
        fclose(fp);
        return AVERROR(ENOMEM);
    }
    nread = fread(raw, 1, (size_t)fsize, fp);
    fclose(fp);
    raw[nread] = '\0';

    /* Strip UTF-8 BOM if present */
    text = raw;
    text_len = nread;
    if (text_len >= 3 &&
        (uint8_t)text[0] == 0xEF &&
        (uint8_t)text[1] == 0xBB &&
        (uint8_t)text[2] == 0xBF) {
        text += 3;
        text_len -= 3;
    }

    if (file_looks_like_ass(s->filename, text, text_len)) {
        s->track = ass_read_memory(s->library, (char *)text, text_len, NULL);
    } else {
        char *ass_buf = NULL;
        size_t ass_len = 0;
        ret = silo_srt_to_ass(text, text_len, 384, 288, &ass_buf, &ass_len);
        if (ret < 0) {
            av_free(raw);
            return ret;
        }
        s->track = ass_read_memory(s->library, ass_buf, ass_len, NULL);
        av_free(ass_buf);
    }
    av_free(raw);

    if (!s->track) {
        av_log(ctx, AV_LOG_ERROR, "Failed to parse subtitle track from '%s'\n", s->filename);
        return AVERROR(EINVAL);
    }

    if (s->force_style && s->force_style[0]) {
        char **list = NULL;
        char *tmp = NULL;
        int n = 0;

        s->force_style_copy = av_strdup(s->force_style);
        if (!s->force_style_copy)
            return AVERROR(ENOMEM);

        for (char *tok = av_strtok(s->force_style_copy, ",", &tmp);
             tok != NULL;
             tok = av_strtok(NULL, ",", &tmp)) {
            av_dynarray_add(&list, &n, tok);
            if (!list)
                return AVERROR(ENOMEM);
        }
        av_dynarray_add(&list, &n, NULL);
        if (!list)
            return AVERROR(ENOMEM);

        ass_set_style_overrides(s->library, list);
        ass_process_force_style(s->track);
        av_free(list);
    }

    return 0;
}

/* ---- RGB -> YCbCr conversion for subtitle colors ---- */

static void compute_subtitle_ycbcr(uint32_t ass_color,
                                   enum AVColorSpace csp,
                                   enum AVColorRange range,
                                   int is_10bit,
                                   float *y_out, float *cb_out, float *cr_out)
{
    float r = (float)((ass_color >> 24) & 0xFF) / 255.0f;
    float g = (float)((ass_color >> 16) & 0xFF) / 255.0f;
    float b = (float)((ass_color >>  8) & 0xFF) / 255.0f;

    float kr, kb;
    switch (csp) {
    case AVCOL_SPC_BT2020_NCL:
    case AVCOL_SPC_BT2020_CL:
        kr = 0.2627f; kb = 0.0593f;
        break;
    case AVCOL_SPC_SMPTE170M:
    case AVCOL_SPC_BT470BG:
        kr = 0.2990f; kb = 0.1140f;
        break;
    case AVCOL_SPC_SMPTE240M:
        kr = 0.2120f; kb = 0.0870f;
        break;
    case AVCOL_SPC_FCC:
        kr = 0.3000f; kb = 0.1100f;
        break;
    case AVCOL_SPC_BT709:
    default:
        kr = 0.2126f; kb = 0.0722f;
        break;
    }
    float kg = 1.0f - kr - kb;

    float y  = kr * r + kg * g + kb * b;
    float cb = -0.5f * (kr / (1.0f - kb)) * r - 0.5f * (kg / (1.0f - kb)) * g + 0.5f * b;
    float cr =  0.5f * r - 0.5f * (kg / (1.0f - kr)) * g - 0.5f * (kb / (1.0f - kr)) * b;

    if (is_10bit) {
        if (range == AVCOL_RANGE_JPEG) {
            *y_out  = y * 1023.0f;
            *cb_out = 512.0f + cb * 1023.0f;
            *cr_out = 512.0f + cr * 1023.0f;
        } else {
            *y_out  = 64.0f  + y  * 876.0f;
            *cb_out = 512.0f + cb * 896.0f;
            *cr_out = 512.0f + cr * 896.0f;
        }
    } else {
        if (range == AVCOL_RANGE_JPEG) {
            *y_out  = y * 255.0f;
            *cb_out = 128.0f + cb * 255.0f;
            *cr_out = 128.0f + cr * 255.0f;
        } else {
            *y_out  = 16.0f  + y  * 219.0f;
            *cb_out = 128.0f + cb * 224.0f;
            *cr_out = 128.0f + cr * 224.0f;
        }
    }
}

static enum AVColorSpace resolve_ass_colorspace(ASS_YCbCrMatrix m, enum AVColorSpace frame_csp)
{
    switch (m) {
    case YCBCR_NONE:          return (frame_csp != AVCOL_SPC_UNSPECIFIED) ? frame_csp : AVCOL_SPC_BT709;
    case YCBCR_BT709_TV:
    case YCBCR_BT709_PC:      return AVCOL_SPC_BT709;
    case YCBCR_SMPTE240M_TV:
    case YCBCR_SMPTE240M_PC:  return AVCOL_SPC_SMPTE240M;
    case YCBCR_FCC_TV:
    case YCBCR_FCC_PC:        return AVCOL_SPC_FCC;
    case YCBCR_BT601_TV:
    case YCBCR_BT601_PC:      return AVCOL_SPC_SMPTE170M;
    case YCBCR_DEFAULT:
    case YCBCR_UNKNOWN:
    default:
        return (frame_csp != AVCOL_SPC_UNSPECIFIED) ? frame_csp : AVCOL_SPC_BT709;
    }
}

static enum AVColorRange resolve_ass_range(ASS_YCbCrMatrix m, enum AVColorRange frame_range)
{
    switch (m) {
    case YCBCR_NONE:          return (frame_range != AVCOL_RANGE_UNSPECIFIED) ? frame_range : AVCOL_RANGE_MPEG;
    case YCBCR_BT709_PC:
    case YCBCR_BT601_PC:
    case YCBCR_SMPTE240M_PC:
    case YCBCR_FCC_PC:        return AVCOL_RANGE_JPEG;
    default:                  return AVCOL_RANGE_MPEG;
    }
}

/* ---- CUDA Filter Lifecycle ---- */

static av_cold int silo_subtitles_cuda_init(AVFilterContext *ctx)
{
    SiloSubtitlesCUDAContext *s = ctx->priv;

    if (!s->filename || !s->filename[0]) {
        av_log(ctx, AV_LOG_ERROR, "silo_subtitles_cuda requires a 'filename' option.\n");
        return AVERROR(EINVAL);
    }

    s->library = ass_library_init();
    if (!s->library) {
        av_log(ctx, AV_LOG_ERROR, "Could not initialize libass library.\n");
        return AVERROR(ENOMEM);
    }
    ass_set_message_cb(s->library, silo_ass_log_cb, ctx);
    ass_set_fonts_dir(s->library, s->fontsdir);
    ass_set_extract_fonts(s->library, 1);

    s->renderer = ass_renderer_init(s->library);
    if (!s->renderer) {
        av_log(ctx, AV_LOG_ERROR, "Could not initialize libass renderer.\n");
        return AVERROR(ENOMEM);
    }

    ass_set_fonts(s->renderer, NULL, "sans-serif", ASS_FONTPROVIDER_AUTODETECT, NULL, 1);

    return load_subtitle_track(ctx);
}

static av_cold void silo_subtitles_cuda_uninit(AVFilterContext *ctx)
{
    SiloSubtitlesCUDAContext *s = ctx->priv;

    if (s->hwctx) {
        CudaFunctions *cu = s->hwctx->internal->cuda_dl;
        CUcontext dummy;

        if (CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx)) >= 0) {
            for (int i = 0; i < SILO_SUB_RING_SLOTS; i++) {
                if (s->slots[i].done_ev) {
                    if (s->slots[i].ev_recorded)
                        cu->cuEventSynchronize(s->slots[i].done_ev);
                    cu->cuEventDestroy(s->slots[i].done_ev);
                    s->slots[i].done_ev = NULL;
                }
                if (s->slots[i].d_buf) {
                    cu->cuMemFree(s->slots[i].d_buf);
                    s->slots[i].d_buf = 0;
                }
                if (s->slots[i].h_buf) {
                    cu->cuMemFreeHost(s->slots[i].h_buf);
                    s->slots[i].h_buf = NULL;
                }
                s->slots[i].capacity = 0;
            }
            if (s->cu_module) {
                cu->cuModuleUnload(s->cu_module);
                s->cu_module = NULL;
            }
            cu->cuCtxPopCurrent(&dummy);
        }
    }

    av_freep(&s->tile_counts);
    av_freep(&s->tile_write_pos);
    av_freep(&s->force_style_copy);
    av_buffer_unref(&s->hw_device_ctx);

    if (s->track) {
        ass_free_track(s->track);
        s->track = NULL;
    }
    if (s->renderer) {
        ass_renderer_done(s->renderer);
        s->renderer = NULL;
    }
    if (s->library) {
        ass_library_done(s->library);
        s->library = NULL;
    }
}

static int silo_subtitles_cuda_config_output(AVFilterLink *outlink)
{
    AVFilterContext *ctx = outlink->src;
    AVFilterLink *inlink = ctx->inputs[0];
    FilterLink *inl = ff_filter_link(inlink);
    FilterLink *outl = ff_filter_link(outlink);
    SiloSubtitlesCUDAContext *s = ctx->priv;
    AVHWFramesContext *in_frames_ctx;
    CudaFunctions *cu;
    CUcontext dummy;
    const char *kernel_name;
    int err;

    if (!inl->hw_frames_ctx) {
        av_log(ctx, AV_LOG_ERROR, "silo_subtitles_cuda requires a CUDA hardware frames context.\n");
        return AVERROR(EINVAL);
    }

    in_frames_ctx = (AVHWFramesContext *)inl->hw_frames_ctx->data;
    if (in_frames_ctx->format != AV_PIX_FMT_CUDA) {
        av_log(ctx, AV_LOG_ERROR, "silo_subtitles_cuda requires AV_PIX_FMT_CUDA input.\n");
        return AVERROR(EINVAL);
    }

    s->sw_fmt = in_frames_ctx->sw_format;
    switch (s->sw_fmt) {
    case AV_PIX_FMT_NV12:    kernel_name = "silo_sub_blend_nv12";    break;
    case AV_PIX_FMT_P010:    kernel_name = "silo_sub_blend_p010";    break;
    case AV_PIX_FMT_YUV420P: kernel_name = "silo_sub_blend_yuv420p"; break;
    default:
        av_log(ctx, AV_LOG_ERROR, "Unsupported CUDA sw format for silo_subtitles_cuda: %s\n",
               av_get_pix_fmt_name(s->sw_fmt));
        return AVERROR(ENOSYS);
    }

    s->width  = inlink->w;
    s->height = inlink->h;
    s->ntx    = (s->width  + SILO_SUB_TILE_SIZE - 1) >> SILO_SUB_TILE_SHIFT;
    s->nty    = (s->height + SILO_SUB_TILE_SIZE - 1) >> SILO_SUB_TILE_SHIFT;

    av_freep(&s->tile_counts);
    av_freep(&s->tile_write_pos);
    s->tile_counts    = av_calloc((size_t)s->ntx * (size_t)s->nty, sizeof(uint32_t));
    s->tile_write_pos = av_calloc((size_t)s->ntx * (size_t)s->nty, sizeof(uint32_t));
    if (!s->tile_counts || !s->tile_write_pos)
        return AVERROR(ENOMEM);

    /* Configure libass frame and storage dimensions */
    ass_set_frame_size(s->renderer, s->width, s->height);
    if (s->original_w && s->original_h) {
        ass_set_pixel_aspect(s->renderer,
                             ((double)s->width / (double)s->height) /
                             ((double)s->original_w / (double)s->original_h));
        ass_set_storage_size(s->renderer, s->original_w, s->original_h);
    } else {
        ass_set_storage_size(s->renderer, s->width, s->height);
    }
    if (s->shaping != -1)
        ass_set_shaper(s->renderer, s->shaping);

    av_buffer_unref(&s->hw_device_ctx);
    s->hw_device_ctx = av_buffer_ref(in_frames_ctx->device_ref);
    if (!s->hw_device_ctx)
        return AVERROR(ENOMEM);

    s->hwctx     = ((AVHWDeviceContext *)s->hw_device_ctx->data)->hwctx;
    s->cu_stream = s->hwctx->stream;
    cu           = s->hwctx->internal->cuda_dl;

    err = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
    if (err < 0)
        return err;

    if (!s->cu_module) {
        err = ff_cuda_load_module(ctx, s->hwctx, &s->cu_module,
                                  ff_silo_subtitles_ptx_data, ff_silo_subtitles_ptx_len);
        if (err < 0)
            goto fail_cu;
    }

    err = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func, s->cu_module, kernel_name));
    if (err < 0)
        goto fail_cu;

    for (int i = 0; i < SILO_SUB_RING_SLOTS; i++) {
        if (!s->slots[i].done_ev) {
            err = CHECK_CU(cu->cuEventCreate(&s->slots[i].done_ev, CU_EVENT_DISABLE_TIMING));
            if (err < 0)
                goto fail_cu;
        }
    }

    CHECK_CU(cu->cuCtxPopCurrent(&dummy));

    s->has_active_subs  = 0;
    s->last_colorspace  = AVCOL_SPC_UNSPECIFIED;
    s->last_color_range = AVCOL_RANGE_UNSPECIFIED;

    outlink->w = inlink->w;
    outlink->h = inlink->h;
    outlink->sample_aspect_ratio = inlink->sample_aspect_ratio;
    outlink->time_base = inlink->time_base;

    av_buffer_unref(&outl->hw_frames_ctx);
    outl->hw_frames_ctx = av_buffer_ref(inl->hw_frames_ctx);
    if (!outl->hw_frames_ctx)
        return AVERROR(ENOMEM);

    return 0;

fail_cu:
    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    return err;
}

static int ensure_slot_capacity(AVFilterContext *ctx, SiloSubRingSlot *slot, size_t needed)
{
    SiloSubtitlesCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    int err;

    if (needed <= slot->capacity)
        return 0;
    if (needed > SIZE_MAX / 2u)
        return AVERROR(ENOMEM);

    size_t new_cap = slot->capacity ? slot->capacity : (256u * 1024u);
    while (new_cap < needed) {
        if (new_cap > SIZE_MAX / 2u) {
            new_cap = needed;
            break;
        }
        new_cap *= 2u;
    }

    /* Caller already synchronized slot->done_ev */
    if (slot->d_buf) {
        CHECK_CU(cu->cuMemFree(slot->d_buf));
        slot->d_buf = 0;
    }
    if (slot->h_buf) {
        CHECK_CU(cu->cuMemFreeHost(slot->h_buf));
        slot->h_buf = NULL;
    }
    slot->capacity = 0;

    err = CHECK_CU(cu->cuMemHostAlloc((void **)&slot->h_buf, new_cap, 0));
    if (err < 0)
        return err;

    err = CHECK_CU(cu->cuMemAlloc(&slot->d_buf, new_cap));
    if (err < 0) {
        cu->cuMemFreeHost(slot->h_buf);
        slot->h_buf = NULL;
        return err;
    }

    slot->capacity = new_cap;
    return 0;
}

/*
 * Pack visible ASS_Image rects, 32x32 active tile bins, and alpha bitmaps into
 * the next ring slot's pinned host buffer and issue ONE async HtoD upload.
 * Assumes CUDA context is currently pushed.
 */
static int upload_ass_images(AVFilterContext *ctx, const AVFrame *frame, const ASS_Image *head)
{
    SiloSubtitlesCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    const int W = s->width;
    const int H = s->height;
    const int ntx = s->ntx;
    const int nty = s->nty;
    const int ntiles_total = ntx * nty;
    const int is_10bit = (s->sw_fmt == AV_PIX_FMT_P010);

    enum AVColorSpace csp = resolve_ass_colorspace(s->track->YCbCrMatrix, frame->colorspace);
    enum AVColorRange rng = resolve_ass_range(s->track->YCbCrMatrix, frame->color_range);

    /* Pass 1: count valid clipped rects, atlas bytes, and tile overlaps (overflow-checked) */
    uint32_t num_rects = 0;
    uint64_t atlas_bytes_u64 = 0;
    memset(s->tile_counts, 0, (size_t)ntiles_total * sizeof(uint32_t));

    for (const ASS_Image *img = head; img != NULL; img = img->next) {
        uint32_t opacity = 255u - (img->color & 0xFFu);
        if (img->w <= 0 || img->h <= 0 || opacity == 0)
            continue;

        int x0 = FFMAX(img->dst_x, 0);
        int y0 = FFMAX(img->dst_y, 0);
        int x1 = FFMIN(img->dst_x + img->w, W);
        int y1 = FFMIN(img->dst_y + img->h, H);
        if (x1 <= x0 || y1 <= y0)
            continue;

        if (num_rects >= SILO_SUB_MAX_RECTS) {
            av_log(ctx, AV_LOG_ERROR, "Subtitle rect count exceeds safety limit (%u)\n",
                   SILO_SUB_MAX_RECTS);
            return AVERROR(ENOMEM);
        }
        uint64_t area = (uint64_t)(x1 - x0) * (uint64_t)(y1 - y0);
        if (area > SILO_SUB_MAX_ATLAS_BYTES - atlas_bytes_u64) {
            av_log(ctx, AV_LOG_ERROR, "Subtitle alpha atlas exceeds safety limit (%u bytes)\n",
                   SILO_SUB_MAX_ATLAS_BYTES);
            return AVERROR(ENOMEM);
        }
        num_rects++;
        atlas_bytes_u64 += area;

        int tx0 = x0 >> SILO_SUB_TILE_SHIFT;
        int tx1 = (x1 - 1) >> SILO_SUB_TILE_SHIFT;
        int ty0 = y0 >> SILO_SUB_TILE_SHIFT;
        int ty1 = (y1 - 1) >> SILO_SUB_TILE_SHIFT;
        for (int ty = ty0; ty <= ty1; ty++) {
            uint32_t *row = s->tile_counts + ty * ntx;
            for (int tx = tx0; tx <= tx1; tx++)
                row[tx]++;
        }
    }

    if (num_rects == 0) {
        s->has_active_subs = 0;
        return 0;
    }

    size_t atlas_bytes = (size_t)atlas_bytes_u64;

    /* Count active tiles and total tile-rect index entries (overflow-checked) */
    uint32_t num_active_tiles = 0;
    uint64_t total_tile_ids_u64 = 0;
    for (int t = 0; t < ntiles_total; t++) {
        if (s->tile_counts[t] > 0) {
            num_active_tiles++;
            total_tile_ids_u64 += s->tile_counts[t];
            if (total_tile_ids_u64 > SILO_SUB_MAX_TILE_IDS) {
                av_log(ctx, AV_LOG_ERROR, "Subtitle tile index count exceeds safety limit (%u)\n",
                       SILO_SUB_MAX_TILE_IDS);
                return AVERROR(ENOMEM);
            }
        }
    }
    uint32_t total_tile_ids = (uint32_t)total_tile_ids_u64;

    /* Advance ring slot and wait if GPU is still reading it */
    int next_slot = (s->cur_slot + 1) % SILO_SUB_RING_SLOTS;
    SiloSubRingSlot *slot = &s->slots[next_slot];
    if (slot->ev_recorded) {
        int err = CHECK_CU(cu->cuEventSynchronize(slot->done_ev));
        if (err < 0)
            return err;
        slot->ev_recorded = 0;
    }

    /* Compute 16-byte-aligned packed layout in single staging buffer */
    size_t off_rects = 0;
    size_t off_tiles = SILO_SUB_ALIGN16(off_rects + (size_t)num_rects * sizeof(SiloSubRect));
    size_t off_ids   = SILO_SUB_ALIGN16(off_tiles + (size_t)num_active_tiles * sizeof(SiloSubTile));
    size_t off_atlas = SILO_SUB_ALIGN16(off_ids   + (size_t)total_tile_ids * sizeof(uint32_t));
    size_t total_bytes = SILO_SUB_ALIGN16(off_atlas + atlas_bytes);

    int err = ensure_slot_capacity(ctx, slot, total_bytes);
    if (err < 0)
        return err;

    SiloSubRect *h_rects = (SiloSubRect *)(slot->h_buf + off_rects);
    SiloSubTile *h_tiles = (SiloSubTile *)(slot->h_buf + off_tiles);
    uint32_t    *h_ids   = (uint32_t    *)(slot->h_buf + off_ids);
    uint8_t     *h_atlas = (uint8_t     *)(slot->h_buf + off_atlas);

    /* Build prefix sum & active tile table */
    uint32_t active_idx = 0;
    uint32_t id_cursor  = 0;
    for (int ty = 0; ty < nty; ty++) {
        for (int tx = 0; tx < ntx; tx++) {
            int t = ty * ntx + tx;
            uint32_t cnt = s->tile_counts[t];
            if (cnt > 0) {
                h_tiles[active_idx].tx    = (uint16_t)tx;
                h_tiles[active_idx].ty    = (uint16_t)ty;
                h_tiles[active_idx].start = id_cursor;
                h_tiles[active_idx].count = cnt;
                h_tiles[active_idx].pad   = 0;
                s->tile_write_pos[t]      = id_cursor;
                id_cursor += cnt;
                active_idx++;
            }
        }
    }

    /* Pass 2: pack rects, tightly packed alpha bitmaps, and tile rect IDs in ASS_Image order */
    uint32_t rect_idx = 0;
    uint32_t atlas_off = 0;
    for (const ASS_Image *img = head; img != NULL; img = img->next) {
        uint32_t opacity = 255u - (img->color & 0xFFu);
        if (img->w <= 0 || img->h <= 0 || opacity == 0)
            continue;

        int x0 = FFMAX(img->dst_x, 0);
        int y0 = FFMAX(img->dst_y, 0);
        int x1 = FFMIN(img->dst_x + img->w, W);
        int y1 = FFMIN(img->dst_y + img->h, H);
        if (x1 <= x0 || y1 <= y0)
            continue;

        int cw = x1 - x0;
        int ch = y1 - y0;
        int src_x = x0 - img->dst_x;
        int src_y = y0 - img->dst_y;

        SiloSubRect *r = &h_rects[rect_idx];
        r->dst_x        = x0;
        r->dst_y        = y0;
        r->w            = cw;
        r->h            = ch;
        r->atlas_offset = atlas_off;
        compute_subtitle_ycbcr(img->color, csp, rng, is_10bit,
                               &r->y_col, &r->cb_col, &r->cr_col);
        r->alpha_scale  = (float)opacity / (255.0f * 255.0f);

        /* Tightly pack cropped bitmap into pinned atlas */
        const uint8_t *src_row = img->bitmap + (size_t)src_y * img->stride + src_x;
        uint8_t *dst_row = h_atlas + atlas_off;
        if (cw == img->stride && src_x == 0) {
            memcpy(dst_row, src_row, (size_t)cw * (size_t)ch);
        } else {
            for (int row = 0; row < ch; row++) {
                memcpy(dst_row, src_row, (size_t)cw);
                dst_row += cw;
                src_row += img->stride;
            }
        }
        atlas_off += (uint32_t)((size_t)cw * (size_t)ch);

        int tx0 = x0 >> SILO_SUB_TILE_SHIFT;
        int tx1 = (x1 - 1) >> SILO_SUB_TILE_SHIFT;
        int ty0 = y0 >> SILO_SUB_TILE_SHIFT;
        int ty1 = (y1 - 1) >> SILO_SUB_TILE_SHIFT;
        for (int ty = ty0; ty <= ty1; ty++) {
            uint32_t *wpos = s->tile_write_pos + ty * ntx;
            for (int tx = tx0; tx <= tx1; tx++)
                h_ids[wpos[tx]++] = rect_idx;
        }
        rect_idx++;
    }

    /* Single async PCIe transfer from pinned host memory to GPU */
    err = CHECK_CU(cu->cuMemcpyHtoDAsync(slot->d_buf, slot->h_buf, total_bytes, s->cu_stream));
    if (err < 0)
        return err;

    slot->off_rects        = off_rects;
    slot->off_tiles        = off_tiles;
    slot->off_ids          = off_ids;
    slot->off_atlas        = off_atlas;
    slot->num_active_tiles = num_active_tiles;

    s->cur_slot         = next_slot;
    s->has_active_subs  = 1;
    s->last_colorspace  = frame->colorspace;
    s->last_color_range = frame->color_range;
    return 0;
}

static int copy_cuda_frame_async(AVFilterContext *ctx, AVFrame *dst, const AVFrame *src)
{
    SiloSubtitlesCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    int is_10bit = (s->sw_fmt == AV_PIX_FMT_P010);
    int bpp = is_10bit ? 2 : 1;
    int cw = (s->width  + 1) >> 1;
    int ch = (s->height + 1) >> 1;
    int err;

    /* Plane 0: Y */
    CUDA_MEMCPY2D cpy = {
        .srcMemoryType = CU_MEMORYTYPE_DEVICE,
        .dstMemoryType = CU_MEMORYTYPE_DEVICE,
        .srcDevice     = (CUdeviceptr)src->data[0],
        .dstDevice     = (CUdeviceptr)dst->data[0],
        .srcPitch      = src->linesize[0],
        .dstPitch      = dst->linesize[0],
        .WidthInBytes  = (size_t)s->width * bpp,
        .Height        = (size_t)s->height,
    };
    err = CHECK_CU(cu->cuMemcpy2DAsync(&cpy, s->cu_stream));
    if (err < 0)
        return err;

    if (s->sw_fmt == AV_PIX_FMT_YUV420P) {
        /* Plane 1: U, Plane 2: V */
        for (int p = 1; p <= 2; p++) {
            cpy.srcDevice    = (CUdeviceptr)src->data[p];
            cpy.dstDevice    = (CUdeviceptr)dst->data[p];
            cpy.srcPitch     = src->linesize[p];
            cpy.dstPitch     = dst->linesize[p];
            cpy.WidthInBytes = (size_t)cw;
            cpy.Height       = (size_t)ch;
            err = CHECK_CU(cu->cuMemcpy2DAsync(&cpy, s->cu_stream));
            if (err < 0)
                return err;
        }
    } else {
        /* Plane 1: interleaved UV (NV12 or P010) */
        cpy.srcDevice    = (CUdeviceptr)src->data[1];
        cpy.dstDevice    = (CUdeviceptr)dst->data[1];
        cpy.srcPitch     = src->linesize[1];
        cpy.dstPitch     = dst->linesize[1];
        cpy.WidthInBytes = (size_t)cw * 2u * (size_t)bpp;
        cpy.Height       = (size_t)ch;
        err = CHECK_CU(cu->cuMemcpy2DAsync(&cpy, s->cu_stream));
        if (err < 0)
            return err;
    }

    return 0;
}

static int silo_subtitles_cuda_filter_frame(AVFilterLink *inlink, AVFrame *in)
{
    AVFilterContext *ctx = inlink->dst;
    AVFilterLink *outlink = ctx->outputs[0];
    SiloSubtitlesCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    CUcontext dummy;
    AVFrame *target = in;
    int detect_change = 0;
    int err = 0;

    if (in->pts == AV_NOPTS_VALUE)
        return ff_filter_frame(outlink, in);

    int64_t ts_ms = (int64_t)(in->pts * av_q2d(inlink->time_base) * 1000.0);
    ASS_Image *img = ass_render_frame(s->renderer, s->track, ts_ms, &detect_change);

    /* Case 0: no subtitle visible -> zero GPU work, zero copy */
    if (!img) {
        s->has_active_subs = 0;
        return ff_filter_frame(outlink, in);
    }

    err = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
    if (err < 0) {
        av_frame_free(&in);
        return err;
    }

    /* Case 2: subtitle changed, first visible frame, or colorspace/range changed -> pack & upload once */
    if (detect_change != 0 || !s->has_active_subs ||
        in->colorspace != s->last_colorspace ||
        in->color_range != s->last_color_range) {
        err = upload_ass_images(ctx, in, img);
        if (err < 0)
            goto fail;
    }

    /* All rects clipped or fully transparent -> zero GPU composite work */
    if (!s->has_active_subs) {
        CHECK_CU(cu->cuCtxPopCurrent(&dummy));
        return ff_filter_frame(outlink, in);
    }

    /* In-place compositing when writable; async CoW otherwise */
    if (!av_frame_is_writable(in)) {
        AVFrame *out = ff_get_video_buffer(outlink, outlink->w, outlink->h);
        if (!out) {
            err = AVERROR(ENOMEM);
            goto fail;
        }
        err = av_frame_copy_props(out, in);
        if (err < 0) {
            av_frame_free(&out);
            goto fail;
        }
        err = copy_cuda_frame_async(ctx, out, in);
        if (err < 0) {
            av_frame_free(&out);
            goto fail;
        }
        av_frame_free(&in);
        target = out;
    }

    /* Launch active-tile CUDA compositing kernel (zero empty tiles) */
    {
        SiloSubRingSlot *slot = &s->slots[s->cur_slot];
        CUdeviceptr d_y     = (CUdeviceptr)target->data[0];
        CUdeviceptr d_u     = (CUdeviceptr)target->data[1];
        CUdeviceptr d_v     = (CUdeviceptr)target->data[2];
        int y_ls            = target->linesize[0];
        int u_ls            = target->linesize[1];
        int v_ls            = target->linesize[2];
        int fw              = s->width;
        int fh              = s->height;
        CUdeviceptr d_rects = slot->d_buf + slot->off_rects;
        CUdeviceptr d_tiles = slot->d_buf + slot->off_tiles;
        CUdeviceptr d_ids   = slot->d_buf + slot->off_ids;
        CUdeviceptr d_atlas = slot->d_buf + slot->off_atlas;

        if (s->sw_fmt == AV_PIX_FMT_YUV420P) {
            void *args[] = {
                &d_y, &y_ls, &d_u, &u_ls, &d_v, &v_ls,
                &fw, &fh, &d_rects, &d_tiles, &d_ids, &d_atlas
            };
            err = CHECK_CU(cu->cuLaunchKernel(s->cu_func,
                                              slot->num_active_tiles, 1, 1,
                                              16, 16, 1,
                                              0, s->cu_stream, args, NULL));
        } else {
            void *args[] = {
                &d_y, &y_ls, &d_u, &u_ls,
                &fw, &fh, &d_rects, &d_tiles, &d_ids, &d_atlas
            };
            err = CHECK_CU(cu->cuLaunchKernel(s->cu_func,
                                              slot->num_active_tiles, 1, 1,
                                              16, 16, 1,
                                              0, s->cu_stream, args, NULL));
        }
        if (err < 0)
            goto fail;

        err = CHECK_CU(cu->cuEventRecord(slot->done_ev, s->cu_stream));
        if (err < 0)
            goto fail;
        slot->ev_recorded = 1;
    }

    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    return ff_filter_frame(outlink, target);

fail:
    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    av_frame_free(&target);
    return err;
}

#define OFFSET(x) offsetof(SiloSubtitlesCUDAContext, x)
#define FLAGS (AV_OPT_FLAG_FILTERING_PARAM | AV_OPT_FLAG_VIDEO_PARAM)

static const AVOption silo_subtitles_cuda_options[] = {
    { "filename",      "Set subtitle file path (.ass, .ssa, .srt)", OFFSET(filename),    AV_OPT_TYPE_STRING,     { .str = NULL }, 0, 0, FLAGS },
    { "f",             "Set subtitle file path (.ass, .ssa, .srt)", OFFSET(filename),    AV_OPT_TYPE_STRING,     { .str = NULL }, 0, 0, FLAGS },
    { "fontsdir",      "Directory containing additional fonts",     OFFSET(fontsdir),    AV_OPT_TYPE_STRING,     { .str = NULL }, 0, 0, FLAGS },
    { "force_style",   "Force ASS subtitle style overrides",        OFFSET(force_style), AV_OPT_TYPE_STRING,     { .str = NULL }, 0, 0, FLAGS },
    { "original_size", "Original video size for font scaling",      OFFSET(original_w),  AV_OPT_TYPE_IMAGE_SIZE, { .str = NULL }, 0, 0, FLAGS },
    { "alpha",         "Enable processing of alpha channel",        OFFSET(alpha),       AV_OPT_TYPE_BOOL,       { .i64 = 0 },    0, 1, FLAGS },
    { "shaping",       "Set libass text shaping engine",            OFFSET(shaping),     AV_OPT_TYPE_INT,        { .i64 = ASS_SHAPING_COMPLEX }, -1, 1, FLAGS, .unit = "shaping" },
        { "auto",      NULL,              0, AV_OPT_TYPE_CONST, { .i64 = -1 },                  INT_MIN, INT_MAX, FLAGS, .unit = "shaping" },
        { "simple",    "Simple shaping",  0, AV_OPT_TYPE_CONST, { .i64 = ASS_SHAPING_SIMPLE },  INT_MIN, INT_MAX, FLAGS, .unit = "shaping" },
        { "complex",   "Complex shaping", 0, AV_OPT_TYPE_CONST, { .i64 = ASS_SHAPING_COMPLEX }, INT_MIN, INT_MAX, FLAGS, .unit = "shaping" },
    { NULL }
};

AVFILTER_DEFINE_CLASS(silo_subtitles_cuda);

static const AVFilterPad silo_subtitles_cuda_inputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .filter_frame = &silo_subtitles_cuda_filter_frame,
    },
};

static const AVFilterPad silo_subtitles_cuda_outputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = &silo_subtitles_cuda_config_output,
    },
};

const FFFilter ff_vf_silo_subtitles_cuda = {
    .p.name         = "silo_subtitles_cuda",
    .p.description  = NULL_IF_CONFIG_SMALL("Silo event-driven GPU subtitle burn-in for CUDA frames."),
    .priv_size      = sizeof(SiloSubtitlesCUDAContext),
    .p.priv_class   = &silo_subtitles_cuda_class,
    .init           = &silo_subtitles_cuda_init,
    .uninit         = &silo_subtitles_cuda_uninit,
    FILTER_INPUTS(silo_subtitles_cuda_inputs),
    FILTER_OUTPUTS(silo_subtitles_cuda_outputs),
    FILTER_SINGLE_PIXFMT(AV_PIX_FMT_CUDA),
    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
};
