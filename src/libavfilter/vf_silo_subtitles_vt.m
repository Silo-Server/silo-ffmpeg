/*
 * Silo event-driven libass dirty-rect GPU subtitle burn-in filter for
 * Apple Silicon VideoToolbox (IOSurface) NV12 / P010 frames.
 *
 * Fast paths:
 *   1. img == NULL (no visible subtitle): zero GPU work, pass AVFrame through.
 *   2. detect_change == 0: zero CPU rasterization, zero bitmap copy, zero
 *      re-binning; reuse cached MTLResourceStorageModeShared buffers and launch
 *      one Metal compute dispatch over only the touched 16x16 tiles.
 *   3. detect_change != 0: clip & pack visible ASS_Image alpha bitmaps into
 *      reusable unified-memory buffers, bin rects into active 16x16 tiles, and
 *      composite in-place (MTLReadWriteTextureTier2) or via hardware blit.
 *
 * Copyright (c) 2026 Silo Contributors
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <ass/ass.h>

#include "libavutil/avstring.h"
#include "libavutil/bprint.h"
#include "libavutil/hwcontext.h"
#include "libavutil/hwcontext_videotoolbox.h"
#include "libavutil/mem.h"
#include "libavutil/objc.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"

#include "avfilter.h"
#include "filters.h"
#include "formats.h"
#include "metal/utils.h"
#include "silo_srt.h"
#include "video.h"

extern char ff_vf_silo_subtitles_vt_metallib_data[];
extern unsigned int ff_vf_silo_subtitles_vt_metallib_len;

#define SILO_SUB_MAX_RECTS       (1u << 20)
#define SILO_SUB_MAX_TILE_IDS    (16u * 1024u * 1024u)
#define SILO_SUB_MAX_ATLAS_BYTES (256u * 1024u * 1024u)

/* libass color format is RRGGBBTT where TT is transparency (0=opaque, 255=transparent) */
#define SUB_AR(c) (((c) >> 24) & 0xFFu)
#define SUB_AG(c) (((c) >> 16) & 0xFFu)
#define SUB_AB(c) (((c) >>  8) & 0xFFu)
#define SUB_AA(c) ((0xFFu - ((c) & 0xFFu)) & 0xFFu)

typedef struct SiloSubRect {
    uint32_t dst_x;
    uint32_t dst_y;
    uint32_t w;
    uint32_t h;
    uint32_t alpha_offset;
    float    y;
    float    cb;
    float    cr;
    float    a_scale;
    uint32_t _pad;
} SiloSubRect;

typedef struct SiloSubTile {
    uint16_t tx;
    uint16_t ty;
    uint32_t list_offset;
    uint32_t list_count;
} SiloSubTile;

typedef struct SiloSubParams {
    uint32_t frame_w;
    uint32_t frame_h;
    uint32_t num_tiles;
    uint32_t _pad;
} SiloSubParams;

typedef struct SiloSubtitlesVTContext {
    const AVClass *class;

    /* Options */
    char *filename;
    char *fontsdir;
    char *force_style;
    int original_w, original_h;
    int alpha;

    /* libass state */
    ASS_Library  *ass_library;
    ASS_Renderer *ass_renderer;
    ASS_Track    *ass_track;

    /* Frame geometry & format */
    int frame_w, frame_h;
    int grid_w, grid_h;
    enum AVPixelFormat sw_fmt;

    /* Cached subtitle state across detect_change == 0 frames */
    int cached_valid;
    uint32_t cached_num_rects;
    uint32_t cached_num_tiles;
    enum AVColorSpace cached_colorspace;
    enum AVColorRange cached_color_range;

    /* CPU scratch arrays for tile binning */
    uint32_t *tile_counts;
    uint32_t *tile_cursors;
    int tile_grid_cap;

    /* Metal & CoreVideo state */
    int metal_initialized;
    int supports_rw_tier2;
    id<MTLDevice> mtl_device;
    id<MTLLibrary> mtl_library;
    id<MTLCommandQueue> mtl_queue;
    id<MTLComputePipelineState> pso_blend_rw;
    id<MTLComputePipelineState> pso_blend_ro;
    CVMetalTextureCacheRef texture_cache;
    CFDictionaryRef rw_tex_attrs;

    /* Reusable unified-memory Metal buffers (grow-only, zero per-frame allocs) */
    id<MTLBuffer> rect_buf;
    size_t rect_buf_cap;
    id<MTLBuffer> alpha_buf;
    size_t alpha_buf_cap;
    id<MTLBuffer> tile_buf;
    size_t tile_buf_cap;
    id<MTLBuffer> tile_idx_buf;
    size_t tile_idx_buf_cap;
} SiloSubtitlesVTContext;

static const int ass_libavfilter_log_level_map[] = {
    [0] = AV_LOG_FATAL,
    [1] = AV_LOG_ERROR,
    [2] = AV_LOG_WARNING,
    [3] = AV_LOG_WARNING,
    [4] = AV_LOG_INFO,
    [5] = AV_LOG_INFO,
    [6] = AV_LOG_VERBOSE,
    [7] = AV_LOG_DEBUG,
};

static void ass_log_cb(int ass_level, const char *fmt, va_list args, void *ctx)
{
    const int level = ass_level >= 0 && ass_level < FF_ARRAY_ELEMS(ass_libavfilter_log_level_map)
        ? ass_libavfilter_log_level_map[ass_level]
        : AV_LOG_DEBUG;
    av_vlog(ctx, level, fmt, args);
    av_log(ctx, level, "\n");
}

static int apply_force_style(AVFilterContext *avctx)
{
    SiloSubtitlesVTContext *ctx = avctx->priv;
    if (!ctx->force_style)
        return 0;

    char **list = NULL;
    char *temp = av_strdup(ctx->force_style);
    if (!temp)
        return AVERROR(ENOMEM);

    char *ptr = temp;
    int count = 0;
    while (ptr && *ptr) {
        char *comma = strchr(ptr, ',');
        if (comma)
            *comma = '\0';
        av_dynarray_add(&list, &count, ptr);
        if (!list) {
            av_free(temp);
            return AVERROR(ENOMEM);
        }
        ptr = comma ? comma + 1 : NULL;
    }
    av_dynarray_add(&list, &count, NULL);
    if (!list) {
        av_free(temp);
        return AVERROR(ENOMEM);
    }

    ass_set_style_overrides(ctx->ass_library, list);
    av_free(list);
    av_free(temp);
    return 0;
}

static int load_subtitle_file(AVFilterContext *avctx)
{
    SiloSubtitlesVTContext *ctx = avctx->priv;
    const char *path = ctx->filename;
    const char *ext = strrchr(path, '.');
    int is_ass_ext = ext && (!av_strcasecmp(ext, ".ass") || !av_strcasecmp(ext, ".ssa"));
    int is_srt_ext = ext && (!av_strcasecmp(ext, ".srt"));

    FILE *fp = fopen(path, "rb");
    if (!fp) {
        av_log(avctx, AV_LOG_ERROR, "Unable to open subtitle file '%s'\n", path);
        return AVERROR(ENOENT);
    }

    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return AVERROR(EIO);
    }
    long fsz = ftell(fp);
    if (fsz < 0 || fsz > 64L * 1024L * 1024L) {
        fclose(fp);
        av_log(avctx, AV_LOG_ERROR, "Invalid subtitle file size (%ld) for '%s'\n", fsz, path);
        return AVERROR(EINVAL);
    }
    rewind(fp);

    char *raw = av_malloc((size_t)fsz + 1);
    if (!raw) {
        fclose(fp);
        return AVERROR(ENOMEM);
    }
    size_t nread = fsz > 0 ? fread(raw, 1, (size_t)fsz, fp) : 0;
    fclose(fp);
    raw[nread] = '\0';

    int looks_ass = is_ass_ext ||
                    (!is_srt_ext && (strstr(raw, "[Script Info]") != NULL ||
                                     strstr(raw, "[Events]") != NULL));

    if (looks_ass) {
        ctx->ass_track = ass_read_memory(ctx->ass_library, raw, nread, NULL);
        av_free(raw);
    } else {
        char *ass_data = NULL;
        size_t ass_len = 0;
        int ret = silo_srt_to_ass(raw, nread, 384, 288, &ass_data, &ass_len);
        av_free(raw);
        if (ret < 0)
            return ret;
        ctx->ass_track = ass_read_memory(ctx->ass_library, ass_data, ass_len, NULL);
        av_free(ass_data);
    }

    if (!ctx->ass_track) {
        av_log(avctx, AV_LOG_ERROR, "Failed to parse subtitle track '%s'\n", path);
        return AVERROR(EINVAL);
    }

    if (ctx->force_style)
        ass_process_force_style(ctx->ass_track);

    return 0;
}

/* ---- Metal setup & shared buffer helpers ---- */

static int ensure_shared_buffer(id<MTLDevice> dev, id<MTLBuffer> *buf,
                                size_t *cap, size_t needed)
{
    if (*buf && *cap >= needed)
        return 0;
    if (needed > SIZE_MAX / 2u)
        return AVERROR(ENOMEM);

    size_t new_cap = *cap ? *cap : 4096;
    while (new_cap < needed) {
        if (new_cap > SIZE_MAX / 2u) {
            new_cap = needed;
            break;
        }
        new_cap <<= 1;
    }

    id<MTLBuffer> nb = [dev newBufferWithLength:new_cap options:MTLResourceStorageModeShared];
    if (!nb)
        return AVERROR(ENOMEM);

    ff_objc_release(buf);
    *buf = nb;
    *cap = new_cap;
    return 0;
}

static int init_metal(AVFilterContext *avctx)
{
    SiloSubtitlesVTContext *ctx = avctx->priv;
    NSError *ns_err = nil;
    dispatch_data_t lib_data = nil;
    id<MTLFunction> fn_rw = nil;
    id<MTLFunction> fn_ro = nil;
    CVReturn cv_ret;
    int err = 0;

    if (ctx->metal_initialized)
        return 0;

    ctx->mtl_device = MTLCreateSystemDefaultDevice();
    if (!ctx->mtl_device) {
        av_log(avctx, AV_LOG_ERROR, "Failed to create Metal device\n");
        return AVERROR_EXTERNAL;
    }

    /*
     * Metal Feature Set Tables exclude RG8Unorm / RG16Unorm / R16Unorm from
     * read_write texture access even on Tier 2 GPUs; always use separate
     * read-only source + blit + write-only destination (pso_blend_ro) for
     * strict Metal API spec compliance across NV12 and P010.
     */
    ctx->supports_rw_tier2 = 0;

    lib_data = dispatch_data_create(ff_vf_silo_subtitles_vt_metallib_data,
                                    ff_vf_silo_subtitles_vt_metallib_len,
                                    nil, nil);
    ctx->mtl_library = [ctx->mtl_device newLibraryWithData:lib_data error:&ns_err];
    dispatch_release(lib_data);
    lib_data = nil;
    if (!ctx->mtl_library || ns_err) {
        av_log(avctx, AV_LOG_ERROR, "Failed to load silo_subtitles_vt Metal library: %s\n",
               ns_err ? ns_err.description.UTF8String : "unknown");
        err = AVERROR_EXTERNAL;
        goto fail;
    }

    ctx->mtl_queue = [ctx->mtl_device newCommandQueue];
    if (!ctx->mtl_queue) {
        err = AVERROR_EXTERNAL;
        goto fail;
    }

    cv_ret = CVMetalTextureCacheCreate(NULL, NULL, ctx->mtl_device, NULL, &ctx->texture_cache);
    if (cv_ret != kCVReturnSuccess) {
        av_log(avctx, AV_LOG_ERROR, "Failed to create CVMetalTextureCache: %d\n", cv_ret);
        err = AVERROR_EXTERNAL;
        goto fail;
    }

    {
        NSUInteger usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        CFNumberRef num = CFNumberCreate(NULL, kCFNumberNSIntegerType, &usage);
        const void *keys[1] = { kCVMetalTextureUsage };
        const void *vals[1] = { num };
        ctx->rw_tex_attrs = CFDictionaryCreate(NULL, keys, vals, 1,
                                               &kCFTypeDictionaryKeyCallBacks,
                                               &kCFTypeDictionaryValueCallBacks);
        if (num)
            CFRelease(num);
    }

    if (ctx->supports_rw_tier2) {
        fn_rw = [ctx->mtl_library newFunctionWithName:@"silo_sub_blend_tiles_rw"];
        if (!fn_rw) {
            err = AVERROR_EXTERNAL;
            goto fail;
        }
        ctx->pso_blend_rw = [ctx->mtl_device newComputePipelineStateWithFunction:fn_rw error:&ns_err];
        [fn_rw release];
        fn_rw = nil;
        if (!ctx->pso_blend_rw || ns_err) {
            av_log(avctx, AV_LOG_ERROR, "Failed to build silo_sub_blend_tiles_rw PSO: %s\n",
                   ns_err ? ns_err.description.UTF8String : "unknown");
            err = AVERROR_EXTERNAL;
            goto fail;
        }
    }

    fn_ro = [ctx->mtl_library newFunctionWithName:@"silo_sub_blend_tiles_ro"];
    if (!fn_ro) {
        err = AVERROR_EXTERNAL;
        goto fail;
    }
    ctx->pso_blend_ro = [ctx->mtl_device newComputePipelineStateWithFunction:fn_ro error:&ns_err];
    [fn_ro release];
    fn_ro = nil;
    if (!ctx->pso_blend_ro || ns_err) {
        av_log(avctx, AV_LOG_ERROR, "Failed to build silo_sub_blend_tiles_ro PSO: %s\n",
               ns_err ? ns_err.description.UTF8String : "unknown");
        err = AVERROR_EXTERNAL;
        goto fail;
    }

    ctx->metal_initialized = 1;
    return 0;

fail:
    if (fn_rw) [fn_rw release];
    if (fn_ro) [fn_ro release];
    return err;
}

static av_cold int silo_subtitles_vt_init(AVFilterContext *avctx)
{
    SiloSubtitlesVTContext *ctx = avctx->priv;
    int ret;

    if (!ctx->filename || !ctx->filename[0]) {
        av_log(avctx, AV_LOG_ERROR, "No subtitle filename provided\n");
        return AVERROR(EINVAL);
    }

    ctx->ass_library = ass_library_init();
    if (!ctx->ass_library) {
        av_log(avctx, AV_LOG_ERROR, "Could not initialize libass library\n");
        return AVERROR(ENOMEM);
    }
    ass_set_message_cb(ctx->ass_library, ass_log_cb, avctx);
    if (ctx->fontsdir)
        ass_set_fonts_dir(ctx->ass_library, ctx->fontsdir);
    ass_set_extract_fonts(ctx->ass_library, 1);

    ret = apply_force_style(avctx);
    if (ret < 0)
        return ret;

    ctx->ass_renderer = ass_renderer_init(ctx->ass_library);
    if (!ctx->ass_renderer) {
        av_log(avctx, AV_LOG_ERROR, "Could not initialize libass renderer\n");
        return AVERROR(ENOMEM);
    }
    ass_set_fonts(ctx->ass_renderer, NULL, NULL, ASS_FONTPROVIDER_AUTODETECT, NULL, 1);

    ret = load_subtitle_file(avctx);
    if (ret < 0)
        return ret;

    ret = init_metal(avctx);
    if (ret < 0)
        return ret;

    return 0;
}

static av_cold void silo_subtitles_vt_uninit(AVFilterContext *avctx)
{
    SiloSubtitlesVTContext *ctx = avctx->priv;

    av_freep(&ctx->tile_counts);
    av_freep(&ctx->tile_cursors);

    ff_objc_release(&ctx->rect_buf);
    ff_objc_release(&ctx->alpha_buf);
    ff_objc_release(&ctx->tile_buf);
    ff_objc_release(&ctx->tile_idx_buf);
    ff_objc_release(&ctx->pso_blend_rw);
    ff_objc_release(&ctx->pso_blend_ro);
    ff_objc_release(&ctx->mtl_queue);
    ff_objc_release(&ctx->mtl_library);
    ff_objc_release(&ctx->mtl_device);

    if (ctx->texture_cache) {
        CVMetalTextureCacheFlush(ctx->texture_cache, 0);
        CFRelease(ctx->texture_cache);
        ctx->texture_cache = NULL;
    }
    if (ctx->rw_tex_attrs) {
        CFRelease(ctx->rw_tex_attrs);
        ctx->rw_tex_attrs = NULL;
    }

    if (ctx->ass_track) {
        ass_free_track(ctx->ass_track);
        ctx->ass_track = NULL;
    }
    if (ctx->ass_renderer) {
        ass_renderer_done(ctx->ass_renderer);
        ctx->ass_renderer = NULL;
    }
    if (ctx->ass_library) {
        ass_library_done(ctx->ass_library);
        ctx->ass_library = NULL;
    }
}

static int silo_subtitles_vt_config_input(AVFilterLink *inlink)
{
    AVFilterContext *avctx = inlink->dst;
    FilterLink *inl = ff_filter_link(inlink);
    SiloSubtitlesVTContext *ctx = avctx->priv;
    AVHWFramesContext *fc;

    if (!inl->hw_frames_ctx) {
        av_log(avctx, AV_LOG_ERROR, "silo_subtitles_vt requires VideoToolbox hardware frames\n");
        return AVERROR(EINVAL);
    }

    fc = (AVHWFramesContext *)inl->hw_frames_ctx->data;
    if (fc->sw_format != AV_PIX_FMT_NV12 && fc->sw_format != AV_PIX_FMT_P010) {
        av_log(avctx, AV_LOG_ERROR, "Unsupported VideoToolbox sw_format %s (expected nv12 or p010le)\n",
               av_get_pix_fmt_name(fc->sw_format));
        return AVERROR(ENOSYS);
    }

    ctx->sw_fmt  = fc->sw_format;
    ctx->frame_w = inlink->w;
    ctx->frame_h = inlink->h;
    ctx->grid_w  = (inlink->w + 15) >> 4;
    ctx->grid_h  = (inlink->h + 15) >> 4;

    int total_tiles = ctx->grid_w * ctx->grid_h;
    if (total_tiles > ctx->tile_grid_cap) {
        av_freep(&ctx->tile_counts);
        av_freep(&ctx->tile_cursors);
        ctx->tile_counts  = av_calloc((size_t)total_tiles, sizeof(uint32_t));
        ctx->tile_cursors = av_calloc((size_t)total_tiles, sizeof(uint32_t));
        if (!ctx->tile_counts || !ctx->tile_cursors)
            return AVERROR(ENOMEM);
        ctx->tile_grid_cap = total_tiles;
    }

    ass_set_frame_size(ctx->ass_renderer, inlink->w, inlink->h);
    if (ctx->original_w > 0 && ctx->original_h > 0) {
        ass_set_pixel_aspect(ctx->ass_renderer,
                             ((double)inlink->w / (double)inlink->h) /
                             ((double)ctx->original_w / (double)ctx->original_h));
        ass_set_storage_size(ctx->ass_renderer, ctx->original_w, ctx->original_h);
    } else {
        ass_set_storage_size(ctx->ass_renderer, inlink->w, inlink->h);
    }

    ctx->cached_valid = 0;
    return 0;
}

static int silo_subtitles_vt_config_output(AVFilterLink *outlink)
{
    AVFilterContext *avctx = outlink->src;
    AVFilterLink *inlink = avctx->inputs[0];
    FilterLink *inl = ff_filter_link(inlink);
    FilterLink *outl = ff_filter_link(outlink);

    outlink->w = inlink->w;
    outlink->h = inlink->h;
    outlink->sample_aspect_ratio = inlink->sample_aspect_ratio;
    outlink->time_base = inlink->time_base;

    av_buffer_unref(&outl->hw_frames_ctx);
    outl->hw_frames_ctx = av_buffer_ref(inl->hw_frames_ctx);
    if (!outl->hw_frames_ctx)
        return AVERROR(ENOMEM);

    return 0;
}

static void rgb_to_ycbcr_norm(uint8_t r8, uint8_t g8, uint8_t b8,
                              enum AVColorSpace spc, enum AVColorRange rng,
                              int is_p010,
                              float *oy, float *ocb, float *ocr)
{
    float r = (float)r8 * (1.0f / 255.0f);
    float g = (float)g8 * (1.0f / 255.0f);
    float b = (float)b8 * (1.0f / 255.0f);

    float kr, kb;
    switch (spc) {
    case AVCOL_SPC_BT2020_NCL:
    case AVCOL_SPC_BT2020_CL:
        kr = 0.2627f; kb = 0.0593f;
        break;
    case AVCOL_SPC_SMPTE170M:
    case AVCOL_SPC_BT470BG:
        kr = 0.2990f; kb = 0.1140f;
        break;
    case AVCOL_SPC_BT709:
    default:
        kr = 0.2126f; kb = 0.0722f;
        break;
    }
    float kg = 1.0f - kr - kb;

    float y  = kr * r + kg * g + kb * b;
    float cb = 0.5f * (b - y) / (1.0f - kb);
    float cr = 0.5f * (r - y) / (1.0f - kr);

    if (rng == AVCOL_RANGE_JPEG) {
        *oy  = av_clipf(y, 0.0f, 1.0f);
        *ocb = av_clipf(cb + 0.5f, 0.0f, 1.0f);
        *ocr = av_clipf(cr + 0.5f, 0.0f, 1.0f);
    } else {
        /* BT.709/BT.601 limited range: Y in [16..235]/255, Cb/Cr in [16..240]/255 */
        *oy  = av_clipf((16.0f  + 219.0f * y)  * (1.0f / 255.0f), 0.0f, 1.0f);
        *ocb = av_clipf((128.0f + 224.0f * cb) * (1.0f / 255.0f), 0.0f, 1.0f);
        *ocr = av_clipf((128.0f + 224.0f * cr) * (1.0f / 255.0f), 0.0f, 1.0f);
    }

    if (is_p010) {
        const float p010_scale = 65472.0f / 65535.0f;
        *oy  *= p010_scale;
        *ocb *= p010_scale;
        *ocr *= p010_scale;
    }
}

/*
 * Pack visible ASS_Image list into shared unified-memory Metal buffers and
 * bin rects into active 16x16 tiles. Only runs when detect_change != 0!
 */
static int rebuild_subtitle_gpu_data(AVFilterContext *avctx,
                                     SiloSubtitlesVTContext *ctx,
                                     const ASS_Image *img_list,
                                     enum AVColorSpace spc,
                                     enum AVColorRange rng)
{
    uint32_t num_rects = 0;
    uint64_t total_alpha_u64 = 0;
    const int fw = ctx->frame_w;
    const int fh = ctx->frame_h;
    const int gw = ctx->grid_w;
    const int gh = ctx->grid_h;
    const int is_p010 = (ctx->sw_fmt == AV_PIX_FMT_P010);

    /* Pass 1: count clipped visible rects and total tightly-packed alpha bytes (overflow-checked) */
    for (const ASS_Image *img = img_list; img; img = img->next) {
        if (img->w <= 0 || img->h <= 0 || SUB_AA(img->color) == 0)
            continue;
        int x0 = FFMAX(img->dst_x, 0);
        int y0 = FFMAX(img->dst_y, 0);
        int x1 = FFMIN(img->dst_x + img->w, fw);
        int y1 = FFMIN(img->dst_y + img->h, fh);
        if (x1 <= x0 || y1 <= y0)
            continue;
        if (num_rects >= SILO_SUB_MAX_RECTS) {
            av_log(avctx, AV_LOG_ERROR, "Subtitle rect count exceeds safety limit (%u)\n",
                   SILO_SUB_MAX_RECTS);
            return AVERROR(ENOMEM);
        }
        uint64_t area = (uint64_t)(x1 - x0) * (uint64_t)(y1 - y0);
        if (area > SILO_SUB_MAX_ATLAS_BYTES - total_alpha_u64) {
            av_log(avctx, AV_LOG_ERROR, "Subtitle alpha atlas exceeds safety limit (%u bytes)\n",
                   SILO_SUB_MAX_ATLAS_BYTES);
            return AVERROR(ENOMEM);
        }
        num_rects++;
        total_alpha_u64 += area;
    }

    size_t total_alpha = (size_t)total_alpha_u64;

    if (num_rects == 0 || total_alpha == 0) {
        ctx->cached_num_rects   = 0;
        ctx->cached_num_tiles   = 0;
        ctx->cached_colorspace  = spc;
        ctx->cached_color_range = rng;
        ctx->cached_valid       = 1;
        return 0;
    }

    int err;
    if ((err = ensure_shared_buffer(ctx->mtl_device, &ctx->rect_buf, &ctx->rect_buf_cap,
                                    (size_t)num_rects * sizeof(SiloSubRect))) < 0)
        return err;
    if ((err = ensure_shared_buffer(ctx->mtl_device, &ctx->alpha_buf, &ctx->alpha_buf_cap,
                                    total_alpha)) < 0)
        return err;

    SiloSubRect *rects = (SiloSubRect *)ctx->rect_buf.contents;
    uint8_t *alpha_dst = (uint8_t *)ctx->alpha_buf.contents;

    int min_tx = gw, max_tx = -1;
    int min_ty = gh, max_ty = -1;
    uint32_t ridx = 0;
    uint32_t aoff = 0;

    /* Pass 2: pack rects + tightly cropped bitmaps directly into GPU-shared memory */
    for (const ASS_Image *img = img_list; img; img = img->next) {
        uint32_t aa = SUB_AA(img->color);
        if (img->w <= 0 || img->h <= 0 || aa == 0)
            continue;

        int x0 = FFMAX(img->dst_x, 0);
        int y0 = FFMAX(img->dst_y, 0);
        int x1 = FFMIN(img->dst_x + img->w, fw);
        int y1 = FFMIN(img->dst_y + img->h, fh);
        if (x1 <= x0 || y1 <= y0)
            continue;

        int cw = x1 - x0;
        int ch = y1 - y0;
        int sx0 = x0 - img->dst_x;
        int sy0 = y0 - img->dst_y;

        SiloSubRect *r = &rects[ridx++];
        r->dst_x        = (uint32_t)x0;
        r->dst_y        = (uint32_t)y0;
        r->w            = (uint32_t)cw;
        r->h            = (uint32_t)ch;
        r->alpha_offset = aoff;
        rgb_to_ycbcr_norm(SUB_AR(img->color), SUB_AG(img->color), SUB_AB(img->color),
                          spc, rng, is_p010, &r->y, &r->cb, &r->cr);
        r->a_scale      = (float)aa * (1.0f / (255.0f * 255.0f));
        r->_pad         = 0;

        /* Copy cropped rows tightly */
        const uint8_t *src = img->bitmap + (size_t)sy0 * (size_t)img->stride + sx0;
        uint8_t *dst = alpha_dst + aoff;
        if (sx0 == 0 && cw == img->stride) {
            memcpy(dst, src, (size_t)cw * (size_t)ch);
        } else {
            for (int row = 0; row < ch; row++) {
                memcpy(dst + (size_t)row * (size_t)cw,
                       src + (size_t)row * (size_t)img->stride,
                       (size_t)cw);
            }
        }
        aoff += (uint32_t)((size_t)cw * (size_t)ch);

        int tx0 = x0 >> 4;
        int ty0 = y0 >> 4;
        int tx1 = (x1 - 1) >> 4;
        int ty1 = (y1 - 1) >> 4;
        if (tx0 < min_tx) min_tx = tx0;
        if (ty0 < min_ty) min_ty = ty0;
        if (tx1 > max_tx) max_tx = tx1;
        if (ty1 > max_ty) max_ty = ty1;
    }

    /* Zero tile counts ONLY over the touched union bounding box */
    for (int ty = min_ty; ty <= max_ty; ty++) {
        memset(&ctx->tile_counts[ty * gw + min_tx], 0,
               (size_t)(max_tx - min_tx + 1) * sizeof(uint32_t));
    }

    /* Count rect refs per tile */
    for (uint32_t i = 0; i < ridx; i++) {
        int tx0 = (int)(rects[i].dst_x >> 4);
        int ty0 = (int)(rects[i].dst_y >> 4);
        int tx1 = (int)((rects[i].dst_x + rects[i].w - 1u) >> 4);
        int ty1 = (int)((rects[i].dst_y + rects[i].h - 1u) >> 4);
        for (int ty = ty0; ty <= ty1; ty++) {
            uint32_t *row_cnt = &ctx->tile_counts[ty * gw];
            for (int tx = tx0; tx <= tx1; tx++)
                row_cnt[tx]++;
        }
    }

    /* Count active tiles and total rect-tile pairs (overflow-checked) */
    uint32_t num_tiles = 0;
    uint64_t total_refs_u64 = 0;
    for (int ty = min_ty; ty <= max_ty; ty++) {
        const uint32_t *row_cnt = &ctx->tile_counts[ty * gw];
        for (int tx = min_tx; tx <= max_tx; tx++) {
            if (row_cnt[tx] > 0) {
                num_tiles++;
                total_refs_u64 += row_cnt[tx];
                if (total_refs_u64 > SILO_SUB_MAX_TILE_IDS) {
                    av_log(avctx, AV_LOG_ERROR, "Subtitle tile index count exceeds safety limit (%u)\n",
                           SILO_SUB_MAX_TILE_IDS);
                    return AVERROR(ENOMEM);
                }
            }
        }
    }
    uint32_t total_refs = (uint32_t)total_refs_u64;

    if ((err = ensure_shared_buffer(ctx->mtl_device, &ctx->tile_buf, &ctx->tile_buf_cap,
                                    (size_t)num_tiles * sizeof(SiloSubTile))) < 0)
        return err;
    if ((err = ensure_shared_buffer(ctx->mtl_device, &ctx->tile_idx_buf, &ctx->tile_idx_buf_cap,
                                    (size_t)total_refs * sizeof(uint32_t))) < 0)
        return err;

    SiloSubTile *tiles = (SiloSubTile *)ctx->tile_buf.contents;
    uint32_t *tile_indices = (uint32_t *)ctx->tile_idx_buf.contents;

    /* Prefix sum into active tile list */
    uint32_t tidx = 0;
    uint32_t offset = 0;
    for (int ty = min_ty; ty <= max_ty; ty++) {
        for (int tx = min_tx; tx <= max_tx; tx++) {
            uint32_t cnt = ctx->tile_counts[ty * gw + tx];
            if (cnt > 0) {
                tiles[tidx].tx          = (uint16_t)tx;
                tiles[tidx].ty          = (uint16_t)ty;
                tiles[tidx].list_offset = offset;
                tiles[tidx].list_count  = cnt;
                ctx->tile_cursors[ty * gw + tx] = offset;
                offset += cnt;
                tidx++;
            }
        }
    }

    /* Scatter rect indices into each tile in exact libass paint order */
    for (uint32_t i = 0; i < ridx; i++) {
        int tx0 = (int)(rects[i].dst_x >> 4);
        int ty0 = (int)(rects[i].dst_y >> 4);
        int tx1 = (int)((rects[i].dst_x + rects[i].w - 1u) >> 4);
        int ty1 = (int)((rects[i].dst_y + rects[i].h - 1u) >> 4);
        for (int ty = ty0; ty <= ty1; ty++) {
            uint32_t *row_cur = &ctx->tile_cursors[ty * gw];
            for (int tx = tx0; tx <= tx1; tx++) {
                tile_indices[row_cur[tx]++] = i;
            }
        }
    }

    ctx->cached_num_rects   = ridx;
    ctx->cached_num_tiles   = num_tiles;
    ctx->cached_colorspace  = spc;
    ctx->cached_color_range = rng;
    ctx->cached_valid       = 1;
    return 0;
}

static CVMetalTextureRef wrap_plane(AVFilterContext *avctx,
                                    CVMetalTextureCacheRef cache,
                                    CVPixelBufferRef pb,
                                    int plane,
                                    MTLPixelFormat fmt,
                                    CFDictionaryRef attrs)
{
    CVMetalTextureRef tex = NULL;
    size_t w = CVPixelBufferGetWidthOfPlane(pb, plane);
    size_t h = CVPixelBufferGetHeightOfPlane(pb, plane);
    CVReturn ret = CVMetalTextureCacheCreateTextureFromImage(
        NULL, cache, pb, attrs, fmt, w, h, plane, &tex);
    if (ret != kCVReturnSuccess) {
        av_log(avctx, AV_LOG_ERROR, "CVMetalTextureCacheCreateTextureFromImage failed (plane %d): %d\n",
               plane, ret);
        return NULL;
    }
    return tex;
}

static int silo_subtitles_vt_filter_frame(AVFilterLink *inlink, AVFrame *in)
{
    AVFilterContext *avctx = inlink->dst;
    AVFilterLink *outlink = avctx->outputs[0];
    SiloSubtitlesVTContext *ctx = avctx->priv;
    int detect_change = 0;
    int64_t ts_ms = (in->pts != AV_NOPTS_VALUE)
        ? (int64_t)(in->pts * av_q2d(inlink->time_base) * 1000.0)
        : 0;

    ASS_Image *img = ass_render_frame(ctx->ass_renderer, ctx->ass_track, ts_ms, &detect_change);

    /* Fast Path 1: no subtitle visible on this frame -> ZERO GPU work! */
    if (!img) {
        ctx->cached_num_rects = 0;
        ctx->cached_num_tiles = 0;
        ctx->cached_valid     = 1;
        return ff_filter_frame(outlink, in);
    }

    /* Fast Path 2 vs Changed Path */
    int cs_changed = !ctx->cached_valid ||
                     (in->colorspace  != ctx->cached_colorspace) ||
                     (in->color_range != ctx->cached_color_range);
    if (detect_change != 0 || cs_changed) {
        int ret = rebuild_subtitle_gpu_data(avctx, ctx, img, in->colorspace, in->color_range);
        if (ret < 0) {
            av_frame_free(&in);
            return ret;
        }
    }

    /* All images were transparent or outside frame bounds */
    if (ctx->cached_num_tiles == 0)
        return ff_filter_frame(outlink, in);

    int in_place = ctx->supports_rw_tier2 && av_frame_is_writable(in);
    AVFrame *out = in_place ? in : ff_get_video_buffer(outlink, outlink->w, outlink->h);
    if (!out) {
        av_frame_free(&in);
        return AVERROR(ENOMEM);
    }

    int err = 0;
    CVMetalTextureRef in_y_cv = NULL, in_uv_cv = NULL;
    CVMetalTextureRef out_y_cv = NULL, out_uv_cv = NULL;

    if (!in_place) {
        err = av_frame_copy_props(out, in);
        if (err < 0)
            goto fail;
        CVBufferPropagateAttachments((CVPixelBufferRef)in->data[3],
                                     (CVPixelBufferRef)out->data[3]);
    }

    {
        MTLPixelFormat y_fmt  = (ctx->sw_fmt == AV_PIX_FMT_P010) ? MTLPixelFormatR16Unorm  : MTLPixelFormatR8Unorm;
        MTLPixelFormat uv_fmt = (ctx->sw_fmt == AV_PIX_FMT_P010) ? MTLPixelFormatRG16Unorm : MTLPixelFormatRG8Unorm;

        CVPixelBufferRef in_pb  = (CVPixelBufferRef)in->data[3];
        CVPixelBufferRef out_pb = (CVPixelBufferRef)out->data[3];

        out_y_cv  = wrap_plane(avctx, ctx->texture_cache, out_pb, 0, y_fmt,  ctx->rw_tex_attrs);
        out_uv_cv = wrap_plane(avctx, ctx->texture_cache, out_pb, 1, uv_fmt, ctx->rw_tex_attrs);
        if (!out_y_cv || !out_uv_cv) {
            err = AVERROR_EXTERNAL;
            goto fail;
        }

        if (!in_place) {
            in_y_cv  = wrap_plane(avctx, ctx->texture_cache, in_pb, 0, y_fmt,  NULL);
            in_uv_cv = wrap_plane(avctx, ctx->texture_cache, in_pb, 1, uv_fmt, NULL);
            if (!in_y_cv || !in_uv_cv) {
                err = AVERROR_EXTERNAL;
                goto fail;
            }
        }

        id<MTLTexture> out_y_tex  = CVMetalTextureGetTexture(out_y_cv);
        id<MTLTexture> out_uv_tex = CVMetalTextureGetTexture(out_uv_cv);
        id<MTLTexture> in_y_tex   = in_place ? nil : CVMetalTextureGetTexture(in_y_cv);
        id<MTLTexture> in_uv_tex  = in_place ? nil : CVMetalTextureGetTexture(in_uv_cv);

        SiloSubParams p = {
            .frame_w   = (uint32_t)ctx->frame_w,
            .frame_h   = (uint32_t)ctx->frame_h,
            .num_tiles = ctx->cached_num_tiles,
            ._pad      = 0,
        };

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx->mtl_queue commandBufferWithUnretainedReferences];
            if (!cmd) {
                err = AVERROR_EXTERNAL;
                goto fail;
            }

            if (!in_place) {
                id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
                [blit copyFromTexture:in_y_tex  toTexture:out_y_tex];
                [blit copyFromTexture:in_uv_tex toTexture:out_uv_tex];
                [blit endEncoding];
            }

            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (ctx->supports_rw_tier2) {
                [enc setComputePipelineState:ctx->pso_blend_rw];
                [enc setTexture:out_y_tex  atIndex:0];
                [enc setTexture:out_uv_tex atIndex:1];
            } else {
                [enc setComputePipelineState:ctx->pso_blend_ro];
                [enc setTexture:in_y_tex   atIndex:0];
                [enc setTexture:in_uv_tex  atIndex:1];
                [enc setTexture:out_y_tex  atIndex:2];
                [enc setTexture:out_uv_tex atIndex:3];
            }

            [enc setBuffer:ctx->rect_buf     offset:0 atIndex:0];
            [enc setBuffer:ctx->alpha_buf    offset:0 atIndex:1];
            [enc setBuffer:ctx->tile_buf     offset:0 atIndex:2];
            [enc setBuffer:ctx->tile_idx_buf offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];

            MTLSize groups = MTLSizeMake(ctx->cached_num_tiles, 1, 1);
            MTLSize tg     = MTLSizeMake(8, 8, 1);
            [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
            [enc endEncoding];

            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) {
                av_log(avctx, AV_LOG_ERROR, "silo_subtitles_vt Metal command buffer failed: %s\n",
                       cmd.error ? cmd.error.description.UTF8String : "unknown");
                err = AVERROR_EXTERNAL;
                goto fail;
            }
        }
    }

    if (in_y_cv)   CFRelease(in_y_cv);
    if (in_uv_cv)  CFRelease(in_uv_cv);
    if (out_y_cv)  CFRelease(out_y_cv);
    if (out_uv_cv) CFRelease(out_uv_cv);
    if (!in_place)
        av_frame_free(&in);

    return ff_filter_frame(outlink, out);

fail:
    if (in_y_cv)   CFRelease(in_y_cv);
    if (in_uv_cv)  CFRelease(in_uv_cv);
    if (out_y_cv)  CFRelease(out_y_cv);
    if (out_uv_cv) CFRelease(out_uv_cv);
    if (!in_place)
        av_frame_free(&out);
    av_frame_free(&in);
    return err;
}

#define OFFSET(x) offsetof(SiloSubtitlesVTContext, x)
#define FLAGS (AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_FILTERING_PARAM)

static const AVOption silo_subtitles_vt_options[] = {
    { "filename",      "Set subtitle file path (.ass, .ssa, .srt)", OFFSET(filename),    AV_OPT_TYPE_STRING,     { .str = NULL }, 0, 0, FLAGS },
    { "f",             "Set subtitle file path (.ass, .ssa, .srt)", OFFSET(filename),    AV_OPT_TYPE_STRING,     { .str = NULL }, 0, 0, FLAGS },
    { "original_size", "Set original video size",                   OFFSET(original_w),  AV_OPT_TYPE_IMAGE_SIZE, { .str = NULL }, 0, 0, FLAGS },
    { "fontsdir",      "Set directory containing additional fonts", OFFSET(fontsdir),    AV_OPT_TYPE_STRING,     { .str = NULL }, 0, 0, FLAGS },
    { "force_style",   "Force subtitle style overrides",            OFFSET(force_style), AV_OPT_TYPE_STRING,     { .str = NULL }, 0, 0, FLAGS },
    { "alpha",         "Process alpha (reserved)",                  OFFSET(alpha),       AV_OPT_TYPE_BOOL,       { .i64 = 0 },    0, 1, FLAGS },
    { NULL }
};

AVFILTER_DEFINE_CLASS(silo_subtitles_vt);

static const AVFilterPad silo_subtitles_vt_inputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = silo_subtitles_vt_config_input,
        .filter_frame = silo_subtitles_vt_filter_frame,
    },
};

static const AVFilterPad silo_subtitles_vt_outputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = silo_subtitles_vt_config_output,
    },
};

const FFFilter ff_vf_silo_subtitles_vt = {
    .p.name         = "silo_subtitles_vt",
    .p.description  = NULL_IF_CONFIG_SMALL("Silo zero-copy event-driven Metal dirty-rect libass subtitle burn-in for VideoToolbox."),
    .priv_size      = sizeof(SiloSubtitlesVTContext),
    .p.priv_class   = &silo_subtitles_vt_class,
    .init           = silo_subtitles_vt_init,
    .uninit         = silo_subtitles_vt_uninit,
    FILTER_SINGLE_PIXFMT(AV_PIX_FMT_VIDEOTOOLBOX),
    FILTER_INPUTS(silo_subtitles_vt_inputs),
    FILTER_OUTPUTS(silo_subtitles_vt_outputs),
    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
    .p.flags        = AVFILTER_FLAG_HWDEVICE,
};
