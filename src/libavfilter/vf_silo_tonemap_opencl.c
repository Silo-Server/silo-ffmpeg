/*
 * Silo high-speed GPU 3D-LUT OpenCL HDR-to-SDR tone mapping filter
 * with optional fused downscale (w/h) and 16-slot LRU 3D-LUT cache.
 *
 * Uses portable OpenCL 1.2 staging buffer -> clEnqueueCopyBufferToImage
 * (no cl_khr_3d_image_writes or cl_khr_fp16 dependency) for universal
 * Intel Arc / QSV / VAAPI, AMD, and NVIDIA compatibility.
 *
 * Copyright (c) 2026 Silo Contributors
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define CL_USE_DEPRECATED_OPENCL_1_2_APIS

#include "libavutil/common.h"
#include "libavutil/imgutils.h"
#include "libavutil/mathematics.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"

#include "avfilter.h"
#include "filters.h"
#include "formats.h"
#include "opencl.h"
#include "video.h"

#include "silo_color.h"
#include "silo_ff_common.h"

extern const char *ff_source_silo_tonemap_cl;

#define SILO_OCL_LUT_CACHE_SIZE 16

static const enum AVPixelFormat supported_in_formats[] = {
    AV_PIX_FMT_P010,
    AV_PIX_FMT_P012,
    AV_PIX_FMT_P016,
    AV_PIX_FMT_NV12,
    AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_YUV420P16,
};

static const enum AVPixelFormat supported_out_formats[] = {
    AV_PIX_FMT_NV12,
    AV_PIX_FMT_YUV420P,
};

typedef struct SiloOCLLutEntry {
    uint64_t hash;
    uint64_t last_used;
    cl_mem   image3d;
    int      lut_size;
} SiloOCLLutEntry;

typedef struct SiloTonemapOpenCLContext {
    OpenCLFilterContext ocf;

    SiloTonemapOptions opt;
    enum AVPixelFormat format;

    enum AVPixelFormat in_fmt;
    enum AVPixelFormat out_fmt;
    const AVPixFmtDescriptor *in_desc;
    const AVPixFmtDescriptor *out_desc;
    int in_planes;
    int out_planes;
    int in_w, in_h;
    int out_w, out_h;
    int is_scaled;
    int lut_size;
    float norm_scale;

    SiloColorState    color_state;
    SiloColorResolved resolved_staging;
    int               last_desc_valid;
    SiloFrameColorDesc last_desc;
    SiloColorResolved  last_resolved;

    int              initialised;
    cl_command_queue command_queue;
    cl_kernel        kernel_lut_gen;
    cl_kernel        kernel_apply;
    cl_mem           params_buf;
    cl_mem           lut_staging_buf;

    SiloOCLLutEntry  lut_cache[SILO_OCL_LUT_CACHE_SIZE];
    uint64_t         lru_counter;
} SiloTonemapOpenCLContext;

static int format_in_list(enum AVPixelFormat fmt,
                          const enum AVPixelFormat *list, int nb)
{
    for (int i = 0; i < nb; i++)
        if (list[i] == fmt)
            return 1;
    return 0;
}

static int resolve_lut_size(const SiloTonemapOptions *opt)
{
    if (opt->lut_size >= 17 && opt->lut_size <= 65)
        return opt->lut_size;
    if (opt->quality == SILO_QUALITY_FAST)
        return 49;
    return 65;
}

static av_cold int silo_tonemap_opencl_init(AVFilterContext *avctx)
{
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    int err = silo_ff_validate_options(avctx, &ctx->opt);
    if (err < 0)
        return err;
    err = ff_opencl_filter_init(avctx);
    if (err < 0)
        return err;
    silo_color_state_init(&ctx->color_state);
    return 0;
}

static void silo_tonemap_opencl_release_cl(AVFilterContext *avctx)
{
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    cl_int cle;

    for (int i = 0; i < SILO_OCL_LUT_CACHE_SIZE; i++) {
        CL_RELEASE_MEMORY(ctx->lut_cache[i].image3d);
        ctx->lut_cache[i].image3d = NULL;
        ctx->lut_cache[i].hash = 0;
        ctx->lut_cache[i].last_used = 0;
        ctx->lut_cache[i].lut_size = 0;
    }

    CL_RELEASE_MEMORY(ctx->lut_staging_buf);
    ctx->lut_staging_buf = NULL;

    CL_RELEASE_MEMORY(ctx->params_buf);
    ctx->params_buf = NULL;

    CL_RELEASE_KERNEL(ctx->kernel_lut_gen);
    ctx->kernel_lut_gen = NULL;

    CL_RELEASE_KERNEL(ctx->kernel_apply);
    ctx->kernel_apply = NULL;

    if (ctx->command_queue) {
        cle = clReleaseCommandQueue(ctx->command_queue);
        if (cle != CL_SUCCESS)
            av_log(avctx, AV_LOG_ERROR, "Failed to release OpenCL command queue: %d.\n", cle);
        ctx->command_queue = NULL;
    }

    ctx->initialised = 0;
}

static av_cold void silo_tonemap_opencl_uninit(AVFilterContext *avctx)
{
    silo_tonemap_opencl_release_cl(avctx);
    ff_opencl_filter_uninit(avctx);
}

static int silo_tonemap_opencl_init_cl(AVFilterContext *avctx)
{
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    const char *src = ff_source_silo_tonemap_cl;
    const char *apply_name;
    size_t staging_bytes;
    cl_int cle;
    int err;

    err = ff_opencl_filter_load_program(avctx, &src, 1);
    if (err < 0)
        return err;

    ctx->command_queue = clCreateCommandQueue(ctx->ocf.hwctx->context,
                                              ctx->ocf.hwctx->device_id,
                                              0, &cle);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create OpenCL command queue: %d.\n", cle);

    ctx->kernel_lut_gen = clCreateKernel(ctx->ocf.program, "silo_lut_gen_cl", &cle);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create silo_lut_gen_cl kernel: %d.\n", cle);

    if (!ctx->is_scaled) {
        if (ctx->in_planes == 2 && ctx->out_planes == 2)
            apply_name = "silo_apply_1to1_sp_to_sp";
        else if (ctx->in_planes == 3 && ctx->out_planes == 2)
            apply_name = "silo_apply_1to1_p_to_sp";
        else if (ctx->in_planes == 2 && ctx->out_planes == 3)
            apply_name = "silo_apply_1to1_sp_to_p";
        else
            apply_name = "silo_apply_1to1_p_to_p";
    } else {
        if (ctx->in_planes == 2 && ctx->out_planes == 2)
            apply_name = "silo_apply_scale_sp_to_sp";
        else if (ctx->in_planes == 3 && ctx->out_planes == 2)
            apply_name = "silo_apply_scale_p_to_sp";
        else if (ctx->in_planes == 2 && ctx->out_planes == 3)
            apply_name = "silo_apply_scale_sp_to_p";
        else
            apply_name = "silo_apply_scale_p_to_p";
    }

    ctx->kernel_apply = clCreateKernel(ctx->ocf.program, apply_name, &cle);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create %s kernel: %d.\n", apply_name, cle);

    ctx->params_buf = clCreateBuffer(ctx->ocf.hwctx->context,
                                     CL_MEM_READ_ONLY,
                                     sizeof(SiloColorResolved),
                                     NULL, &cle);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to allocate OpenCL params buffer: %d.\n", cle);

    staging_bytes = (size_t)ctx->lut_size * (size_t)ctx->lut_size * (size_t)ctx->lut_size *
                    4 * sizeof(cl_ushort);
    ctx->lut_staging_buf = clCreateBuffer(ctx->ocf.hwctx->context,
                                          CL_MEM_READ_WRITE | CL_MEM_HOST_NO_ACCESS,
                                          staging_bytes, NULL, &cle);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to allocate OpenCL LUT staging buffer (%zu bytes): %d.\n",
                     staging_bytes, cle);

    ctx->initialised = 1;
    return 0;

fail:
    silo_tonemap_opencl_release_cl(avctx);
    return err;
}

static int silo_tonemap_opencl_config_output(AVFilterLink *outlink)
{
    AVFilterContext *avctx = outlink->src;
    AVFilterLink *inlink = avctx->inputs[0];
    FilterLink *inl = ff_filter_link(inlink);
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    AVHWFramesContext *in_frames_ctx;
    enum AVPixelFormat in_fmt, out_fmt;
    const AVPixFmtDescriptor *in_desc, *out_desc;
    int depth, shift, total_bits;
    int ret;

    if (!inl->hw_frames_ctx) {
        av_log(avctx, AV_LOG_ERROR, "silo_tonemap_opencl requires an OpenCL hardware frames context.\n");
        return AVERROR(EINVAL);
    }

    in_frames_ctx = (AVHWFramesContext *)inl->hw_frames_ctx->data;
    in_fmt = in_frames_ctx->sw_format;
    out_fmt = (ctx->format == AV_PIX_FMT_NONE) ? AV_PIX_FMT_NV12 : ctx->format;

    if (!format_in_list(in_fmt, supported_in_formats, FF_ARRAY_ELEMS(supported_in_formats))) {
        av_log(avctx, AV_LOG_ERROR, "Unsupported OpenCL input format: %s\n",
               av_get_pix_fmt_name(in_fmt));
        return AVERROR(ENOSYS);
    }
    if (!format_in_list(out_fmt, supported_out_formats, FF_ARRAY_ELEMS(supported_out_formats))) {
        av_log(avctx, AV_LOG_ERROR, "Unsupported OpenCL output format: %s\n",
               av_get_pix_fmt_name(out_fmt));
        return AVERROR(ENOSYS);
    }

    in_desc = av_pix_fmt_desc_get(in_fmt);
    out_desc = av_pix_fmt_desc_get(out_fmt);
    if (!in_desc || !out_desc)
        return AVERROR(EINVAL);

    ctx->in_fmt     = in_fmt;
    ctx->out_fmt    = out_fmt;
    ctx->in_desc    = in_desc;
    ctx->out_desc   = out_desc;
    ctx->in_planes  = av_pix_fmt_count_planes(in_fmt);
    ctx->out_planes = av_pix_fmt_count_planes(out_fmt);
    ctx->in_w       = inlink->w;
    ctx->in_h       = inlink->h;
    ctx->lut_size   = resolve_lut_size(&ctx->opt);

    /*
     * Compute P010/P012 CL_UNORM_INT16 rescaling factor:
     * For P010, samples are stored as (v10 << 6), read by CL_UNORM_INT16 as
     * (v10 * 64) / 65535.0, while silo_color expects v10 / 1023.0.
     * Ratio = 65535.0 / 65472.0.
     */
    depth = in_desc->comp[0].depth;
    shift = in_desc->comp[0].shift;
    total_bits = depth + shift;
    ctx->norm_scale = (float)((double)((1ULL << total_bits) - 1ULL) /
                              (double)(((1ULL << depth) - 1ULL) << shift));

    ret = silo_ff_resolve_scale_dims(inlink->w, inlink->h,
                                     ctx->opt.out_w, ctx->opt.out_h,
                                     &ctx->out_w, &ctx->out_h);
    if (ret < 0) {
        av_log(avctx, AV_LOG_ERROR, "Invalid scale dimensions w=%d h=%d for input %dx%d\n",
               ctx->opt.out_w, ctx->opt.out_h, inlink->w, inlink->h);
        return ret;
    }
    ctx->is_scaled = (ctx->out_w != ctx->in_w || ctx->out_h != ctx->in_h);
    ctx->last_desc_valid = 0;

    ctx->ocf.output_format = out_fmt;
    ctx->ocf.output_width  = ctx->out_w;
    ctx->ocf.output_height = ctx->out_h;

    ret = ff_opencl_filter_config_output(outlink);
    if (ret < 0)
        return ret;

    if (ctx->is_scaled && inlink->sample_aspect_ratio.num) {
        av_reduce(&outlink->sample_aspect_ratio.num,
                  &outlink->sample_aspect_ratio.den,
                  (int64_t)inlink->sample_aspect_ratio.num * ctx->in_w * ctx->out_h,
                  (int64_t)inlink->sample_aspect_ratio.den * ctx->out_w * ctx->in_h,
                  INT_MAX);
    } else {
        outlink->sample_aspect_ratio = inlink->sample_aspect_ratio;
    }

    av_frame_side_data_remove(&outlink->side_data, &outlink->nb_side_data,
                              AV_FRAME_DATA_MASTERING_DISPLAY_METADATA);
    av_frame_side_data_remove(&outlink->side_data, &outlink->nb_side_data,
                              AV_FRAME_DATA_CONTENT_LIGHT_LEVEL);
    av_frame_side_data_remove(&outlink->side_data, &outlink->nb_side_data,
                              AV_FRAME_DATA_DYNAMIC_HDR_PLUS);
    av_frame_side_data_remove(&outlink->side_data, &outlink->nb_side_data,
                              AV_FRAME_DATA_DOVI_METADATA);
    av_frame_side_data_remove(&outlink->side_data, &outlink->nb_side_data,
                              AV_FRAME_DATA_DOVI_RPU_BUFFER);

    return 0;
}

static int get_or_build_lut3d(AVFilterContext *avctx,
                              const SiloColorResolved *resolved,
                              cl_mem *out_image3d)
{
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    const int n = ctx->lut_size;
    int hit = -1;
    int victim = 0;
    uint64_t oldest = UINT64_MAX;
    cl_int cle;
    int err;

    for (int i = 0; i < SILO_OCL_LUT_CACHE_SIZE; i++) {
        if (ctx->lut_cache[i].image3d &&
            ctx->lut_cache[i].lut_size == n &&
            ctx->lut_cache[i].hash == resolved->hash) {
            hit = i;
            break;
        }
        if (!ctx->lut_cache[i].image3d) {
            victim = i;
            oldest = 0;
        } else if (ctx->lut_cache[i].last_used < oldest) {
            oldest = ctx->lut_cache[i].last_used;
            victim = i;
        }
    }

    if (hit >= 0) {
        ctx->lut_cache[hit].last_used = ++ctx->lru_counter;
        *out_image3d = ctx->lut_cache[hit].image3d;
        return 0;
    }

    /* Cache miss: allocate 3D RGBA16F image if needed */
    SiloOCLLutEntry *slot = &ctx->lut_cache[victim];
    if (!slot->image3d || slot->lut_size != n) {
        if (slot->image3d) {
            clReleaseMemObject(slot->image3d);
            slot->image3d = NULL;
        }
        cl_image_format img_fmt = {
            .image_channel_order     = CL_RGBA,
            .image_channel_data_type = CL_HALF_FLOAT,
        };
        cl_image_desc img_desc = {
            .image_type        = CL_MEM_OBJECT_IMAGE3D,
            .image_width       = (size_t)n,
            .image_height      = (size_t)n,
            .image_depth       = (size_t)n,
            .image_row_pitch   = 0,
            .image_slice_pitch = 0,
        };
        slot->image3d = clCreateImage(ctx->ocf.hwctx->context,
                                      CL_MEM_READ_ONLY | CL_MEM_HOST_NO_ACCESS,
                                      &img_fmt, &img_desc, NULL, &cle);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create OpenCL 3D LUT image (%d^3): %d.\n", n, cle);
        slot->lut_size = n;
    }

    /* Copy params to persistent struct before async write */
    ctx->resolved_staging = *resolved;
    cle = clEnqueueWriteBuffer(ctx->command_queue, ctx->params_buf, CL_FALSE,
                               0, sizeof(SiloColorResolved), &ctx->resolved_staging,
                               0, NULL, NULL);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to write OpenCL color params buffer: %d.\n", cle);

    /* Dispatch GPU 3D LUT generator into flat staging buffer */
    {
        cl_int cl_n = n;
        size_t total = (size_t)n * (size_t)n * (size_t)n;
        size_t local_sz = 64;
        size_t global_sz = FFALIGN(total, local_sz);

        CL_SET_KERNEL_ARG(ctx->kernel_lut_gen, 0, cl_mem, &ctx->lut_staging_buf);
        CL_SET_KERNEL_ARG(ctx->kernel_lut_gen, 1, cl_mem, &ctx->params_buf);
        CL_SET_KERNEL_ARG(ctx->kernel_lut_gen, 2, cl_int, &cl_n);

        cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->kernel_lut_gen,
                                     1, NULL, &global_sz, &local_sz,
                                     0, NULL, NULL);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to enqueue silo_lut_gen_cl: %d.\n", cle);
    }

    /* Portable OpenCL 1.2 copy: flat staging buffer -> cached image3d_t */
    {
        const size_t origin[3] = { 0, 0, 0 };
        const size_t region[3] = { (size_t)n, (size_t)n, (size_t)n };
        cle = clEnqueueCopyBufferToImage(ctx->command_queue,
                                         ctx->lut_staging_buf,
                                         slot->image3d,
                                         0, origin, region,
                                         0, NULL, NULL);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to copy OpenCL LUT buffer to 3D image: %d.\n", cle);
    }

    slot->hash = resolved->hash;
    slot->last_used = ++ctx->lru_counter;
    *out_image3d = slot->image3d;
    return 0;

fail:
    return err;
}

static int silo_tonemap_opencl_filter_frame(AVFilterLink *inlink, AVFrame *input)
{
    AVFilterContext *avctx = inlink->dst;
    AVFilterLink *outlink = avctx->outputs[0];
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    AVFrame *output = NULL;
    SiloFrameColorDesc desc;
    SiloColorResolved resolved;
    cl_mem lut3d = NULL;
    cl_float4 tex_scale, tex_offset;
    cl_float2 chroma_delta, tap_delta;
    cl_int out_w_cl, out_h_cl, do_dither_cl;
    size_t global_work[2], local_work[2];
    cl_int cle;
    int idx_arg = 0;
    int err;

    if (!input->hw_frames_ctx) {
        av_frame_free(&input);
        return AVERROR(EINVAL);
    }

    if (!ctx->initialised) {
        err = silo_tonemap_opencl_init_cl(avctx);
        if (err < 0)
            goto fail;
    }

    output = ff_get_video_buffer(outlink, outlink->w, outlink->h);
    if (!output) {
        err = AVERROR(ENOMEM);
        goto fail;
    }

    err = av_frame_copy_props(output, input);
    if (err < 0)
        goto fail;

    output->width  = outlink->w;
    output->height = outlink->h;
    if (ctx->is_scaled) {
        output->sample_aspect_ratio = outlink->sample_aspect_ratio;
        output->crop_top = output->crop_bottom = output->crop_left = output->crop_right = 0;
    }

    silo_ff_extract_frame_color_desc(input, ctx->in_fmt, &ctx->opt, &desc);
    if (ctx->last_desc_valid && memcmp(&desc, &ctx->last_desc, sizeof(desc)) == 0) {
        resolved = ctx->last_resolved;
    } else {
        silo_color_resolve(&ctx->color_state, &desc, &resolved);
        ctx->last_desc = desc;
        ctx->last_resolved = resolved;
        ctx->last_desc_valid = 1;
    }

    err = get_or_build_lut3d(avctx, &resolved, &lut3d);
    if (err < 0)
        goto fail;

    /* Fold P010 normalization, tight LUT domain, and texel-center [0.5/N .. (N-0.5)/N] */
    {
        const float n_f = (float)ctx->lut_size;
        const float grid_scale = (n_f - 1.0f) / n_f;
        const float half_texel = 0.5f / n_f;

        tex_scale.s[0] = ctx->norm_scale * resolved.lut_scale[0] * grid_scale;
        tex_scale.s[1] = ctx->norm_scale * resolved.lut_scale[1] * grid_scale;
        tex_scale.s[2] = ctx->norm_scale * resolved.lut_scale[2] * grid_scale;
        tex_scale.s[3] = 0.0f;

        tex_offset.s[0] = resolved.lut_offset[0] * grid_scale + half_texel;
        tex_offset.s[1] = resolved.lut_offset[1] * grid_scale + half_texel;
        tex_offset.s[2] = resolved.lut_offset[2] * grid_scale + half_texel;
        tex_offset.s[3] = 0.0f;
    }

    /* Chroma siting offset in normalized UV texture coordinates */
    {
        const float in_cw = (float)((ctx->in_w + 1) >> 1);
        const float in_ch = (float)((ctx->in_h + 1) >> 1);
        switch (input->chroma_location) {
        case AVCHROMA_LOC_TOPLEFT:
            chroma_delta.s[0] = 0.25f / in_cw;
            chroma_delta.s[1] = 0.25f / in_ch;
            break;
        case AVCHROMA_LOC_CENTER:
            chroma_delta.s[0] = 0.0f;
            chroma_delta.s[1] = 0.0f;
            break;
        case AVCHROMA_LOC_LEFT:
        case AVCHROMA_LOC_UNSPECIFIED:
        default:
            chroma_delta.s[0] = 0.25f / in_cw;
            chroma_delta.s[1] = 0.0f;
            break;
        }
    }

    /* 4-tap area downscale offset (enabled when downscaling > 1.25x) */
    {
        float ratio_x = (float)ctx->in_w / (float)ctx->out_w;
        float ratio_y = (float)ctx->in_h / (float)ctx->out_h;
        tap_delta.s[0] = (ratio_x > 1.25f) ? (0.25f / (float)ctx->out_w) : 0.0f;
        tap_delta.s[1] = (ratio_y > 1.25f) ? (0.25f / (float)ctx->out_h) : 0.0f;
    }

    if (!output->data[0] || !output->data[1] || !input->data[0] || !input->data[1] ||
        (ctx->out_planes == 3 && !output->data[2]) ||
        (ctx->in_planes  == 3 && !input->data[2])) {
        err = AVERROR(EIO);
        goto fail;
    }

    CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_mem, &output->data[0]);
    CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_mem, &output->data[1]);
    if (ctx->out_planes == 3) {
        CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_mem, &output->data[2]);
    }

    CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_mem, &input->data[0]);
    CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_mem, &input->data[1]);
    if (ctx->in_planes == 3) {
        CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_mem, &input->data[2]);
    }

    CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_mem,    &lut3d);
    CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_float4, &tex_scale);
    CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_float4, &tex_offset);
    CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_float2, &chroma_delta);
    if (ctx->is_scaled) {
        CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_float2, &tap_delta);
    }

    out_w_cl     = ctx->out_w;
    out_h_cl     = ctx->out_h;
    do_dither_cl = ctx->opt.dither ? 1 : 0;
    CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_int, &out_w_cl);
    CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_int, &out_h_cl);
    CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_int, &do_dither_cl);

    local_work[0]  = 16;
    local_work[1]  = 16;
    global_work[0] = FFALIGN((size_t)((ctx->out_w + 1) >> 1), local_work[0]);
    global_work[1] = FFALIGN((size_t)((ctx->out_h + 1) >> 1), local_work[1]);

    cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->kernel_apply,
                                 2, NULL, global_work, local_work,
                                 0, NULL, NULL);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to enqueue silo_tonemap_opencl apply kernel: %d.\n", cle);

    /*
     * Explicitly synchronize OpenCL command queue before handing output frame
     * downstream (fixes Intel Arc / Arrow Lake VAAPI-QSV-OpenCL interop
     * surface-ordering corruption).
     */
    cle = clFinish(ctx->command_queue);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to finish OpenCL command queue: %d.\n", cle);

    silo_ff_update_output_frame_props(output, &ctx->opt);
    output->colorspace  = outlink->colorspace;
    output->color_range = outlink->color_range;

    av_frame_free(&input);
    return ff_filter_frame(outlink, output);

fail:
    if (ctx->command_queue)
        clFinish(ctx->command_queue);
    av_frame_free(&input);
    av_frame_free(&output);
    return err;
}

static int silo_tonemap_opencl_query_formats(AVFilterContext *avctx)
{
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    static const enum AVPixelFormat pix_fmts[] = { AV_PIX_FMT_OPENCL, AV_PIX_FMT_NONE };
    AVFilterFormats *formats;
    int ret;

    formats = ff_make_format_list(pix_fmts);
    if ((ret = ff_formats_ref(formats, &avctx->inputs[0]->outcfg.formats)) < 0)
        return ret;
    if ((ret = ff_formats_ref(formats, &avctx->outputs[0]->incfg.formats)) < 0)
        return ret;

    if ((ret = ff_formats_ref(ff_all_color_spaces(),
                              &avctx->inputs[0]->outcfg.color_spaces)) < 0)
        return ret;
    if ((ret = ff_formats_ref(ff_all_color_ranges(),
                              &avctx->inputs[0]->outcfg.color_ranges)) < 0)
        return ret;

    formats = ff_make_formats_list_singleton(ctx->opt.matrix >= 0 ? ctx->opt.matrix : AVCOL_SPC_BT709);
    if ((ret = ff_formats_ref(formats, &avctx->outputs[0]->incfg.color_spaces)) < 0)
        return ret;

    formats = ff_make_formats_list_singleton(ctx->opt.range >= 0 ? ctx->opt.range : AVCOL_RANGE_MPEG);
    if ((ret = ff_formats_ref(formats, &avctx->outputs[0]->incfg.color_ranges)) < 0)
        return ret;

    return 0;
}

static const AVOption silo_tonemap_opencl_options[] = {
    SILO_TONEMAP_COMMON_OPTIONS(SiloTonemapOpenCLContext, opt),
    { "format", "Output pixel format (nv12 or yuv420p)", offsetof(SiloTonemapOpenCLContext, format),
      AV_OPT_TYPE_PIXEL_FMT, { .i64 = AV_PIX_FMT_NV12 }, AV_PIX_FMT_NONE, INT_MAX, SILO_TONEMAP_OPT_FLAGS },
    { NULL }
};

AVFILTER_DEFINE_CLASS(silo_tonemap_opencl);

static const AVFilterPad silo_tonemap_opencl_inputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .filter_frame = &silo_tonemap_opencl_filter_frame,
        .config_props = &ff_opencl_filter_config_input,
    },
};

static const AVFilterPad silo_tonemap_opencl_outputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = &silo_tonemap_opencl_config_output,
    },
};

const FFFilter ff_vf_silo_tonemap_opencl = {
    .p.name         = "silo_tonemap_opencl",
    .p.description  = NULL_IF_CONFIG_SMALL("Silo high-speed GPU 3D-LUT HDR-to-SDR tone mapping (OpenCL)."),
    .priv_size      = sizeof(SiloTonemapOpenCLContext),
    .p.priv_class   = &silo_tonemap_opencl_class,
    .init           = &silo_tonemap_opencl_init,
    .uninit         = &silo_tonemap_opencl_uninit,
    FILTER_INPUTS(silo_tonemap_opencl_inputs),
    FILTER_OUTPUTS(silo_tonemap_opencl_outputs),
    FILTER_QUERY_FUNC(silo_tonemap_opencl_query_formats),
    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
    .p.flags        = AVFILTER_FLAG_HWDEVICE,
};
