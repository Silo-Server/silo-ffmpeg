/*
 * Shared libavformat + libavcodec + libass subtitle track loader for Silo GPU
 * subtitle burn-in filters (silo_subtitles_cuda and silo_subtitles_vt).
 *
 * Matches FFmpeg's libavfilter/vf_subtitles.c (`subtitles=` filter) semantics:
 *   - Supports container inputs (.mks staged tracks, .mkv, .mp4, .mov) with
 *     optional `stream_index` / `si`, plus standalone .ass/.ssa/.srt/.vtt files.
 *   - Extracts embedded font attachments (AVMEDIA_TYPE_ATTACHMENT) into libass
 *     before calling ass_set_fonts().
 *   - Honors `fontsdir`, `charenc`, `force_style`, and libass YCbCrMatrix tags.
 *
 * Copyright (c) 2026 Silo Contributors
 *
 * Portions adapted from FFmpeg libavfilter/vf_subtitles.c:
 *   Copyright (c) 2011 Baptiste Coudurier
 *   Copyright (c) 2011 Stefano Sabatini
 *   Copyright (c) 2012 Clément Bœsch
 * Modified for silo-ffmpeg in 2026.
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#ifndef AVFILTER_SILO_SUB_LAVF_H
#define AVFILTER_SILO_SUB_LAVF_H

#include <stdint.h>
#include <string.h>

#include <ass/ass.h>

#include "libavcodec/avcodec.h"
#include "libavcodec/codec_desc.h"
#include "libavformat/avformat.h"
#include "libavutil/avstring.h"
#include "libavutil/common.h"
#include "libavutil/dict.h"
#include "libavutil/error.h"
#include "libavutil/log.h"
#include "libavutil/mathematics.h"
#include "libavutil/mem.h"
#include "libavutil/pixfmt.h"

static const char *const silo_sub_font_mimetypes[] = {
    "font/ttf",
    "font/otf",
    "font/sfnt",
    "font/woff",
    "font/woff2",
    "application/font-sfnt",
    "application/font-woff",
    "application/x-truetype-font",
    "application/vnd.ms-opentype",
    "application/x-font-ttf",
    NULL,
};

static inline int silo_sub_attachment_is_font(const AVStream *st)
{
    const AVDictionaryEntry *tag = av_dict_get(st->metadata, "mimetype", NULL, AV_DICT_MATCH_CASE);
    if (!tag || !tag->value)
        return 0;
    for (int i = 0; silo_sub_font_mimetypes[i]; i++) {
        if (av_strcasecmp(silo_sub_font_mimetypes[i], tag->value) == 0)
            return 1;
    }
    return 0;
}

static inline enum AVColorSpace silo_sub_resolve_colorspace(ASS_YCbCrMatrix m,
                                                            enum AVColorSpace frame_csp)
{
    switch (m) {
    case YCBCR_NONE:
        return (frame_csp != AVCOL_SPC_UNSPECIFIED) ? frame_csp : AVCOL_SPC_BT709;
    case YCBCR_BT709_TV:
    case YCBCR_BT709_PC:
        return AVCOL_SPC_BT709;
    case YCBCR_SMPTE240M_TV:
    case YCBCR_SMPTE240M_PC:
        return AVCOL_SPC_SMPTE240M;
    case YCBCR_FCC_TV:
    case YCBCR_FCC_PC:
        return AVCOL_SPC_FCC;
    case YCBCR_BT601_TV:
    case YCBCR_BT601_PC:
        return AVCOL_SPC_SMPTE170M;
    case YCBCR_DEFAULT:
    case YCBCR_UNKNOWN:
    default:
        return (frame_csp != AVCOL_SPC_UNSPECIFIED) ? frame_csp : AVCOL_SPC_BT709;
    }
}

static inline enum AVColorRange silo_sub_resolve_range(ASS_YCbCrMatrix m,
                                                       enum AVColorRange frame_range)
{
    switch (m) {
    case YCBCR_NONE:
        return (frame_range != AVCOL_RANGE_UNSPECIFIED) ? frame_range : AVCOL_RANGE_MPEG;
    case YCBCR_BT709_PC:
    case YCBCR_BT601_PC:
    case YCBCR_SMPTE240M_PC:
    case YCBCR_FCC_PC:
        return AVCOL_RANGE_JPEG;
    default:
        return AVCOL_RANGE_MPEG;
    }
}

/*
 * Open `filename` via libavformat, load embedded font attachments into `library`,
 * initialize `renderer` fonts, decode subtitle stream `stream_index` (-1 = best),
 * and populate a new ASS_Track into `*out_track`.
 */
static inline int silo_sub_load_track_lavf(void *log_ctx,
                                           ASS_Library *library,
                                           ASS_Renderer *renderer,
                                           const char *filename,
                                           int stream_index,
                                           const char *charenc,
                                           const char *force_style,
                                           ASS_Track **out_track)
{
    AVFormatContext *fmt = NULL;
    AVCodecContext *dec_ctx = NULL;
    AVDictionary *codec_opts = NULL;
    AVPacket *pkt = NULL;
    ASS_Track *track = NULL;
    const AVCodec *dec = NULL;
    const AVCodecDescriptor *dec_desc = NULL;
    AVStream *st = NULL;
    int sid = -1;
    int ret = 0;

    *out_track = NULL;

    track = ass_new_track(library);
    if (!track) {
        av_log(log_ctx, AV_LOG_ERROR, "Could not create a libass track\n");
        return AVERROR(ENOMEM);
    }

    ret = avformat_open_input(&fmt, filename, NULL, NULL);
    if (ret < 0) {
        av_log(log_ctx, AV_LOG_ERROR, "Unable to open subtitle input '%s': %s\n",
               filename, av_err2str(ret));
        goto fail;
    }

    ret = avformat_find_stream_info(fmt, NULL);
    if (ret < 0) {
        av_log(log_ctx, AV_LOG_ERROR, "Unable to read stream info for '%s': %s\n",
               filename, av_err2str(ret));
        goto fail;
    }

    if (stream_index < 0) {
        sid = av_find_best_stream(fmt, AVMEDIA_TYPE_SUBTITLE, -1, -1, NULL, 0);
    } else {
        int sub_ord = 0;
        for (unsigned j = 0; j < fmt->nb_streams; j++) {
            if (fmt->streams[j]->codecpar->codec_type == AVMEDIA_TYPE_SUBTITLE) {
                if (sub_ord == stream_index) {
                    sid = (int)j;
                    break;
                }
                sub_ord++;
            }
        }
    }

    if (sid < 0) {
        av_log(log_ctx, AV_LOG_ERROR, "Unable to locate subtitle stream %d in '%s'\n",
               stream_index, filename);
        ret = AVERROR_STREAM_NOT_FOUND;
        goto fail;
    }
    st = fmt->streams[sid];

    /* Extract embedded container font attachments before initializing libass fonts */
    for (unsigned j = 0; j < fmt->nb_streams; j++) {
        const AVStream *att = fmt->streams[j];
        if (att->codecpar->codec_type == AVMEDIA_TYPE_ATTACHMENT &&
            silo_sub_attachment_is_font(att) &&
            att->codecpar->extradata && att->codecpar->extradata_size > 0) {
            const AVDictionaryEntry *tag = av_dict_get(att->metadata, "filename", NULL,
                                                       AV_DICT_MATCH_CASE);
            if (tag && tag->value) {
                av_log(log_ctx, AV_LOG_DEBUG, "Loading attached font: %s\n", tag->value);
                ass_add_font(library, tag->value,
                             (char *)att->codecpar->extradata,
                             att->codecpar->extradata_size);
            }
        }
    }

    ass_set_fonts(renderer, NULL, NULL, ASS_FONTPROVIDER_AUTODETECT, NULL, 1);

    dec = avcodec_find_decoder(st->codecpar->codec_id);
    if (!dec) {
        av_log(log_ctx, AV_LOG_ERROR, "Failed to find subtitle decoder %s\n",
               avcodec_get_name(st->codecpar->codec_id));
        ret = AVERROR_DECODER_NOT_FOUND;
        goto fail;
    }
    dec_desc = avcodec_descriptor_get(st->codecpar->codec_id);
    if (dec_desc && !(dec_desc->props & AV_CODEC_PROP_TEXT_SUB)) {
        av_log(log_ctx, AV_LOG_ERROR,
               "Only text-based subtitles are supported (got %s)\n",
               dec_desc->name ? dec_desc->name : "unknown");
        ret = AVERROR_PATCHWELCOME;
        goto fail;
    }

    if (charenc && charenc[0])
        av_dict_set(&codec_opts, "sub_charenc", charenc, 0);

    dec_ctx = avcodec_alloc_context3(dec);
    if (!dec_ctx) {
        ret = AVERROR(ENOMEM);
        goto fail;
    }

    ret = avcodec_parameters_to_context(dec_ctx, st->codecpar);
    if (ret < 0)
        goto fail;

    dec_ctx->pkt_timebase = st->time_base;

    ret = avcodec_open2(dec_ctx, dec, &codec_opts);
    if (ret < 0) {
        av_log(log_ctx, AV_LOG_ERROR, "Failed to open subtitle decoder: %s\n",
               av_err2str(ret));
        goto fail;
    }

#ifdef ASS_FEATURE_WRAP_UNICODE
    if (st->codecpar->codec_id != AV_CODEC_ID_ASS) {
        ass_track_set_feature(track, ASS_FEATURE_WRAP_UNICODE, 1);
    }
#endif

    if (force_style && force_style[0]) {
        char *copy = av_strdup(force_style);
        char **list = NULL;
        char *saveptr = NULL;
        int n = 0;
        if (!copy) {
            ret = AVERROR(ENOMEM);
            goto fail;
        }
        for (char *tok = av_strtok(copy, ",", &saveptr);
             tok != NULL;
             tok = av_strtok(NULL, ",", &saveptr)) {
            av_dynarray_add(&list, &n, tok);
            if (!list) {
                av_free(copy);
                ret = AVERROR(ENOMEM);
                goto fail;
            }
        }
        av_dynarray_add(&list, &n, NULL);
        if (!list) {
            av_free(copy);
            ret = AVERROR(ENOMEM);
            goto fail;
        }
        ass_set_style_overrides(library, list);
        av_free(list);
        av_free(copy);
    }

    if (dec_ctx->subtitle_header && dec_ctx->subtitle_header_size > 0) {
        ass_process_codec_private(track,
                                  (char *)dec_ctx->subtitle_header,
                                  dec_ctx->subtitle_header_size);
    }

    pkt = av_packet_alloc();
    if (!pkt) {
        ret = AVERROR(ENOMEM);
        goto fail;
    }

    while (av_read_frame(fmt, pkt) >= 0) {
        if (pkt->stream_index == sid) {
            AVSubtitle sub = { 0 };
            int got_subtitle = 0;
            int dret = avcodec_decode_subtitle2(dec_ctx, &sub, &got_subtitle, pkt);
            if (dret < 0) {
                av_log(log_ctx, AV_LOG_WARNING, "Subtitle decode error (ignored): %s\n",
                       av_err2str(dret));
            } else if (got_subtitle) {
                const int64_t start_time = av_rescale_q(sub.pts, AV_TIME_BASE_Q, av_make_q(1, 1000));
                const int64_t duration   = (int64_t)sub.end_display_time;
                for (unsigned i = 0; i < sub.num_rects; i++) {
                    const char *ass_line = sub.rects[i]->ass;
                    if (!ass_line)
                        break;
                    ass_process_chunk(track, (char *)ass_line, (int)strlen(ass_line),
                                      start_time, duration);
                }
            }
            avsubtitle_free(&sub);
        }
        av_packet_unref(pkt);
    }

    if (force_style && force_style[0])
        ass_process_force_style(track);

    av_packet_free(&pkt);
    av_dict_free(&codec_opts);
    avcodec_free_context(&dec_ctx);
    avformat_close_input(&fmt);
    *out_track = track;
    return 0;

fail:
    av_packet_free(&pkt);
    av_dict_free(&codec_opts);
    avcodec_free_context(&dec_ctx);
    avformat_close_input(&fmt);
    if (track)
        ass_free_track(track);
    return ret;
}

#endif /* AVFILTER_SILO_SUB_LAVF_H */
