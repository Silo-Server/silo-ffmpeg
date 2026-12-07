/*
 * Shared linear-time UTF-8 SRT -> ASS subtitle converter for Silo GPU subtitle
 * filters (CUDA and Apple Metal).
 *
 * Handles UTF-8 BOM, CRLF/LF, bounded checked timestamp parsing with consistent
 * centisecond rounding, linear-time HTML tag conversion (<i>, <b>, <u>, <s>,
 * <br>, <font color="#RRGGBB">), and libass brace/backslash escaping.
 *
 * Copyright (c) 2026 Silo Contributors
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#ifndef AVFILTER_SILO_SRT_H
#define AVFILTER_SILO_SRT_H

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "libavutil/bprint.h"
#include "libavutil/error.h"
#include "libavutil/mem.h"

static inline int silo_srt_is_hex6(const char *p)
{
    for (int i = 0; i < 6; i++) {
        if (!isxdigit((unsigned char)p[i]))
            return 0;
    }
    return 1;
}

static inline int silo_srt_parse_uint_bounded(const char **pp, int max_digits, uint64_t max_val, uint64_t *out)
{
    const char *p = *pp;
    uint64_t v = 0;
    int digits = 0;
    while (*p >= '0' && *p <= '9') {
        if (digits >= max_digits)
            return -1;
        v = v * 10u + (uint64_t)(*p - '0');
        if (v > max_val)
            return -1;
        p++;
        digits++;
    }
    if (digits == 0)
        return -1;
    *pp = p;
    *out = v;
    return 0;
}

/* Parse "HH:MM:SS,mmm" or "HH:MM:SS.mmm" -> total milliseconds (checked, <= 99:59:59.999) */
static inline int silo_srt_parse_ts(const char **pp, uint64_t *out_ms)
{
    const char *p = *pp;
    uint64_t hh = 0, mm = 0, ss = 0, ms = 0;

    while (*p == ' ' || *p == '\t')
        p++;
    if (silo_srt_parse_uint_bounded(&p, 3, 99u, &hh) < 0 || *p != ':')
        return -1;
    p++;
    if (silo_srt_parse_uint_bounded(&p, 2, 59u, &mm) < 0 || *p != ':')
        return -1;
    p++;
    if (silo_srt_parse_uint_bounded(&p, 2, 59u, &ss) < 0)
        return -1;
    if (*p != ',' && *p != '.')
        return -1;
    p++;

    /* Accept 1..3 fractional millisecond digits */
    int ms_digits = 0;
    while (*p >= '0' && *p <= '9' && ms_digits < 3) {
        ms = ms * 10u + (uint64_t)(*p - '0');
        p++;
        ms_digits++;
    }
    if (ms_digits == 0)
        return -1;
    while (ms_digits < 3) {
        ms *= 10u;
        ms_digits++;
    }
    /* Skip any extra sub-millisecond digits */
    while (*p >= '0' && *p <= '9')
        p++;

    *pp = p;
    *out_ms = ((hh * 60u + mm) * 60u + ss) * 1000u + ms;
    return 0;
}

static inline void silo_srt_format_ass_ts(uint64_t ms, char buf[16])
{
    /* Consistent centisecond rounding across all backends */
    uint64_t cs = (ms + 5u) / 10u;
    uint64_t h  = cs / 360000u;
    if (h > 99u) {
        h = 99u;
        cs = 99u * 360000u + 59u * 6000u + 59u * 100u + 99u;
    }
    uint64_t m  = (cs / 6000u) % 60u;
    uint64_t s  = (cs / 100u) % 60u;
    uint64_t c  = cs % 100u;
    snprintf(buf, 16, "%u:%02u:%02u.%02u",
             (unsigned)h, (unsigned)m, (unsigned)s, (unsigned)c);
}

/* Linear-time append of one SRT text line -> ASS dialogue payload (tags + escaping). */
static inline void silo_srt_append_line_ass(AVBPrint *bp, const char *line, size_t len)
{
    size_t i = 0;
    while (i < len) {
        char ch = line[i];

        /* Bounded tag scan (max 96 chars) so stray '<' is O(1), never O(N^2) */
        if (ch == '<' && i + 2 < len &&
            (isalpha((unsigned char)line[i + 1]) || line[i + 1] == '/')) {
            size_t max_end = i + 96 < len ? i + 96 : len;
            size_t close = 0;
            for (size_t k = i + 2; k < max_end; k++) {
                if (line[k] == '>') {
                    close = k;
                    break;
                }
                if (line[k] == '<')
                    break;
            }
            if (close > i) {
                const char *tag = line + i + 1;
                size_t tlen = close - (i + 1);
                int handled = 1;

                if (tlen == 1 && (tag[0] == 'i' || tag[0] == 'I')) {
                    av_bprintf(bp, "{\\i1}");
                } else if (tlen == 2 && tag[0] == '/' && (tag[1] == 'i' || tag[1] == 'I')) {
                    av_bprintf(bp, "{\\i0}");
                } else if (tlen == 1 && (tag[0] == 'b' || tag[0] == 'B')) {
                    av_bprintf(bp, "{\\b1}");
                } else if (tlen == 2 && tag[0] == '/' && (tag[1] == 'b' || tag[1] == 'B')) {
                    av_bprintf(bp, "{\\b0}");
                } else if (tlen == 1 && (tag[0] == 'u' || tag[0] == 'U')) {
                    av_bprintf(bp, "{\\u1}");
                } else if (tlen == 2 && tag[0] == '/' && (tag[1] == 'u' || tag[1] == 'U')) {
                    av_bprintf(bp, "{\\u0}");
                } else if (tlen == 1 && (tag[0] == 's' || tag[0] == 'S')) {
                    av_bprintf(bp, "{\\s1}");
                } else if (tlen == 2 && tag[0] == '/' && (tag[1] == 's' || tag[1] == 'S')) {
                    av_bprintf(bp, "{\\s0}");
                } else if ((tlen == 2 || tlen == 3 || tlen == 4) &&
                           (tag[0] == 'b' || tag[0] == 'B') &&
                           (tag[1] == 'r' || tag[1] == 'R') &&
                           (tlen == 2 || tag[2] == '/' || tag[2] == ' ')) {
                    av_bprintf(bp, "\\N");
                } else if (tlen == 5 && tag[0] == '/' &&
                           (tag[1] == 'f' || tag[1] == 'F') &&
                           (tag[2] == 'o' || tag[2] == 'O') &&
                           (tag[3] == 'n' || tag[3] == 'N') &&
                           (tag[4] == 't' || tag[4] == 'T')) {
                    av_bprintf(bp, "{\\c}");
                } else if (tlen >= 5 &&
                           (tag[0] == 'f' || tag[0] == 'F') &&
                           (tag[1] == 'o' || tag[1] == 'O') &&
                           (tag[2] == 'n' || tag[2] == 'N') &&
                           (tag[3] == 't' || tag[3] == 'T') &&
                           (tag[4] == ' ' || tag[4] == '\t')) {
                    /* Look for color="#RRGGBB" or color=#RRGGBB inside bounded tag */
                    for (size_t j = 5; j + 7 <= tlen; j++) {
                        if (tag[j] == '#' && j + 7 <= tlen && silo_srt_is_hex6(tag + j + 1)) {
                            const char *h = tag + j + 1;
                            /* ASS uses &HBBGGRR& */
                            av_bprintf(bp, "{\\c&H%c%c%c%c%c%c&}",
                                       h[4], h[5], h[2], h[3], h[0], h[1]);
                            break;
                        }
                    }
                } else {
                    handled = 0;
                }

                if (handled) {
                    i = close + 1;
                    continue;
                }
            }
        }

        /* Escape ASS special characters so literal text cannot inject tags or breaks */
        if (ch == '{') {
            av_bprintf(bp, "\\{");
        } else if (ch == '}') {
            av_bprintf(bp, "\\}");
        } else if (ch == '\\') {
            /* Prevent \n, \N, \h from being interpreted as ASS escapes by inserting U+2060 (word joiner) */
            if (i + 1 < len && (line[i + 1] == 'n' || line[i + 1] == 'N' || line[i + 1] == 'h'))
                av_bprintf(bp, "\\\xE2\x81\xA0");
            else
                av_bprint_chars(bp, '\\', 1);
        } else {
            av_bprint_chars(bp, ch, 1);
        }
        i++;
    }
}

/*
 * Convert raw UTF-8 SRT bytes -> malloc'd ASS document string (caller frees via av_free).
 * Always produces a valid ASS document (even for 0 cues, enabling clean passthrough).
 */
static inline int silo_srt_to_ass(const char *srt_data, size_t srt_len,
                                  int play_res_x, int play_res_y,
                                  char **out_ass, size_t *out_len)
{
    AVBPrint bp;
    av_bprint_init(&bp, 4096, AV_BPRINT_SIZE_UNLIMITED);

    if (play_res_x <= 0) play_res_x = 384;
    if (play_res_y <= 0) play_res_y = 288;

    av_bprintf(&bp,
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "PlayResX: %d\n"
        "PlayResY: %d\n"
        "ScaledBorderAndShadow: yes\n"
        "YCbCr Matrix: None\n"
        "\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Default,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,2,10,10,10,1\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
        play_res_x, play_res_y);

    const char *p = srt_data;
    const char *end = srt_data + srt_len;

    /* Strip UTF-8 BOM if present */
    if (srt_len >= 3 && (unsigned char)p[0] == 0xEF &&
        (unsigned char)p[1] == 0xBB && (unsigned char)p[2] == 0xBF) {
        p += 3;
    }

    while (p < end) {
        /* Skip blank lines */
        while (p < end && (*p == '\r' || *p == '\n' || *p == ' ' || *p == '\t'))
            p++;
        if (p >= end)
            break;

        /* Read line 1 */
        const char *l1 = p;
        while (p < end && *p != '\r' && *p != '\n')
            p++;
        size_t l1_len = (size_t)(p - l1);
        if (p < end && *p == '\r') p++;
        if (p < end && *p == '\n') p++;

        /* Check if line 1 is numeric cue index; if so, advance to timestamp line */
        int all_digits = (l1_len > 0);
        for (size_t k = 0; k < l1_len; k++) {
            if (!isdigit((unsigned char)l1[k]) && l1[k] != ' ' && l1[k] != '\t') {
                all_digits = 0;
                break;
            }
        }

        const char *ts_line = l1;
        size_t ts_len = l1_len;
        if (all_digits && p < end) {
            ts_line = p;
            while (p < end && *p != '\r' && *p != '\n')
                p++;
            ts_len = (size_t)(p - ts_line);
            if (p < end && *p == '\r') p++;
            if (p < end && *p == '\n') p++;
        }

        /* Null-terminated scratch copy for safe bounded parsing */
        char ts_buf[128];
        if (ts_len >= sizeof(ts_buf))
            ts_len = sizeof(ts_buf) - 1;
        memcpy(ts_buf, ts_line, ts_len);
        ts_buf[ts_len] = '\0';

        const char *tp = ts_buf;
        uint64_t start_ms = 0, end_ms = 0;
        if (silo_srt_parse_ts(&tp, &start_ms) < 0)
            continue;
        while (*tp == ' ' || *tp == '\t')
            tp++;
        if (strncmp(tp, "-->", 3) != 0)
            continue;
        tp += 3;
        if (silo_srt_parse_ts(&tp, &end_ms) < 0)
            continue;
        if (end_ms < start_ms)
            end_ms = start_ms;

        char s_str[16], e_str[16];
        silo_srt_format_ass_ts(start_ms, s_str);
        silo_srt_format_ass_ts(end_ms, e_str);

        /* Collect cue text lines until blank line or EOF */
        int first_text_line = 1;
        while (p < end) {
            const char *tl = p;
            while (p < end && *p != '\r' && *p != '\n')
                p++;
            size_t tlen = (size_t)(p - tl);
            if (p < end && *p == '\r') p++;
            if (p < end && *p == '\n') p++;

            /* Empty line terminates cue */
            size_t trimmed = tlen;
            while (trimmed > 0 && (tl[trimmed - 1] == ' ' || tl[trimmed - 1] == '\t'))
                trimmed--;
            if (trimmed == 0)
                break;

            if (first_text_line) {
                av_bprintf(&bp, "Dialogue: 0,%s,%s,Default,,0,0,0,,", s_str, e_str);
                first_text_line = 0;
            } else {
                av_bprintf(&bp, "\\N");
            }
            silo_srt_append_line_ass(&bp, tl, tlen);
        }
        if (!first_text_line)
            av_bprintf(&bp, "\n");
    }

    if (!av_bprint_is_complete(&bp)) {
        av_bprint_finalize(&bp, NULL);
        return AVERROR(ENOMEM);
    }

    char *res = NULL;
    size_t rlen = bp.len;
    if (av_bprint_finalize(&bp, &res) < 0 || !res)
        return AVERROR(ENOMEM);

    *out_ass = res;
    if (out_len)
        *out_len = rlen;
    return 0;
}

#endif /* AVFILTER_SILO_SRT_H */
