// SPDX-License-Identifier: LGPL-2.1-or-later
// Exercise codec state transitions that the CLI alone cannot observe.
#include <stdio.h>
#include <string.h>
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>

#define CHECK(condition) do {                                             \
    if (!(condition)) {                                                   \
        fprintf(stderr, "Decoder check failed at %d: %s\n",              \
                __LINE__, #condition);                                    \
        return 1;                                                         \
    }                                                                     \
} while (0)

/* Exercise the same private entry point that libavformat uses for discovery. */
int avpriv_vp9_probe_packet(AVCodecContext *avctx, const AVPacket *pkt, int threads);

static int count_surfaces(AVCodecContext *ctx, AVFrame *frame, int flags)
{
    ++*(int *)ctx->opaque;
    return avcodec_default_get_buffer2(ctx, frame, flags);
}

static int check_vp9(AVCodecContext *dec, const AVPacket *key, AVFrame *frame)
{
    AVPacket *short_key = av_packet_alloc();
    AVPacket *show = av_packet_alloc();
    AVFrame *reference = av_frame_alloc();
    int size = key->size * 9 / 10;
    int allocated = 0;
    int level = av_log_get_level();

    CHECK(show && short_key && reference && key->size > 100);
    CHECK(av_new_packet(show, 1) == 0);
    show->data[0] = 0x88; /* Profile 0, show_existing_frame, slot 0. */
    while (size > 0 && (key->data[size - 1] & 0xe0) == 0xc0)
        size--;
    CHECK(av_new_packet(short_key, size) == 0);
    memcpy(short_key->data, key->data, size);
    CHECK(av_packet_copy_props(short_key, key) == 0);

    dec->opaque = &allocated;
    dec->get_buffer2 = count_surfaces;
    CHECK(avpriv_vp9_probe_packet(dec, short_key, 4) == AVERROR_INVALIDDATA);
    CHECK(avpriv_vp9_probe_packet(dec, key, 4) == 0);
    CHECK(avcodec_receive_frame(dec, frame) == AVERROR(EAGAIN));
    CHECK(allocated == 0 && dec->pix_fmt == AV_PIX_FMT_YUV420P);
    av_log_set_level(AV_LOG_QUIET);
    CHECK(avcodec_send_packet(dec, show) == AVERROR_INVALIDDATA);
    av_log_set_level(level);

    /* Neither the short nor the complete probe can leave coefficients in a
     * later picture. Compare all visible samples before and after a flush. */
    CHECK(avcodec_send_packet(dec, key) == 0);
    CHECK(avcodec_receive_frame(dec, reference) == 0);
    CHECK(allocated == 1);
    CHECK(avcodec_send_packet(dec, show) == 0);
    CHECK(avcodec_receive_frame(dec, frame) == 0);
    CHECK(frame->data[0] == reference->data[0]);
    avcodec_flush_buffers(dec);
    CHECK(avcodec_send_packet(dec, key) == 0);
    CHECK(avcodec_receive_frame(dec, frame) == 0);
    CHECK(frame->width == reference->width && frame->height == reference->height);
    for (int plane = 0; plane < 3; plane++) {
        int width = frame->width >> (plane != 0);
        int height = frame->height >> (plane != 0);
        for (int y = 0; y < height; y++)
            CHECK(!memcmp(frame->data[plane] + y * frame->linesize[plane],
                          reference->data[plane] + y * reference->linesize[plane], width));
    }
    dec->get_buffer2 = avcodec_default_get_buffer2;
    dec->opaque = NULL;
    av_frame_free(&reference);
    av_packet_free(&short_key);
    av_packet_free(&show);
    return 0;
}

static int check_decoder(const char *path, enum AVCodecID id)
{
    AVFormatContext *input = NULL;
    const AVCodec *codec = avcodec_find_decoder(id);
    AVCodecContext *dec = avcodec_alloc_context3(codec);
    AVFrame *frame = av_frame_alloc();
    AVPacket *packet = av_packet_alloc();
    int ret, sent = 0, received = 0;

    CHECK(codec && dec && frame && packet);
    CHECK(avformat_open_input(&input, path, NULL, NULL) == 0);
    CHECK(input->nb_streams == 1 && input->streams[0]->codecpar->codec_id == id);
    CHECK(avcodec_parameters_to_context(dec, input->streams[0]->codecpar) == 0);
    dec->thread_count = 1;
    CHECK(avcodec_open2(dec, codec, NULL) == 0);

    if (id == AV_CODEC_ID_VP9) {
        CHECK(av_read_frame(input, packet) == 0);
        CHECK(check_vp9(dec, packet, frame) == 0);
    } else if (id == AV_CODEC_ID_H264) {
        // Read the SPS without decoding a picture, then decode the same IDR.
        CHECK(av_read_frame(input, packet) == 0);
        dec->skip_frame = AVDISCARD_ALL;
        CHECK(avcodec_send_packet(dec, packet) == 0);
        CHECK(avcodec_receive_frame(dec, frame) == AVERROR(EAGAIN));
        CHECK(dec->pix_fmt == AV_PIX_FMT_YUV420P && dec->bits_per_raw_sample == 8);
        CHECK(dec->width == 320 && dec->height == 180);
        dec->skip_frame = AVDISCARD_DEFAULT;
        CHECK(avcodec_send_packet(dec, packet) == 0);
        CHECK(avcodec_receive_frame(dec, frame) == 0);
    } else {
        // Flush while at least one delayed HEVC picture is still queued.
        while ((ret = av_read_frame(input, packet)) == 0) {
            CHECK(avcodec_send_packet(dec, packet) == 0);
            av_packet_unref(packet);
            sent++;
            while ((ret = avcodec_receive_frame(dec, frame)) == 0)
                received++;
            CHECK(ret == AVERROR(EAGAIN));
        }
        CHECK(ret == AVERROR_EOF);
        CHECK(sent - received >= 2);
        CHECK(avcodec_send_packet(dec, NULL) == 0);
        CHECK(avcodec_receive_frame(dec, frame) == 0);
        avcodec_flush_buffers(dec);
        CHECK(avcodec_receive_frame(dec, frame) == AVERROR(EAGAIN));
    }

    av_packet_free(&packet);
    av_frame_free(&frame);
    avcodec_free_context(&dec);
    avformat_close_input(&input);
    return 0;
}

int main(int argc, char **argv)
{
    CHECK(argc == 4);
    return check_decoder(argv[1], AV_CODEC_ID_H264) ||
           check_decoder(argv[2], AV_CODEC_ID_HEVC) ||
           check_decoder(argv[3], AV_CODEC_ID_VP9);
}
