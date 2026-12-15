// SPDX-License-Identifier: LGPL-2.1-or-later
// Exercise codec state transitions that the CLI alone cannot observe.
#include <stdio.h>
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>

#define CHECK(condition) do {                                             \
    if (!(condition)) {                                                   \
        fprintf(stderr, "Decoder check failed at %d: %s\n",              \
                __LINE__, #condition);                                    \
        return 1;                                                         \
    }                                                                     \
} while (0)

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

    if (id == AV_CODEC_ID_H264) {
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
    CHECK(argc == 3);
    return check_decoder(argv[1], AV_CODEC_ID_H264) ||
           check_decoder(argv[2], AV_CODEC_ID_HEVC);
}
