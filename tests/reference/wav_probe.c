#define MINIAUDIO_IMPLEMENTATION
#define MA_NO_DEVICE_IO
#define MA_NO_ENGINE
#define MA_NO_NODE_GRAPH
#define MA_NO_RESOURCE_MANAGER
#define MA_NO_ENCODING
#define MA_NO_FLAC
#define MA_NO_MP3
#include "miniaudio.h"

#include <stdio.h>
#include <stdlib.h>

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    ma_decoder_config config = ma_decoder_config_init(ma_format_f32, 1, 16000);
    ma_decoder decoder;
    if (ma_decoder_init_file(argv[1], &config, &decoder) != MA_SUCCESS) return 1;
    ma_uint64 count;
    if (ma_decoder_get_length_in_pcm_frames(&decoder, &count) != MA_SUCCESS || count == 0) {
        ma_decoder_uninit(&decoder);
        return 1;
    }
    float * samples = calloc((size_t)count, sizeof(float));
    if (!samples) {
        ma_decoder_uninit(&decoder);
        return 1;
    }
    ma_uint64 read;
    const ma_result result = ma_decoder_read_pcm_frames(&decoder, samples, count, &read);
    if (result == MA_SUCCESS) {
        putchar('[');
        for (ma_uint64 i = 0; i < count; i++) {
            printf("%s%.9g", i ? "," : "", samples[i]);
        }
        puts("]");
    }
    free(samples);
    ma_decoder_uninit(&decoder);
    return result == MA_SUCCESS ? 0 : 1;
}
