#include "llama.h"
#include "mtmd.h"
#include <stdio.h>
#include <stdlib.h>

static int emit(mtmd_audio_stream * stream, int width) {
    const int count = mtmd_audio_stream_step(stream, LLAMA_TOKEN_NULL);
    if (count < -1) return 1;
    if (count > 0) {
        const size_t values = (size_t) count * width;
        if (fwrite(mtmd_audio_stream_get_output_embd(stream), sizeof(float), values, stdout) != values) return 1;
    }
    fprintf(stderr, "stream-observation %d %lld %lld\n", count,
        (long long) mtmd_audio_stream_get_n_rows(stream),
        (long long) mtmd_audio_stream_get_n_rows_flushed(stream));
    return 0;
}

int main(int argc, char ** argv) {
    if (argc != 7) return 2;
    const size_t packet = strtoul(argv[4], NULL, 10);
    const int pause_at = atoi(argv[5]);
    if (!packet || packet > 1000000) return 2;
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    struct mtmd_context_params params = mtmd_context_params_default();
    params.n_threads = 1;
    params.use_gpu = false;
    params.warmup = false;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    mtmd_context * media = mtmd_init_from_file(argv[2], model, params);
    if (!media || !mtmd_support_audio_stream(media)) return 1;
    struct mtmd_audio_stream_params stream_params = mtmd_audio_stream_params_default();
    stream_params.step_ms = atoi(argv[6]);
    mtmd_audio_stream * stream = mtmd_audio_stream_init(media, stream_params);
    if (!stream) return 1;
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    llama_token begin, end;
    if (llama_tokenize(vocab, "<|audio>", 8, &begin, 1, false, true) != 1 ||
        llama_tokenize(vocab, "<audio|>", 8, &end, 1, false, true) != 1) return 1;
    const int width = llama_model_n_embd_inp(model);
    fprintf(stderr, "stream-metadata %d %d %d\n", width, begin, end);
    FILE * input = fopen(argv[3], "rb");
    float * pcm = malloc(packet * sizeof(float));
    if (!input || !pcm) return 1;
    for (int part = 0; ; part++) {
        const size_t count = fread(pcm, sizeof(float), packet, input);
        if (!count) break;
        if (mtmd_audio_stream_push(stream, pcm, count)) return 1;
        if (part == pause_at && mtmd_audio_stream_flush(stream, false)) return 1;
        if (emit(stream, width)) return 1;
    }
    if (ferror(input) || mtmd_audio_stream_flush(stream, true)) return 1;
    if (emit(stream, width) || emit(stream, width)) return 1;
    free(pcm);
    fclose(input);
    mtmd_audio_stream_free(stream);
    mtmd_free(media);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
