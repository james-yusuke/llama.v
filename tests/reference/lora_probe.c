#include "llama.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 6) return 2;
    const int capacity = atoi(argv[3]);
    if (capacity < 1 || capacity > 65536) return 2;
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    const int size = llama_vocab_n_tokens(vocab);
    const int stride = (size + 1023) / 1024;
    struct llama_adapter_lora *a = llama_adapter_lora_init(model, argv[4]);
    struct llama_adapter_lora *b = argv[5][0] ? llama_adapter_lora_init(model, argv[5]) : NULL;
    if (!a || (argv[5][0] && !b)) return 1;
    llama_token *tokens = malloc((size_t)capacity * sizeof(*tokens));
    if (!tokens) return 1;
    int count = llama_tokenize(vocab, argv[2], (int)strlen(argv[2]), tokens, capacity, true, true);
    if (count <= 0 || count + argc - 6 > capacity) return 1;
    printf("{\"tokens\":[");
    for (int i = 0; i < count; ++i) printf("%s%d", i ? "," : "", tokens[i]);
    printf("],\"stride\":%d,\"cases\":[", stride);
    const char *names[] = {"base", "positive", "negative", "combined"};
    for (int mask = 0; mask < (b ? 4 : 2); ++mask) {
        struct llama_context_params cp = llama_context_default_params();
        cp.n_ctx = cp.n_batch = cp.n_ubatch = capacity;
        cp.n_threads = cp.n_threads_batch = 1;
        cp.type_k = cp.type_v = GGML_TYPE_F32;
        cp.offload_kqv = cp.op_offload = false;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        struct llama_context *ctx = llama_init_from_model(model, cp);
        if (!ctx) return 1;
        size_t n = 0;
        struct llama_adapter_lora *adapters[2];
        float scales[2];
        if (mask & 1) {
            adapters[n] = a;
            scales[n++] = 0.6f;
        }
        if (mask & 2) {
            adapters[n] = b;
            scales[n++] = -0.35f;
        }
        if (llama_set_adapters_lora(ctx, adapters, n, scales) != 0) return 1;
        printf("%s{\"name\":\"%s\",\"frames\":[", mask ? "," : "", names[mask]);
        for (int frame = 6; frame <= argc; ++frame) {
            llama_token token = frame == 6 ? 0 : atoi(argv[frame - 1]);
            struct llama_batch batch = frame == 6
                ? llama_batch_get_one(tokens, count)
                : llama_batch_get_one(&token, 1);
            if (llama_decode(ctx, batch) != 0) return 1;
            const float *logits = llama_get_logits_ith(ctx, -1);
            if (!logits) return 1;
            printf("%s[", frame == 6 ? "" : ",");
            for (int i = 0; i < size; i += stride) {
                if (!isfinite(logits[i])) return 1;
                printf("%s%.9g", i ? "," : "", logits[i]);
            }
            printf("]");
        }
        printf("]}");
        llama_free(ctx);
    }
    puts("]}");
    free(tokens);
    if (b) llama_adapter_lora_free(b);
    llama_adapter_lora_free(a);
    llama_model_free(model);
    llama_backend_free();
}
