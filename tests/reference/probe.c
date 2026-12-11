#include "llama.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Test-only runner. Print the top 16 logits after the prompt and each
// reference token, so a port can replay the same inputs even if it diverges.
static int compare_scores(const void *a, const void *b) {
    const float x = ((const float *)a)[0], y = ((const float *)b)[0];
    if (x != y) return x > y ? -1 : 1;
    const float i = ((const float *)a)[1], j = ((const float *)b)[1];
    return (i > j) - (i < j);
}

int main(int argc, char **argv) {
    if (argc != 5 && (argc != 6 || strcmp(argv[5], "portable"))) return 2;
    int context = atoi(argv[3]), steps = atoi(argv[4]);
    if (context < 1 || context > 65536 || steps < 1 || steps >= context) return 2;
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    if (argc == 6) mp.use_extra_bufts = false;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = context;
    cp.n_batch = cp.n_ubatch = context < 1024 ? context : 1024;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.offload_kqv = cp.op_offload = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    int size = llama_vocab_n_tokens(vocab);
    float (*scores)[2] = malloc((size_t)size * sizeof(*scores));
    llama_token *tokens = malloc((size_t)context * sizeof(*tokens));
    if (!tokens || !scores) return 1;
    int count = llama_tokenize(vocab, argv[2], (int)strlen(argv[2]), tokens, context, true, true);
    if (count <= 0 || count + steps > context) return 1;
    printf("{\"tokens\":[");
    for (int i = 0; i < count; ++i) printf("%s%d", i ? "," : "", tokens[i]);
    printf("],\"eog\":[");
    int eog = 0;
    for (int i = 0; i < size; ++i) {
        if (llama_vocab_is_eog(vocab, i)) printf("%s%d", eog++ ? "," : "", i);
    }
    printf("],\"frames\":[");
    for (int s = 0; s < steps; ++s) {
        if (llama_decode(ctx, llama_batch_get_one(tokens, count)) != 0) return 1;
        const float *logits = llama_get_logits_ith(ctx, -1);
        if (!logits) return 1;
        for (int i = 0; i < size; ++i) {
            if (!isfinite(logits[i])) return 1;
            scores[i][0] = logits[i];
            scores[i][1] = (float)i;
        }
        qsort(scores, size, sizeof(*scores), compare_scores);
        tokens[0] = (llama_token)scores[0][1];
        printf("%s{\"next\":%d,\"scores\":[", s ? "," : "", tokens[0]);
        for (int i = 0; i < 16 && i < size; ++i) {
            printf("%s{\"id\":%d,\"logit\":%.9g}", i ? "," : "", (int)scores[i][1], scores[i][0]);
        }
        printf("]}");
        if (llama_vocab_is_eog(vocab, tokens[0])) break;
        count = 1;
    }
    puts("]}");
    free(scores);
    free(tokens);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
