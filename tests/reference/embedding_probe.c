#include "llama.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 3 || argc > 5 || (argc >= 4 && strcmp(argv[3], "portable")) ||
        (argc == 5 && strcmp(argv[4], "mean"))) return 2;
    const bool mean_only = argc == 5;
    const int capacity = mean_only ? 1024 : 64;
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    if (argc >= 4) mp.use_extra_bufts = false;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    llama_token tokens[1024];
    int count = llama_tokenize(vocab, argv[2], (int)strlen(argv[2]), tokens, capacity, true, true);
    if (count < 1) return 1;
    const int dim = llama_model_n_embd_out(model);
    const char *names[] = {"none", "mean", "cls", "last"};
    printf("{\"tokens\":[");
    for (int i = 0; i < count; ++i) printf("%s%d", i ? "," : "", tokens[i]);
    if (argc >= 4) {
        printf("],\"eog\":[");
        const char *separator = "";
        for (llama_token id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
            if (llama_vocab_is_eog(vocab, id)) {
                printf("%s%d", separator, id);
                separator = ",";
            }
        }
    }
    printf("],\"cases\":[");
    const int first = mean_only ? LLAMA_POOLING_TYPE_MEAN : LLAMA_POOLING_TYPE_NONE;
    const int last  = mean_only ? LLAMA_POOLING_TYPE_MEAN : LLAMA_POOLING_TYPE_LAST;
    for (int p = first; p <= last; ++p) {
        struct llama_context_params cp = llama_context_default_params();
        cp.n_ctx = cp.n_batch = cp.n_ubatch = capacity;
        cp.n_threads = cp.n_threads_batch = 1;
        cp.type_k = cp.type_v = GGML_TYPE_F32;
        cp.offload_kqv = cp.op_offload = false;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.embeddings = true;
        cp.pooling_type = (enum llama_pooling_type)p;
        struct llama_context *ctx = llama_init_from_model(model, cp);
        if (!ctx || llama_decode(ctx, llama_batch_get_one(tokens, count)) != 0) return 1;
        printf("%s{\"pooling\":\"%s\",\"rows\":[", p == first ? "" : ",", names[p]);
        const int rows = p == LLAMA_POOLING_TYPE_NONE ? count : 1;
        for (int row = 0; row < rows; ++row) {
            const float *embedding = p == LLAMA_POOLING_TYPE_NONE
                ? llama_get_embeddings_ith(ctx, row)
                : llama_get_embeddings_seq(ctx, 0);
            if (!embedding) return 1;
            printf("%s[", row ? "," : "");
            for (int i = 0; i < dim; ++i) {
                if (!isfinite(embedding[i])) return 1;
                printf("%s%.9g", i ? "," : "", embedding[i]);
            }
            printf("]");
        }
        printf("]}");
        llama_free(ctx);
    }
    puts("]}");
    llama_model_free(model);
    llama_backend_free();
}
