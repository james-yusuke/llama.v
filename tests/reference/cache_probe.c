#include "llama.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int write_scores(const float *logits, int vocab_size) {
    enum { count = 16 };
    int ids[count];
    for (int i = 0; i < count; ++i) ids[i] = -1;
    for (int id = 0; id < vocab_size; ++id) {
        if (!isfinite(logits[id])) return 1;
        for (int i = 0; i < count; ++i) {
            if (ids[i] < 0 || logits[id] > logits[ids[i]]) {
                for (int j = count - 1; j > i; --j) ids[j] = ids[j - 1];
                ids[i] = id;
                break;
            }
        }
    }
    printf(",\"next\":%d,\"scores\":[", ids[0]);
    for (int i = 0; i < count && ids[i] >= 0; ++i) {
        printf("%s{\"id\":%d,\"logit\":%.9g}", i ? "," : "", ids[i], logits[ids[i]]);
    }
    printf("]");
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 6) return 2;
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    // Keep the quantized reference independent of architecture-specific repacking.
    mp.use_extra_bufts = false;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = atoi(argv[3]);
    cp.n_batch = cp.n_ubatch = 64;
    cp.n_seq_max = 2;
    cp.n_rs_seq = atoi(argv[4]);
    cp.n_threads = cp.n_threads_batch = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.offload_kqv = cp.op_offload = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.kv_unified = cp.swa_full = true;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    llama_memory_t memory = llama_get_memory(ctx);
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    llama_token tokens[64];
    const int n_tokens = llama_tokenize(vocab, argv[2], (int)strlen(argv[2]), tokens, 64, true, true);
    if (n_tokens < 1) return 1;
    struct llama_batch batch = llama_batch_init(64, 0, 2);
    printf("{\"tokens\":[");
    for (int i = 0; i < n_tokens; ++i) printf("%s%d", i ? "," : "", tokens[i]);
    printf("],\"frames\":[");
    for (int i = 5; i < argc; ++i) {
        char operation[16];
        int id, start, end, argument;
        if (sscanf(argv[i], "%15[^:]:%d:%d:%d:%d", operation, &id, &start, &end, &argument) != 5) return 2;
        const bool shared = strcmp(operation, "prefill-shared") == 0 || strcmp(operation, "decode-shared") == 0;
        const bool chunk = strcmp(operation, "chunk") == 0;
        const bool output = strcmp(operation, "decode") == 0 || strcmp(operation, "decode-shared") == 0;
        int position = -1;
        if (output || shared || chunk || strcmp(operation, "prefill") == 0) {
            position = llama_memory_seq_pos_max(memory, id) + 1;
            if (chunk && (start < 0 || end <= start || end > n_tokens)) return 2;
            batch.n_tokens = chunk ? end - start : output ? 1 : n_tokens;
            for (int j = 0; j < batch.n_tokens; ++j) {
                batch.token[j] = output ? argument : tokens[chunk ? start + j : j];
                batch.pos[j] = position + j;
                batch.n_seq_id[j] = shared ? 2 : 1;
                batch.seq_id[j][0] = id;
                if (shared) batch.seq_id[j][1] = start;
                batch.logits[j] = output;
            }
            if (llama_decode(ctx, batch) != 0) return 1;
        } else if (strcmp(operation, "remove") == 0) {
            if (!llama_memory_seq_rm(memory, id, start, end)) return 1;
        } else if (strcmp(operation, "rewind") == 0 || strcmp(operation, "reject-rewind") == 0) {
            const int from = llama_memory_seq_pos_max(memory, id) + 1 - start;
            const bool expected = strcmp(operation, "rewind") == 0;
            if (from < 1 || llama_memory_seq_rm(memory, id, from, -1) != expected) {
                fprintf(stderr, "unexpected rollback result for %s\n", argv[i]);
                return 1;
            }
        } else if (strcmp(operation, "share") == 0) {
            llama_memory_seq_cp(memory, id, argument, start, end);
        } else if (strcmp(operation, "keep") == 0) {
            llama_memory_seq_keep(memory, id);
        } else if (strcmp(operation, "shift") == 0) {
            if (!llama_memory_can_shift(memory)) return 1;
            llama_memory_seq_add(memory, id, start, end, argument);
        } else if (strcmp(operation, "divide") == 0) {
            if (!llama_memory_can_shift(memory)) return 1;
            llama_memory_seq_div(memory, id, start, end, argument);
        } else {
            return 2;
        }
        printf("%s{\"bounds\":[[%d,%d],[%d,%d]]", i == 5 ? "" : ",",
               llama_memory_seq_pos_min(memory, 0), llama_memory_seq_pos_max(memory, 0),
               llama_memory_seq_pos_min(memory, 1), llama_memory_seq_pos_max(memory, 1));
        if (output) {
            const float *logits = llama_get_logits_ith(ctx, -1);
            printf(",\"position\":%d", position);
            if (!logits || write_scores(logits, llama_vocab_n_tokens(vocab))) return 1;
        }
        printf("}");
    }
    puts("]}");
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
