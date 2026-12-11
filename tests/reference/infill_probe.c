#include "llama.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static llama_token literal_id(const struct llama_vocab * vocab, const char * text) {
    char piece[128];
    for (int id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
        const int size = llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, false);
        if (size == (int)strlen(text) && memcmp(piece, text, size) == 0) {
            return id;
        }
    }
    fprintf(stderr, "missing token for %s\n", text);
    exit(3);
}

static void print_candidates(const llama_token_data * data, size_t count) {
    putchar('[');
    for (size_t i = 0; i < count; ++i) {
        const llama_token_data token = data[i];
        const int masked = isinf(token.logit) && token.logit < 0;
        printf("%s{\"id\":%d,\"logit\":%.9g,\"probability\":%.9g,\"masked\":%s}",
               i ? "," : "", token.id, masked ? 0 : token.logit, token.p,
               masked ? "true" : "false");
    }
    putchar(']');
}

static void print_case(const struct llama_vocab * vocab, const char * name,
                       llama_token_data * data, size_t count) {
    printf("{\"name\":\"%s\",\"input\":", name);
    print_candidates(data, count);
    struct llama_sampler * infill = llama_sampler_init_infill(vocab);
    llama_token_data_array candidates = {data, count, -1, false};
    llama_sampler_apply(infill, &candidates);
    printf(",\"retained\":");
    print_candidates(candidates.data, candidates.size);
    struct llama_sampler * dist = llama_sampler_init_dist(42);
    llama_sampler_apply(dist, &candidates);
    printf(",\"selected\":%d}", candidates.data[candidates.selected].id);
    llama_sampler_free(dist);
    llama_sampler_free(infill);
}

static int run_completion(struct llama_model * model, const char * prompt) {
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    struct llama_context_params params = llama_context_default_params();
    params.n_ctx = params.n_batch = params.n_ubatch = 128;
    params.n_threads = params.n_threads_batch = 1;
    params.type_k = params.type_v = GGML_TYPE_F32;
    params.offload_kqv = params.op_offload = false;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    struct llama_context * ctx = llama_init_from_model(model, params);
    if (!ctx) {
        return 1;
    }
    llama_token tokens[128];
    int count = llama_tokenize(vocab, prompt, strlen(prompt), tokens, 128, true, true);
    if (count <= 0 || count > 96) {
        llama_free(ctx);
        return 1;
    }
    struct llama_sampler * sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(sampler, llama_sampler_init_top_k(8));
    llama_sampler_chain_add(sampler, llama_sampler_init_infill(vocab));
    llama_sampler_chain_add(sampler, llama_sampler_init_temp(0));
    llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
    printf("{\"context\":128,\"tokens\":[");
    for (int i = 0; i < count; ++i) {
        printf("%s%d", i ? "," : "", tokens[i]);
    }
    printf("],\"generated\":[");
    int result = 0;
    for (int step = 0; step < 32; ++step) {
        if (llama_decode(ctx, llama_batch_get_one(tokens, count)) != 0) {
            result = 1;
            break;
        }
        tokens[0] = llama_sampler_sample(sampler, ctx, -1);
        const bool ended = llama_vocab_is_eog(vocab, tokens[0]);
        printf("%s{\"id\":%d,\"ended\":%s}", step ? "," : "", tokens[0],
               ended ? "true" : "false");
        if (ended) {
            break;
        }
        count = 1;
    }
    puts("]}");
    llama_sampler_free(sampler);
    llama_free(ctx);
    return result;
}

int main(int argc, char ** argv) {
    if (argc != 2 && argc != 3) {
        return 2;
    }
    llama_backend_init();
    struct llama_model_params params = llama_model_default_params();
    params.vocab_only = argc == 2;
    params.n_gpu_layers = 0;
    struct llama_model * model = llama_model_load_from_file(argv[1], params);
    if (!model) {
        return 2;
    }
    if (argc == 3) {
        const int result = run_completion(model, argv[2]);
        llama_model_free(model);
        llama_backend_free();
        return result;
    }

    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    const llama_token eos = llama_vocab_eos(vocab);
    const llama_token eot = llama_vocab_eot(vocab);
    const llama_token prefix = literal_id(vocab, " a");
    const llama_token extension = literal_id(vocab, " and");
    const llama_token x = literal_id(vocab, "x");
    const llama_token y = literal_id(vocab, "y");
    const llama_token z = literal_id(vocab, "z");
    llama_token_data ends[] = {
        { x, 1.3f, 0 }, { eos, 0.8f, 0 }, { y, 0.27f, 0 }, { eot, -0.3f, 0 },
    };
    const size_t n_ends = eot >= 0 && eot != eos ? 4 : 3;
    llama_token_data shorter[] = {
        { prefix, 2.2f, 0 }, { y, -1.3f, 0 }, { extension, 1.8f, 0 }, { x, 1.6f, 0 },
    };
    llama_token_data longer[] = {
        { prefix, 1.8f, 0 }, { extension, 2.2f, 0 }, { x, 1.6f, 0 }, { z, -INFINITY, 0 },
    };
    llama_token_data diffuse[6];
    for (int i = 0; i < 6; ++i) {
        const char text[] = { 'a' + i, 0 };
        diffuse[i] = (llama_token_data){ literal_id(vocab, text), 1.0f - i * 0.005f, 0 };
    }
    llama_token_data refine[] = {
        { x, logf(0.58f), 0 }, { y, logf(0.21f), 0 },
        { z, logf(0.205f), 0 }, { eos, logf(0.005f), 0 },
    };

    printf("{\"fallback\":%d,\"cases\":[", eot >= 0 ? eot : eos);
    print_case(vocab, "end-token-priority", ends, n_ends);
    putchar(',');
    print_case(vocab, "merge-into-shorter-piece", shorter, 4);
    putchar(',');
    print_case(vocab, "merge-into-longer-piece", longer, 4);
    putchar(',');
    print_case(vocab, "fallback-when-text-is-diffuse", diffuse, 6);
    putchar(',');
    print_case(vocab, "refine-retained-text", refine, 4);
    puts("]}");
    llama_model_free(model);
    llama_backend_free();
}
