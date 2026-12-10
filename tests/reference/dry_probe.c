#include "llama.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_tokens(const llama_token * tokens, int count) {
    putchar('[');
    for (int i = 0; i < count; ++i) {
        printf("%s%d", i ? "," : "", tokens[i]);
    }
    putchar(']');
}

static llama_token literal_id(const struct llama_vocab * vocab, const char * text) {
    char piece[128];
    for (int id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
        const int size = llama_detokenize(vocab, &id, 1, piece, sizeof(piece), false, true);
        if (size == (int)strlen(text) && memcmp(piece, text, size) == 0) {
            return id;
        }
    }
    fprintf(stderr, "missing token for %s\n", text);
    exit(3);
}

static float input_logit(int token, int preferred) {
    return token == preferred ? 9.0f : (token % 17) * 0.25f - 2.0f;
}

static void print_case(const struct llama_vocab * vocab, const char * name, const llama_token * history,
                       int count, int window, float base, int preferred, const char * breaker) {
    const float multiplier = 1.5f;
    const int allowed = 2;
    struct llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, llama_sampler_init_dry(vocab, multiplier, base, allowed, window,
                                                         breaker ? &breaker : NULL, breaker ? 1 : 0));
    llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    for (int i = 0; i < count; ++i) {
        llama_sampler_accept(chain, history[i]);
    }

    const int n_vocab = llama_vocab_n_tokens(vocab);
    llama_token_data * data = calloc(n_vocab, sizeof(*data));
    if (!data) {
        exit(4);
    }
    for (int i = 0; i < n_vocab; ++i) {
        data[i] = (llama_token_data){i, input_logit(i, preferred), 0.0f};
    }
    llama_token_data_array candidates = {data, n_vocab, -1, false};
    llama_sampler_apply(chain, &candidates);
    printf("{\"name\":\"%s\",\"history\":", name);
    print_tokens(history, count);
    printf(",\"multiplier\":%g,\"base\":%g,\"allowed_length\":%d,\"last_n\":%d,"
           "\"preferred\":%d,\"selected\":%d,\"breaker\":\"%s\",\"penalties\":[",
           multiplier, base, allowed, window, preferred,
           candidates.data[candidates.selected].id, breaker ? breaker : "");
    bool first = true;
    for (int i = 0; i < n_vocab; ++i) {
        const llama_token_data token = candidates.data[i];
        if (token.logit != input_logit(token.id, preferred)) {
            printf("%s{\"id\":%d,\"logit\":%.9g}", first ? "" : ",", token.id, token.logit);
            first = false;
        }
    }
    printf("]}");
    free(data);
    llama_sampler_free(chain);
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        return 2;
    }
    llama_backend_init();
    struct llama_model_params params = llama_model_default_params();
    params.vocab_only = true;
    struct llama_model * model = llama_model_load_from_file(argv[1], params);
    if (!model) {
        return 2;
    }
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    const llama_token repeat[] = {5, 6, 7, 5, 6, 7, 5, 6};
    printf("{\"cases\":[");
    print_case(vocab, "repeated-suffix", repeat, 8, 64, 1.75f, 7, NULL);
    putchar(',');
    print_case(vocab, "history-window", repeat, 8, 4, 1.75f, 7, NULL);
    putchar(',');
    const llama_token colon = literal_id(vocab, ":");
    const llama_token exempt[] = {5, 6, colon, 5, 6};
    print_case(vocab, "single-token-breaker", exempt, 5, 64, 1.75f, colon, ":");
    putchar(',');

    llama_token tail[20];
    const int tail_len = llama_tokenize(vocab, "one", 3, tail, 20, false, false);
    if (tail_len <= 0) {
        return 3;
    }
    llama_token history[128];
    int size = 0;
    for (int repeat = 0; repeat < 2; ++repeat) {
        history[size++] = 5;
        history[size++] = 6;
        history[size++] = 7;
        history[size++] = colon;
        for (int i = 0; i < tail_len; ++i) {
            history[size++] = tail[i];
        }
    }
    history[size++] = 5;
    history[size++] = 6;
    print_case(vocab, "before-multi-token-breaker", history, size, 64, 1.75f, 7, NULL);
    putchar(',');
    print_case(vocab, "multi-token-breaker", history, size, 64, 1.75f, 7, ":one");
    puts("]}");
    llama_model_free(model);
    llama_backend_free();
}
