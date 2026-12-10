#include "llama.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Replay exact token pieces, including byte fallback pieces that split UTF-8.
int main(int argc, char **argv) {
    if (argc < 4) return 2;
    llama_backend_init();
    struct llama_model_params params = llama_model_default_params();
    params.vocab_only = true;
    struct llama_model *model = llama_model_load_from_file(argv[1], params);
    if (!model) return 1;
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    struct llama_sampler *grammar = llama_sampler_init_grammar(vocab, argv[2], argv[3]);
    if (!grammar) return 1;
    const int size = llama_vocab_n_tokens(vocab);
    llama_token_data *data = malloc((size_t)size * sizeof(*data));
    if (!data) return 1;
    printf("[");
    for (int frame = 4; frame <= argc; ++frame) {
        for (int id = 0; id < size; ++id) data[id] = (llama_token_data){id, 1.0f, 0.0f};
        llama_token_data_array candidates = {data, (size_t)size, -1, false};
        llama_sampler_apply(grammar, &candidates);
        int count = 0, next = -1;
        printf("%s{\"allowed\":[", frame == 4 ? "" : ",");
        for (int id = 0; id < size; ++id) {
            if (!isfinite(data[id].logit)) continue;
            printf("%s%d", count++ ? "," : "", id);
            if (frame < argc && next < 0) {
                char piece[128];
                int len = llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, true);
                size_t expected = strlen(argv[frame]);
                if (len >= 0 && (size_t)len == expected && memcmp(piece, argv[frame], expected) == 0) {
                    next = id;
                }
            }
        }
        if (frame < argc) {
            if (next == -1) {
                fprintf(stderr, "reference grammar rejected requested piece at frame %d\n", frame - 4);
                return 1;
            }
            llama_sampler_accept(grammar, next);
        }
        printf("],\"next\":%d}", next);
    }
    puts("]");
    free(data);
    llama_sampler_free(grammar);
    llama_model_free(model);
    llama_backend_free();
}
