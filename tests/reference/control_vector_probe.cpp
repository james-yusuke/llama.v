#include "common.h"
#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 8) return 2;
    const int capacity = std::atoi(argv[3]);
    if (capacity < 3 || capacity > 65536) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const auto *vocab = llama_model_get_vocab(model);
    const int size = llama_vocab_n_tokens(vocab);
    const int stride = (size + 255) / 256;
    const int layers = llama_model_n_layer(model);
    const auto combined = common_control_vector_load({{0.75f, argv[4]}, {-0.5f, argv[5]}}, layers);
    if (combined.n_embd <= 0 || combined.data.empty()) return 1;
    std::vector<llama_token> tokens(capacity);
    const int count = llama_tokenize(vocab, argv[2], (int)std::strlen(argv[2]), tokens.data(),
                                     capacity, true, true);
    if (count <= 0 || count + 2 > capacity) return 1;
    std::printf("{\"tokens\":[");
    for (int i = 0; i < count; ++i) std::printf("%s%d", i ? "," : "", tokens[i]);
    std::printf("],\"stride\":%d,\"layers\":%d,\"cases\":[", stride, layers);
    const char *names[] = {"base", "all", "window", "switch", "terminal"};
    for (int mode = 0; mode < 5; ++mode) {
        auto cp = llama_context_default_params();
        cp.n_ctx = cp.n_batch = cp.n_ubatch = capacity;
        cp.n_threads = cp.n_threads_batch = 1;
        cp.type_k = cp.type_v = GGML_TYPE_F32;
        cp.offload_kqv = cp.op_offload = false;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        auto *ctx = llama_init_from_model(model, cp);
        if (!ctx) return 1;
        const auto set_vector = [&](int start, int end) {
            return llama_set_adapter_cvec(ctx, combined.data.data(), combined.data.size(),
                                          combined.n_embd, start, end);
        };
        if (mode == 1 && set_vector(1, layers) != 0) return 1;
        if (mode == 2 && set_vector(2, 2) != 0) return 1;
        if (mode == 4 && set_vector(layers, layers) != 0) return 1;
        std::printf("%s{\"name\":\"%s\",\"frames\":[", mode ? "," : "", names[mode]);
        for (int frame = 0; frame < 3; ++frame) {
            if (mode == 3 && frame == 1 && set_vector(1, layers) != 0) return 1;
            if (mode == 3 && frame == 2 && llama_set_adapter_cvec(ctx, nullptr, 0, 0, 0, 0) != 0) return 1;
            llama_token token = frame == 0 ? 0 : std::atoi(argv[5 + frame]);
            auto batch = frame == 0 ? llama_batch_get_one(tokens.data(), count)
                                    : llama_batch_get_one(&token, 1);
            if (llama_decode(ctx, batch) != 0) return 1;
            const float *logits = llama_get_logits_ith(ctx, -1);
            if (!logits) return 1;
            std::printf("%s[", frame ? "," : "");
            for (int i = 0; i < size; i += stride) {
                if (!std::isfinite(logits[i])) return 1;
                std::printf("%s%.9g", i ? "," : "", logits[i]);
            }
            std::printf("]");
        }
        std::printf("]}");
        llama_free(ctx);
    }
    std::puts("]}");
    llama_model_free(model);
    llama_backend_free();
}
