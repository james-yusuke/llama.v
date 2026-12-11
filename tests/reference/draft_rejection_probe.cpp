#include "common.h"
#include "llama.h"
#include "sampling.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto model = std::unique_ptr<llama_model, decltype(&llama_model_free)>(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model) return 1;
    const auto *vocab = llama_model_get_vocab(model.get());
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 64;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.offload_kqv = cp.op_offload = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto context = std::unique_ptr<llama_context, decltype(&llama_free)>(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!context) return 1;
    std::vector<llama_token> tokens(64);
    int count = llama_tokenize(vocab, argv[2], (int)std::strlen(argv[2]), tokens.data(), 64, true, true);
    if (count <= 0) return 1;
    tokens.resize(count);
    auto batch = common_batch_get_one(context.get(), tokens);
    if (llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) return 1;

    common_params_sampling cfg;
    cfg.seed = 42;
    cfg.top_k = 10;
    cfg.temp = 0.8f;
    cfg.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };
    cfg.backend_sampling = false;
    auto target = std::unique_ptr<common_sampler, decltype(&common_sampler_free)>(
        common_sampler_init(model.get(), cfg), common_sampler_free);
    auto inspect = std::unique_ptr<common_sampler, decltype(&common_sampler_free)>(
        common_sampler_init(model.get(), cfg), common_sampler_free);
    if (!target || !inspect) return 1;
    common_sampler_sample(inspect.get(), context.get(), -1);
    const auto *candidates = common_sampler_get_candidates(inspect.get(), true);
    if (candidates->size < 7) return 1;
    const std::vector<llama_token_data> q = {
        { candidates->data[0].id, 0, 0.15f },
        { candidates->data[2].id, 0, 0.20f },
        { candidates->data[6].id, 0, 0.50f },
        { llama_vocab_n_tokens(vocab) - 1, 0, 0.15f },
    };
    std::printf("{\"seed\":%u,\"temperature\":%.9g,\"top_k\":%d,\"tokens\":[",
                cfg.seed, cfg.temp, cfg.top_k);
    for (size_t i = 0; i < tokens.size(); ++i) std::printf("%s%d", i ? "," : "", tokens[i]);
    std::printf("],\"probabilities\":[");
    for (size_t i = 0; i < q.size(); ++i) {
        std::printf("%s{\"id\":%d,\"probability\":%.9g}", i ? "," : "", q[i].id, q[i].p);
    }
    std::printf("],\"trials\":[");
    for (int i = 0; i < 24; ++i) {
        llama_token proposal = q[i % q.size()].id;
        // Reuse the same position in the bonus slot to keep this trace
        // about sampling rather than context evolution.
        auto output = common_sampler_sample_and_accept_n_rejection(target.get(), context.get(),
            {-1, -1}, {proposal}, {q}, true);
        std::printf("%s{\"proposal\":%d,\"tokens\":[", i ? "," : "", proposal);
        for (size_t j = 0; j < output.size(); ++j) std::printf("%s%d", j ? "," : "", output[j]);
        std::printf("]}");
    }
    std::puts("]}");
    inspect.reset();
    target.reset();
    context.reset();
    model.reset();
    llama_backend_free();
}
