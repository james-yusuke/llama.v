#include "speculative.h"

#include <cstdio>

static void print_tokens(const llama_tokens & tokens) {
    std::putchar('[');
    for (size_t i = 0; i < tokens.size(); ++i) {
        std::printf("%s%d", i ? "," : "", tokens[i]);
    }
    std::putchar(']');
}

static void print_result(common_speculative * spec, const llama_tokens & history,
                         bool begin, int accept, llama_seq_id sequence = 0) {
    llama_tokens prefix(history.begin(), history.end() - 1);
    if (begin) {
        common_speculative_begin(spec, sequence, prefix);
    }
    llama_tokens result;
    auto & params = common_speculative_get_draft_params(spec, sequence);
    params.drafting = true;
    params.pos0 = prefix.size();
    params.id_last = history.back();
    params.prompt = &prefix;
    params.result = &result;
    common_speculative_draft(spec);

    std::printf("{\"sequence\":%d,\"begin\":%s,\"accept\":%d,\"history\":",
                sequence, begin ? "true" : "false", accept);
    print_tokens(history);
    std::printf(",\"draft\":");
    print_tokens(result);
    std::putchar('}');

    if (accept >= 0 && !result.empty()) {
        common_speculative_accept(spec, sequence, accept);
    }
}

static common_speculative_ptr print_case(const char * name, const common_params_speculative_ngram_mod & config,
                                         uint32_t sequences = 1) {
    std::printf("{\"name\":\"%s\",\"n_match\":%d,\"n_max\":%d,\"n_min\":%d,\"sequences\":%u,\"steps\":[",
                name, config.n_match, config.n_max, config.n_min, sequences);
    common_params_speculative options;
    options.types = {COMMON_SPECULATIVE_TYPE_NGRAM_MOD};
    options.ngram_mod = config;
    return common_speculative_ptr(common_speculative_init(options, sequences));
}

int main() {
    std::printf("{\"cases\":[");
    {
        auto spec = print_case("chained-draft-and-rejection-reset", {2, 4, 1});
        const llama_tokens history{99, 1, 2, 3, 1, 2, 3, 1, 2};
        for (int i = 0; i < 6; ++i) {
            if (i > 0) {
                std::putchar(',');
            }
            print_result(spec.get(), history, i == 0, 0);
        }
        std::putchar(',');
        print_result(spec.get(), history, true, 4);
        std::printf("]},");
    }
    {
        auto spec = print_case("chunked-update", {2, 3, 1});
        print_result(spec.get(), {5, 6}, true, -1);
        llama_tokens history;
        for (int i = 0; i < 13; ++i) {
            history.insert(history.end(), {5, 6, 7});
        }
        history.insert(history.end(), {5, 6});
        std::putchar(',');
        print_result(spec.get(), history, false, 3);
        std::printf("]},");
    }
    {
        auto spec = print_case("minimum-on-miss", {2, 6, 4});
        print_result(spec.get(), {7, 8, 9, 0, 7, 8}, true, -1);
        std::printf("]},");
    }
    {
        auto spec = print_case("collision-overwrites-token", {1, 1, 1});
        print_result(spec.get(), {7, 31, 4194311, 41, 55, 7}, true, 1);
        std::printf("]},");
    }
    {
        auto spec = print_case("shared-index-independent-feedback", {2, 4, 1}, 2);
        const llama_tokens first{99, 1, 2, 3, 1, 2, 3, 1, 2};
        const llama_tokens second{77, 1, 2};
        for (int i = 0; i < 5; ++i) {
            if (i > 0) {
                std::putchar(',');
            }
            print_result(spec.get(), first, i == 0, 0, 0);
            if (i < 4) {
                std::putchar(',');
                print_result(spec.get(), second, i == 0, 0, 1);
            }
        }
        std::putchar(',');
        print_result(spec.get(), second, false, -1, 1);
        std::putchar(',');
        print_result(spec.get(), first, true, 4, 0);
        std::putchar(',');
        print_result(spec.get(), second, false, 4, 1);
        std::printf("]}");
    }
    std::puts("]}");
}
