#include "ngram-map.h"

#include <cstdio>

struct observation {
    const char * name;
    common_ngram_simple_config config;
    llama_tokens history;
};

static void print_tokens(const llama_tokens & tokens) {
    std::putchar('[');
    for (size_t i = 0; i < tokens.size(); ++i) {
        std::printf("%s%d", i ? "," : "", tokens[i]);
    }
    std::putchar(']');
}

int main() {
    const observation samples[] = {
        {"short", {2, 3}, {1, 2, 1, 2, 3}},
        {"only-at-zero", {2, 3}, {5, 6, 7, 8, 9, 10, 11, 12, 13, 5, 6}},
        {"latest", {2, 3}, {1, 5, 6, 7, 8, 9, 5, 6, 13, 14, 15, 16, 5, 6}},
        {"latest-too-short", {3, 4}, {1, 7, 7, 7, 11, 12, 13, 14, 0, 4, 9, 3, 7, 7, 7, 7, 7}},
        {"truncate-at-history-tail", {2, 8}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 5, 6, 17, 18, 19, 5, 6}},
        {"no-match", {1, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9}},
    };
    std::printf("{\"cases\":[");
    for (size_t i = 0; i < sizeof(samples) / sizeof(samples[0]); ++i) {
        const auto & sample = samples[i];
        llama_tokens prefix(sample.history.begin(), sample.history.end() - 1);
        const auto draft = common_ngram_simple_draft(sample.config, prefix, sample.history.back());
        std::printf("%s{\"name\":\"%s\",\"size_n\":%u,\"size_m\":%u,\"history\":",
                    i ? "," : "", sample.name, sample.config.size_ngram, sample.config.size_mgram);
        print_tokens(sample.history);
        std::printf(",\"draft\":");
        print_tokens(draft);
        std::putchar('}');
    }
    std::puts("]}");
}
