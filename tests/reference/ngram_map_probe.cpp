#include "ngram-map.h"

#include <cstdio>
#include <initializer_list>

struct step {
    int begin;
    llama_tokens history;
    int accept = -1;
};

static void print_tokens(const llama_tokens & tokens) {
    std::putchar('[');
    for (size_t i = 0; i < tokens.size(); ++i) {
        std::printf("%s%d", i ? "," : "", tokens[i]);
    }
    std::putchar(']');
}

static void print_case(const char * name, common_ngram_map map,
                       std::initializer_list<step> steps) {
    std::printf("{\"name\":\"%s\",\"size_n\":%u,\"size_m\":%u,\"min_hits\":%u,\"key_only\":%s,\"steps\":[",
                name, map.size_key, map.size_value, map.min_hits, map.key_only ? "true" : "false");
    bool first = true;
    for (const auto & action : steps) {
        llama_tokens prefix(action.history.begin(), action.history.end() - 1);
        if (action.begin >= 0) {
            common_ngram_map_begin(map, llama_tokens(prefix.begin(), prefix.begin() + action.begin));
        }
        llama_tokens draft;
        common_ngram_map_draft(map, prefix, action.history.back(), draft);
        if (action.accept >= 0) {
            common_ngram_map_accept(map, action.accept);
        }
        std::printf("%s{\"begin\":%d,\"accept\":%d,\"history\":", first ? "" : ",",
                    action.begin, action.accept);
        print_tokens(action.history);
        std::printf(",\"draft\":");
        print_tokens(draft);
        std::putchar('}');
        first = false;
    }
    std::printf("]}");
}

int main() {
    std::printf("{\"cases\":[");
    print_case("key-only-feedback", {2, 2, true, 50}, {
        {4,  {99, 7, 8, 31, 32}},
        {8,  {99, 7, 8, 31, 32, 0, 0, 7, 8}, 1},
        {-1, {99, 7, 8, 31, 32, 0, 0, 7, 8, 99, 7, 8}, 0},
        {-1, {99, 7, 8, 31, 32, 0, 0, 7, 8, 99, 7, 8, 99, 7, 8}},
    });
    std::putchar(',');
    print_case("four-values-hit-threshold-and-shrink", {2, 2, false, 2}, {
        {22, {99, 5, 6, 11, 12, 0, 5, 6, 11, 12, 0, 5, 6, 11, 12, 0, 5, 6, 21, 22, 0, 5, 6}},
        {-1, {99, 5, 6, 11, 12, 0, 5, 6, 11, 12, 0, 5, 6, 11, 12, 0, 5, 6, 21, 22, 0, 5, 6, 99, 5, 6}, 1},
        {-1, {99, 5, 6, 11, 12, 0, 5, 6, 11, 12, 0, 5, 6, 11, 12, 0, 5, 6, 21, 22, 0, 5, 6, 99, 5, 6, 99, 5, 6}},
        {9,  {99, 5, 6, 11, 12, 0, 5, 6, 99, 5, 6}, 1},
        {-1, {99, 5, 6, 11, 12, 0, 5, 6, 99, 5, 6, 99, 5, 6}},
    });
    std::putchar(',');
    print_case("four-values-without-a-dominant-continuation", {2, 2, false, 1}, {
        {18, {99, 5, 6, 11, 12, 0, 5, 6, 21, 22, 0, 5, 6, 41, 42, 0, 0, 5, 6}},
        {-1, {99, 5, 6, 11, 12, 0, 5, 6, 21, 22, 0, 5, 6, 41, 42, 0, 0, 5, 6, 99, 5, 6}},
    });
    std::putchar(',');
    print_case("four-values-feedback", {2, 2, false, 1}, {
        {11, {99, 5, 6, 11, 12, 0, 5, 6, 11, 12, 5, 6}, 1},
        {-1, {99, 5, 6, 11, 12, 0, 5, 6, 11, 12, 5, 6, 99, 5, 6}, 0},
        {-1, {99, 5, 6, 11, 12, 0, 5, 6, 11, 12, 5, 6, 99, 5, 6, 99, 5, 6}},
    });
    std::putchar(',');
    print_case("collision", {1, 2, true, 1}, {
        {12, {90, 7, 31, 32, 1, 262151, 41, 42, 3, 2, 1, 0, 7}, 2},
        {-1, {90, 7, 31, 32, 1, 262151, 41, 42, 3, 2, 1, 0, 7, 90, 7}},
        {-1, {90, 7, 31, 32, 1, 262151, 41, 42, 3, 2, 1, 0, 7, 90, 7, 262151}},
    });
    std::puts("]}");
}
