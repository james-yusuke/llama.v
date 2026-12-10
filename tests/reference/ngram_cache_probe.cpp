#include "ngram-cache.h"
#include "speculative.h"

#include <cstdio>
#include <filesystem>
#include <fstream>

struct record {
    llama_tokens key;
    common_ngram_cache_part counts;
};

struct observation {
    bool begin;
    llama_tokens history;
};

static void write_cache(const std::string & path, std::initializer_list<record> records) {
    common_ngram_cache table;
    for (const auto & row : records) {
        table.emplace(common_ngram(row.key.data(), row.key.size()), row.counts);
    }
    common_ngram_cache_save(table, path);
}

static void print_hex(const std::string & path) {
    std::ifstream file(path, std::ios::binary);
    std::putchar('"');
    for (int byte; (byte = file.get()) != EOF;) {
        std::printf("%02x", byte);
    }
    std::putchar('"');
}

static void print_tokens(const llama_tokens & tokens) {
    std::putchar('[');
    for (size_t i = 0; i < tokens.size(); ++i) {
        std::printf("%s%d", i ? "," : "", tokens[i]);
    }
    std::putchar(']');
}

static void print_case(const std::filesystem::path & directory, const char * name,
                       std::initializer_list<record> corpus, std::initializer_list<record> prior,
                       std::initializer_list<observation> steps) {
    const auto static_path = (directory / (std::string(name) + ".static")).string();
    const auto dynamic_path = (directory / (std::string(name) + ".dynamic")).string();
    std::printf("{\"name\":\"%s\",\"corpus\":", name);
    if (corpus.size() != 0) {
        write_cache(static_path, corpus);
    }
    print_hex(static_path);
    std::printf(",\"prior\":");
    if (prior.size() != 0) {
        write_cache(dynamic_path, prior);
    }
    print_hex(dynamic_path);

    common_params_speculative options;
    options.types = {COMMON_SPECULATIVE_TYPE_NGRAM_CACHE};
    options.ngram_cache.lookup_cache_static = corpus.size() ? static_path : "";
    options.ngram_cache.lookup_cache_dynamic = dynamic_path;
    common_speculative_ptr spec(common_speculative_init(options, 1));
    std::printf(",\"steps\":[");
    bool first = true;
    for (const auto & step : steps) {
        llama_tokens prefix(step.history.begin(), step.history.end() - 1);
        if (step.begin) {
            common_speculative_begin(spec.get(), 0, prefix);
        }
        llama_tokens result;
        auto & params = common_speculative_get_draft_params(spec.get(), 0);
        params.drafting = true;
        params.pos0 = prefix.size();
        params.id_last = step.history.back();
        params.prompt = &prefix;
        params.result = &result;
        common_speculative_draft(spec.get());
        std::printf("%s{\"begin\":%s,\"history\":", first ? "" : ",", step.begin ? "true" : "false");
        print_tokens(step.history);
        std::printf(",\"draft\":");
        print_tokens(result);
        std::putchar('}');
        first = false;
    }
    spec.reset();
    std::printf("],\"merged\":");
    print_hex(dynamic_path);
    std::putchar('}');
}

int main(int argc, char ** argv) {
    if (argc == 3 && std::string(argv[1]) == "--read") {
        const auto cache = common_ngram_cache_load(argv[2]);
        std::printf("%zu\n", cache.size());
        return 0;
    }
    if (argc != 2) {
        return 2;
    }
    const std::filesystem::path directory(argv[1]);
    std::puts("{\"cases\":[");
    print_case(directory, "incremental-context", {}, {}, {
        {true, {9, 1, 2, 3, 4, 5, 6, 9, 1, 2, 3, 4}},
        {false, {9, 1, 2, 3, 4, 5, 6, 9, 1, 2, 3, 4, 5, 6}},
    });
    std::putchar(',');
    print_case(directory, "static-bias-breaks-context-tie", {
        {{1, 2}, {{3, 10}, {8, 1}}},
    }, {}, {
        {true, {9, 1, 2, 8, 9, 1, 2, 3, 1, 2}},
    });
    std::putchar(',');
    print_case(directory, "dynamic-before-static", {
        {{1, 2}, {{8, 2}}},
        {{11, 12}, {{13, 2}}},
    }, {
        {{20, 21, 1, 2}, {{5, 3}, {7, 1}}},
        {{8, 11, 12, 13}, {{17, 1}}},
    }, {
        {true, {20, 21, 1, 2}},
        {true, {8, 11, 12, 13}},
    });
    std::putchar(',');
    print_case(directory, "static-fallback", {
        {{11, 12}, {{13, 2}, {14, 1}}},
        {{12, 13}, {{15, 2}}},
    }, {}, {
        {true, {4, 5, 11, 12}},
    });
    std::puts("]}");
}
