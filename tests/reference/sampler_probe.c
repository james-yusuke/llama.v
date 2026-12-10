#include "llama.h"
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum stage {
    PENALTIES, TOP_N_SIGMA, TOP_K, TYPICAL, TOP_P, MIN_P, XTC, TEMPERATURE,
};

static const char *const stage_names[] = {
    "penalties", "top_n_sigma", "top_k", "typical", "top_p", "min_p", "xtc", "temperature",
};

struct config {
    uint32_t seed;
    int top_k, min_keep, repeat_last_n;
    float top_p, min_p, typical_p, top_n_sigma, temperature, dynamic_range, dynamic_exponent;
    float xtc_probability, xtc_threshold, repeat_penalty, frequency_penalty, presence_penalty;
    int bias_token;
    float bias;
    int mirostat;
    float mirostat_tau, mirostat_eta;
};

static struct llama_sampler *create_stage(enum stage type, const struct config *p) {
    switch (type) {
        case PENALTIES:
            return llama_sampler_init_penalties(64, p->repeat_last_n, p->repeat_penalty,
                                                p->frequency_penalty, p->presence_penalty);
        case TOP_N_SIGMA: return llama_sampler_init_top_n_sigma(p->top_n_sigma);
        case TOP_K:       return llama_sampler_init_top_k(p->top_k);
        case TYPICAL:     return llama_sampler_init_typical(p->typical_p, p->min_keep);
        case TOP_P:       return llama_sampler_init_top_p(p->top_p, p->min_keep);
        case MIN_P:       return llama_sampler_init_min_p(p->min_p, p->min_keep);
        case XTC:         return llama_sampler_init_xtc(p->xtc_probability, p->xtc_threshold,
                                                        p->min_keep, p->seed);
        case TEMPERATURE: return llama_sampler_init_temp_ext(p->temperature, p->dynamic_range,
                                                            p->dynamic_exponent);
    }
    return NULL;
}

static void print_options(const struct config *p, const enum stage *stages, size_t n_stages) {
    printf("{\"seed\":%u,\"top_k\":%d,\"min_keep\":%d,\"repeat_last_n\":%d,",
           p->seed, p->top_k, p->min_keep, p->repeat_last_n);
    printf("\"top_p\":%.9g,\"min_p\":%.9g,\"typical_p\":%.9g,\"top_n_sigma\":%.9g,",
           p->top_p, p->min_p, p->typical_p, p->top_n_sigma);
    printf("\"temperature\":%.9g,\"dynamic_range\":%.9g,\"dynamic_exponent\":%.9g,",
           p->temperature, p->dynamic_range, p->dynamic_exponent);
    printf("\"xtc_probability\":%.9g,\"xtc_threshold\":%.9g,\"repeat_penalty\":%.9g,",
           p->xtc_probability, p->xtc_threshold, p->repeat_penalty);
    printf("\"mirostat\":%d,\"mirostat_tau\":%.9g,\"mirostat_eta\":%.9g,",
           p->mirostat, p->mirostat_tau, p->mirostat_eta);
    printf("\"frequency_penalty\":%.9g,\"presence_penalty\":%.9g,\"order\":[",
           p->frequency_penalty, p->presence_penalty);
    for (size_t i = 0; i < n_stages; ++i) {
        printf("%s\"%s\"", i ? "," : "", stage_names[stages[i]]);
    }
    printf("],\"logit_bias\":{");
    if (p->bias_token >= 0) printf("\"%d\":%.9g", p->bias_token, p->bias);
    printf("}}");
}

static void compare_case(const char *name, const struct config *p,
                         const enum stage *stages, size_t n_stages) {
    struct llama_sampler *chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (p->bias_token >= 0) {
        const llama_logit_bias bias = {p->bias_token, p->bias};
        llama_sampler_chain_add(chain, llama_sampler_init_logit_bias(64, 1, &bias));
    }
    for (size_t i = 0; i < n_stages; ++i) {
        llama_sampler_chain_add(chain, create_stage(stages[i], p));
    }
    if (p->mirostat == 1) {
        llama_sampler_chain_add(chain, llama_sampler_init_mirostat(9, p->seed, p->mirostat_tau, p->mirostat_eta, 100));
    } else if (p->mirostat == 2) {
        llama_sampler_chain_add(chain, llama_sampler_init_mirostat_v2(p->seed, p->mirostat_tau, p->mirostat_eta));
    } else {
        llama_sampler_chain_add(chain, llama_sampler_init_dist(p->seed));
    }
    const llama_token prompt[] = {2, 4, 2, 1};
    const int warmup = strcmp(name, "singleton") == 0 ? 320 : 0;
    printf("{\"name\":\"%s\",\"options\":", name);
    print_options(p, stages, n_stages);
    printf(",\"prompt\":[2,4,2,1],\"warmup\":%d,\"frames\":[", warmup);
    for (size_t i = 0; i < sizeof(prompt)/sizeof(prompt[0]); ++i) {
        llama_sampler_accept(chain, prompt[i]);
    }
    for (int i = 0; i < warmup; ++i) {
        llama_token_data single = {0, 0.0f, 0.0f};
        llama_token_data_array candidates = {&single, 1, -1, false};
        llama_sampler_apply(chain, &candidates);
    }
    for (int frame = 0; frame < 6; ++frame) {
        const float baseline[] = {-2.2f, 0.91f, 1.18f, -0.33f, 0.52f, 0.02f, 1.75f, -0.81f, 0.31f};
        const bool large_vocab = strcmp(name, "heap") == 0;
        const bool singleton = frame == 0 && strcmp(name, "singleton") == 0;
        const bool unsorted_min_p = strcmp(name, "unsorted-min-p") == 0;
        const size_t n = large_vocab ? 64 : singleton ? 1 : sizeof(baseline)/sizeof(baseline[0]);
        llama_token_data data[64];
        printf("%s{\"logits\":[", frame ? "," : "");
        for (size_t i = 0; i < n; ++i) {
            float logit = large_vocab ? ((i * 23 + frame * 11) % 67) * 0.14f - 3.9f : baseline[i];
            if (unsorted_min_p && frame % 2 == 0) logit *= 0.55f;
            if (!large_vocab && i == (size_t)(frame + 2) % n) logit += 0.23f;
            data[i] = (llama_token_data){(llama_token)i, logit, 0.0f};
            printf("%s%.9g", i ? "," : "", logit);
        }
        llama_token_data_array candidates = {data, n, -1, false};
        llama_sampler_apply(chain, &candidates);
        const llama_token selected = candidates.data[candidates.selected].id;
        printf("],\"selected\":%d,\"candidates\":[", selected);
        for (size_t i = 0; i < candidates.size; ++i) {
            const llama_token_data c = candidates.data[i];
            const bool masked = !isfinite(c.logit);
            printf("%s{\"id\":%d,\"logit\":%.9g,\"masked\":%s,\"probability\":%.9g}",
                   i ? "," : "", c.id, masked ? 0.0f : c.logit, masked ? "true" : "false", c.p);
        }
        printf("]}");
        llama_sampler_accept(chain, selected);
    }
    printf("]}");
    llama_sampler_free(chain);
}

int main(void) {
    const struct config neutral = {
        .seed = 42, .top_p = 1.0f, .typical_p = 1.0f, .temperature = 0.8f,
        .dynamic_exponent = 1.0f, .xtc_threshold = 0.1f, .repeat_penalty = 1.0f,
        .repeat_last_n = 64, .bias_token = -1,
        .mirostat_tau = 5.0f, .mirostat_eta = 0.1f,
    };
    const enum stage common[] = {PENALTIES, TOP_N_SIGMA, TOP_K, TYPICAL, TOP_P, MIN_P, XTC, TEMPERATURE};
    const enum stage dynamic[] = {XTC, TEMPERATURE};
    const enum stage min_p[] = {MIN_P};
    const enum stage top_p[] = {TOP_P};
    const enum stage temperature[] = {TEMPERATURE};
    struct config cfg = neutral;
    printf("{\"cases\":[");
    cfg.top_k = 5;
    cfg.top_p = 0.91f;
    cfg.min_p = 0.23f;
    cfg.typical_p = 0.81f;
    compare_case("ordered-filters", &cfg, common, sizeof(common)/sizeof(common[0]));
    printf(",");
    cfg = neutral;
    cfg.repeat_last_n = 3;
    cfg.repeat_penalty = 1.35f;
    cfg.frequency_penalty = 0.2f;
    cfg.presence_penalty = 0.1f;
    cfg.top_n_sigma = 1.3f;
    cfg.bias_token = 2;
    cfg.bias = 0.65f;
    compare_case("penalties-and-bias", &cfg, common, sizeof(common)/sizeof(common[0]));
    printf(",");
    cfg = neutral;
    cfg.seed = 19;
    cfg.xtc_probability = 0.75f;
    cfg.xtc_threshold = 0.13f;
    cfg.dynamic_range = 0.5f;
    cfg.dynamic_exponent = 1.3f;
    cfg.min_keep = 2;
    compare_case("xtc-and-dynamic-temperature", &cfg, dynamic, sizeof(dynamic)/sizeof(dynamic[0]));
    printf(",");
    cfg = neutral;
    cfg.min_p = 0.55f;
    cfg.min_keep = 3;
    compare_case("unsorted-min-p", &cfg, min_p, 1);
    printf(",");
    cfg = neutral;
    cfg.top_p = 0.52f;
    cfg.min_keep = 2;
    compare_case("top-p-only", &cfg, top_p, 1);
    printf(",");
    cfg = neutral;
    compare_case("singleton", &cfg, temperature, 1);
    printf(",");
    cfg = neutral;
    cfg.top_k = 6;
    compare_case("heap", &cfg, common, sizeof(common)/sizeof(common[0]));
    printf(",");
    cfg = neutral;
    cfg.mirostat = 1;
    cfg.mirostat_tau = 1.5f;
    cfg.mirostat_eta = 0.25f;
    compare_case("mirostat-v1", &cfg, temperature, 1);
    printf(",");
    cfg.mirostat = 2;
    compare_case("mirostat-v2", &cfg, temperature, 1);
    puts("]}");
}
