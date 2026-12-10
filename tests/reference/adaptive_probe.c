#include "llama.h"

#include <math.h>
#include <stdio.h>

static void print_case(const char * name, float target, float decay, unsigned seed) {
    struct llama_sampler * sampler = llama_sampler_init_adaptive_p(target, decay, seed);
    printf("{\"name\":\"%s\",\"target\":%.9g,\"decay\":%.9g,\"seed\":%u,\"steps\":[",
           name, target, decay, seed);
    for (int step = 0; step < 8; ++step) {
        const int count = step == 2 ? 1 : 5;
        const int mask = step == 1 ? 2 : -1;
        llama_token_data data[5];
        printf("%s{\"masked_id\":%d,\"logits\":[", step ? "," : "", mask);
        for (int i = 0; i < count; ++i) {
            const float logit = (float)((step * 3 + i * 7) % 17 - 7) * 0.32f;
            data[i] = (llama_token_data){i, i == mask ? -INFINITY : logit, 0};
            printf("%s%.9g", i ? "," : "", logit);
        }
        llama_token_data_array candidates = {data, count, -1, false};
        llama_sampler_apply(sampler, &candidates);
        const llama_token selected = data[candidates.selected].id;
        const llama_token accepted = step == 3 ? ((selected + 1) % count) : step == 4 ? -1 : selected;
        if (accepted >= 0) {
            llama_sampler_accept(sampler, accepted);
        }
        printf("],\"selected\":%d,\"accepted\":%d,\"transformed\":[", selected, accepted);
        for (int i = 0; i < count; ++i) {
            printf("%s{\"id\":%d,\"logit\":%.9g,\"probability\":%.9g}", i ? "," : "",
                   data[i].id, i == mask ? 0 : data[i].logit, data[i].p);
        }
        printf("]}");
    }
    printf("]}");
    llama_sampler_free(sampler);
}

int main(void) {
    printf("{\"cases\":[");
    print_case("adaptive-feedback", 0.22f, 0.72f, 42);
    putchar(',');
    print_case("disabled-target", -1.0f, 0.9f, 23);
    putchar(',');
    print_case("zero-target", 0.0f, 0.0f, 202);
    putchar(',');
    print_case("maximum-target", 1.0f, 1.4f, 1337);
    puts("]}");
}
