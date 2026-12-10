#include "ggml-cpu.h"
#include "ggml.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { rows = 9, cols = 768 };

static void print_floats(const float *values, int n) {
    putchar('[');
    for (int i = 0; i < n; ++i) printf("%s%.9g", i > 0 ? "," : "", values[i]);
    putchar(']');
}

static int print_gelu(void) {
    const float samples[] = { -12, -10, -9.999f, -3, -1.5f, -0.3333f, -0.00004f, 0,
                               0.00004f, 0.3333f, 1.5f, 3, 9.999f, 10, 10.0007f, 12 };
    const int count = sizeof(samples) / sizeof(*samples);
    struct ggml_init_params params = { .mem_size = 1024 * 1024 };
    struct ggml_context *ctx = ggml_init(params);
    if (!ctx) return 1;
    struct ggml_tensor *input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, count);
    memcpy(input->data, samples, sizeof(samples));
    struct ggml_tensor *output = ggml_gelu(ctx, input);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    if (ggml_graph_compute_with_ctx(ctx, graph, 1) != GGML_STATUS_SUCCESS) return 1;
    printf(",\"gelu_input\":");
    print_floats(samples, count);
    printf(",\"gelu_output\":");
    print_floats(output->data, count);
    ggml_free(ctx);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "iq4"))) return 2;
    ggml_cpu_init();
    const bool iq4 = argc == 2;
    const enum ggml_type kinds[] = { iq4 ? GGML_TYPE_IQ4_NL : GGML_TYPE_Q2_K,
                                    iq4 ? GGML_TYPE_IQ4_XS : GGML_TYPE_Q3_K };
    float input[cols];
    for (int i = 0; i < cols; ++i) input[i] = (float)((i * 37 + 11) % 119 - 59) / 64;
    printf("{\"rows\":%d,\"cols\":%d,\"input\":", rows, cols);
    print_floats(input, cols);
    if (!iq4 && print_gelu() != 0) return 1;
    printf(",\"cases\":[");
    for (int k = 0; k < 2; ++k) {
        const enum ggml_type kind = kinds[k];
        const struct ggml_type_traits *traits = ggml_get_type_traits(kind);
        const struct ggml_type_traits_cpu *cpu = ggml_get_type_traits_cpu(kind);
        const enum ggml_type activation_type = kind == GGML_TYPE_IQ4_NL ? GGML_TYPE_Q8_0 : GGML_TYPE_Q8_K;
        if (cpu->vec_dot_type != activation_type) return 1;
        const size_t row_bytes = ggml_row_size(kind, cols);
        unsigned char *packed = malloc(rows * row_bytes);
        void *rounded = malloc(ggml_row_size(cpu->vec_dot_type, cols));
        if (!packed || !rounded) return 1;
        ggml_get_type_traits_cpu(cpu->vec_dot_type)->from_float(input, rounded, cols);
        float dequantized[cols], logits[rows], rounded_logits[rows];
        for (int row = 0; row < rows; ++row) {
            float source[cols];
            for (int i = 0; i < cols; ++i) {
                const int pattern = (i * i + i * row * 17 + row * 29) % 137 - 68;
                source[i] = (float)(pattern * (1 + (i / 16 + row) % 4)) / 256;
            }
            unsigned char *data = packed + row * row_bytes;
            traits->from_float_ref(source, data, cols);
            traits->to_float(data, dequantized, cols);
            float sum = 0.0f;
            for (int i = 0; i < cols; ++i) sum += dequantized[i] * input[i];
            logits[row] = sum;
            cpu->vec_dot(cols, &rounded_logits[row], 0, data, 0, rounded, 0, 1);
        }
        printf("%s{\"kind\":\"%s\",\"packed\":\"", k > 0 ? "," : "", traits->type_name);
        for (size_t i = 0; i < rows * row_bytes; ++i) printf("%02x", (unsigned)packed[i]);
        printf("\",\"last_row\":");
        print_floats(dequantized, cols);
        printf(",\"projection\":");
        print_floats(logits, rows);
        printf(",\"rounded_projection\":");
        print_floats(rounded_logits, rows);
        putchar('}');
        free(rounded);
        free(packed);
    }
    puts("]}");
}
