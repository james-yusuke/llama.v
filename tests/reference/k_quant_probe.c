#include "ggml-cpu.h"
#include "ggml.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { cols = 768 };

static void make_iq1_row(enum ggml_type kind, unsigned char *row, int index) {
    const size_t stride = ggml_type_size(kind);
    const uint16_t block_scales[] = { 0x214b, 0x27ab, 0x2a16 };
    for (int block = 0; block < cols / 256; ++block) {
        unsigned char *data = row + block * stride;
        memset(data, 0, stride);
        const uint16_t scale = block_scales[block];
        const bool iq1_s = kind == GGML_TYPE_IQ1_S;
        if (iq1_s) {
            data[0] = scale & 255;
            data[1] = scale >> 8;
        } else {
            for (int i = 0; i < 4; ++i) data[49 + i * 2] = ((scale >> (4 * i)) & 15) << 4;
        }
        for (int group = 0; group < 8; ++group) {
            const int local_scale = (index + group + block) & 7;
            const bool down = (index + group + block) % 3 == 0;
            uint16_t meta = (local_scale << 12) | (down ? 0x8000 : 0);
            uint16_t local_scales = 0;
            for (int slot = 0; slot < 4; ++slot) {
                const int position = group * 4 + slot;
                const int entry = (index * (cols / 256) + block) * 32 + position;
                const int high = (entry >> 8) & 7;
                if (iq1_s) {
                    data[2 + position] = entry & 255;
                    meta |= high << (3 * slot);
                } else {
                    data[position] = entry & 255;
                    const int shift = (entry + index + group) % 3 == 0 ? 8 : 0;
                    data[32 + position / 2] |= (high | shift) << (4 * (position % 2));
                    if (slot % 2 == 0) {
                        local_scales |= ((local_scale + slot / 2) & 7) << (6 * (group % 2) + 3 * (slot / 2));
                    }
                }
            }
            if (iq1_s) {
                data[34 + group * 2] = meta & 255;
                data[35 + group * 2] = meta >> 8;
            } else {
                data[48 + (group / 2) * 2] |= local_scales & 255;
                data[49 + (group / 2) * 2] |= local_scales >> 8;
            }
        }
    }
}

static void make_iq2_row(enum ggml_type kind, unsigned char *row, int index) {
    const size_t stride = ggml_type_size(kind);
    const uint16_t block_scales[] = { 0x2400, 0x2c00, 0x3000 };
    for (int block = 0; block < cols / 256; ++block) {
        unsigned char *data = row + block * stride;
        memset(data, 0, stride);
        const uint16_t scale = block_scales[block];
        data[0] = scale & 255;
        data[1] = scale >> 8;
        for (int group = 0; group < 8; ++group) {
            uint32_t meta = (uint32_t)((index + group + block) & 15) << 28;
            for (int slot = 0; slot < 4; ++slot) {
                const int entry = ((index * (cols / 256) + block) * 8 + group) * 4 + slot;
                const int position = group * 4 + slot;
                const int signs = (entry * 37 + index) & 255;
                if (kind == GGML_TYPE_IQ2_XXS) {
                    data[2 + group * 8 + slot] = entry & 255;
                    meta |= (uint32_t)(signs & 127) << (7 * slot);
                } else if (kind == GGML_TYPE_IQ2_XS) {
                    const int code = (entry & 511) | ((signs & 127) << 9);
                    data[2 + position * 2] = code & 255;
                    data[3 + position * 2] = code >> 8;
                } else {
                    data[2 + position] = entry & 255;
                    data[34 + position] = signs;
                    data[66 + group] |= ((entry >> 8) & 3) << (2 * slot);
                }
            }
            if (kind == GGML_TYPE_IQ2_XXS) {
                for (int i = 0; i < 4; ++i) data[6 + group * 8 + i] = meta >> (8 * i);
            } else {
                data[(kind == GGML_TYPE_IQ2_S ? 74 : 66) + group] = (index * 29 + group * 17 + block * 13) & 255;
            }
        }
    }
}

static void make_iq3_row(enum ggml_type kind, unsigned char *row, int index) {
    const size_t stride = ggml_type_size(kind);
    const uint16_t block_scales[] = { 0x2000, 0x2400, 0x2800 };
    for (int block = 0; block < cols / 256; ++block) {
        unsigned char *data = row + block * stride;
        memset(data, 0, stride);
        const uint16_t scale = block_scales[block];
        data[0] = scale & 255;
        data[1] = scale >> 8;
        for (int group = 0; group < 8; ++group) {
            const int local_scale = (index + group + block) & 15;
            uint32_t meta = (uint32_t)local_scale << 28;
            const int first_entry = ((index * (cols / 256) + block) * 8 + group) * 8;
            for (int i = 0; i < 8; ++i) {
                const int entry = first_entry + i;
                data[2 + group * 8 + i] = entry & 255;
                if (kind == GGML_TYPE_IQ3_S) {
                    data[66 + group] |= ((entry >> 8) & 1) << i;
                }
            }
            for (int slot = 0; slot < 4; ++slot) {
                const int signs = ((first_entry / 2 + slot) * 37 + index) & 255;
                if (kind == GGML_TYPE_IQ3_XXS) {
                    meta |= (uint32_t)(signs & 127) << (7 * slot);
                } else {
                    data[74 + group * 4 + slot] = signs;
                }
            }
            if (kind == GGML_TYPE_IQ3_XXS) {
                for (int i = 0; i < 4; ++i) data[66 + group * 4 + i] = meta >> (8 * i);
            } else {
                data[106 + group / 2] |= local_scale << (4 * (group % 2));
            }
        }
    }
}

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
    const bool affine = argc == 2 && strcmp(argv[1], "affine-quants") == 0;
    const bool iq4 = argc == 2 && strcmp(argv[1], "iq4") == 0;
    const bool iq1 = argc == 2 && strcmp(argv[1], "iq1") == 0;
    const bool iq2 = argc == 2 && strcmp(argv[1], "iq2") == 0;
    const bool iq3 = argc == 2 && strcmp(argv[1], "iq3") == 0;
    const bool compact = argc == 2 && strcmp(argv[1], "compact-quants") == 0;
    const bool ternary = argc == 2 && strcmp(argv[1], "ternary-quants") == 0;
    if (argc > 2 || (argc == 2 && !iq1 && !iq2 && !iq3 && !iq4 && !compact && !ternary && !affine)) return 2;
    ggml_cpu_init();
    const enum ggml_type base_kinds[] = { iq4 ? GGML_TYPE_IQ4_NL : GGML_TYPE_Q2_K,
                                         iq4 ? GGML_TYPE_IQ4_XS : GGML_TYPE_Q3_K };
    const enum ggml_type compact_kinds[] = { GGML_TYPE_MXFP4, GGML_TYPE_NVFP4, GGML_TYPE_Q1_0,
                                             GGML_TYPE_Q2_0, GGML_TYPE_F8_E4M3 };
    const enum ggml_type ternary_kinds[] = { GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0 };
    const enum ggml_type iq2_kinds[] = { GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S };
    const enum ggml_type iq3_kinds[] = { GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S };
    const enum ggml_type iq1_kinds[] = { GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M };
    const enum ggml_type affine_kinds[] = { GGML_TYPE_Q4_1, GGML_TYPE_Q5_1 };
    const enum ggml_type *kinds = iq1 ? iq1_kinds : iq2 ? iq2_kinds : iq3 ? iq3_kinds
                                      : compact ? compact_kinds : ternary ? ternary_kinds
                                      : affine ? affine_kinds : base_kinds;
    const int count = iq2 ? 3 : compact ? sizeof(compact_kinds) / sizeof(*compact_kinds) : 2;
    // Cover all 2048 IQ1 grid entries and all 1024 IQ2_S entries.
    const int rows = iq1 ? 22 : iq2 ? 12 : 9;
    float input[cols];
    for (int i = 0; i < cols; ++i) input[i] = (float)((i * 37 + 11) % 119 - 59) / 64;
    if (affine) {
        input[0] = 127.0f / 128.0f;
        input[1] = 1.0f / 256.0f;
        input[2] = -1.0f / 256.0f;
        input[3] = 3.0f / 256.0f;
    }
    printf("{\"rows\":%d,\"cols\":%d,\"input\":", rows, cols);
    print_floats(input, cols);
    if (argc == 1 && print_gelu() != 0) return 1;
    if (compact) {
        unsigned char codes[256];
        float decoded[256];
        for (int i = 0; i < 256; ++i) codes[i] = i;
        ggml_get_type_traits(GGML_TYPE_F8_E4M3)->to_float(codes, decoded, 256);
        printf(",\"fp8_bits\":[");
        for (int i = 0; i < 256; ++i) {
            uint32_t bits;
            memcpy(&bits, decoded + i, sizeof(bits));
            printf("%s%u", i ? "," : "", (unsigned)bits);
        }
        printf("]");
    }
    printf(",\"cases\":[");
    for (int k = 0; k < count; ++k) {
        const enum ggml_type kind = kinds[k];
        const struct ggml_type_traits *traits = ggml_get_type_traits(kind);
        const struct ggml_type_traits_cpu *cpu = ggml_get_type_traits_cpu(kind);
        const enum ggml_type activation_type = kind == GGML_TYPE_F8_E4M3 ? GGML_TYPE_F32
                                            : affine ? GGML_TYPE_Q8_1
                                            : compact || kind == GGML_TYPE_IQ4_NL ? GGML_TYPE_Q8_0
                                                                                 : GGML_TYPE_Q8_K;
        if (cpu->vec_dot_type != activation_type) return 1;
        const size_t row_bytes = ggml_row_size(kind, cols);
        unsigned char *packed = malloc(rows * row_bytes);
        void *rounded = malloc(ggml_row_size(cpu->vec_dot_type, cols));
        if (!packed || !rounded) return 1;
        if (activation_type == GGML_TYPE_F32) {
            memcpy(rounded, input, sizeof(input));
        } else if (affine) {
            ggml_get_type_traits(GGML_TYPE_Q8_1)->from_float_ref(input, rounded, cols);
        } else {
            ggml_get_type_traits_cpu(activation_type)->from_float(input, rounded, cols);
        }
        float dequantized[cols], logits[rows], rounded_logits[rows];
        for (int row = 0; row < rows; ++row) {
            unsigned char *data = packed + row * row_bytes;
            if (iq1) {
                make_iq1_row(kind, data, row);
            } else if (iq2) {
                make_iq2_row(kind, data, row);
            } else if (iq3) {
                make_iq3_row(kind, data, row);
            } else {
                float source[cols];
                for (int i = 0; i < cols; ++i) {
                    const int pattern = (i * i + i * row * 17 + row * 29) % 137 - 68;
                    source[i] = (float)(pattern * (1 + (i / 16 + row) % 4)) / 256;
                }
                traits->from_float_ref(source, data, cols);
            }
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
