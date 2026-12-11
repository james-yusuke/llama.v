#include "ggml.h"
#include "gguf.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct replacement {
    const char *name;
    enum ggml_type type;
    const char *scale;
    const char *input_scale;
    bool per_row;
};

static const struct replacement replacements[] = {
    { "token_embd.weight",         GGML_TYPE_MXFP4,   NULL, NULL, false },
    { "blk.0.attn_qkv.weight",     GGML_TYPE_Q1_0,    NULL, NULL, false },
    { "blk.0.attn_output.weight",  GGML_TYPE_Q2_0,    NULL, NULL, false },
    { "blk.0.ffn_up.weight",       GGML_TYPE_MXFP4,   NULL, NULL, false },
    { "blk.0.ffn_down.weight",     GGML_TYPE_NVFP4,   "blk.0.ffn_down.scale", "blk.0.ffn_down.input_scale", false },
    { "blk.1.attn_qkv.weight",     GGML_TYPE_F8_E4M3, "blk.1.attn_qkv.scale", NULL, true },
};

static const struct replacement iq2_replacements[] = {
    { .name = "blk.0.attn_output.weight", .type = GGML_TYPE_IQ2_XXS },
    { .name = "blk.0.ffn_up.weight",      .type = GGML_TYPE_IQ2_XS },
    { .name = "blk.1.ffn_down.weight",    .type = GGML_TYPE_IQ2_S },
};

static const struct replacement iq3_replacements[] = {
    { .name = "blk.0.attn_output.weight", .type = GGML_TYPE_IQ3_XXS },
    { .name = "blk.1.ffn_down.weight",    .type = GGML_TYPE_IQ3_S },
};

static const struct replacement iq1_replacements[] = {
    { .name = "blk.0.attn_output.weight", .type = GGML_TYPE_IQ1_S },
    { .name = "blk.1.ffn_down.weight",    .type = GGML_TYPE_IQ1_M },
};

static bool replace_weight(struct ggml_context *tensors, struct gguf_context *out,
                           const struct ggml_tensor *source, const struct replacement *rule) {
    if (ggml_n_dims(source) != 2 || source->ne[0] % ggml_blck_size(rule->type)) return false;
    const int64_t cols = source->ne[0];
    const int64_t rows = source->ne[1];
    struct ggml_tensor *weight = ggml_new_tensor_2d(tensors, rule->type, cols, rows);
    ggml_set_name(weight, rule->name);
    const struct ggml_type_traits *from = ggml_get_type_traits(source->type);
    const bool needs_importance = ggml_quantize_requires_imatrix(rule->type);
    float *values = malloc(cols * sizeof(float) * (needs_importance ? 2 : 1));
    if (!values) return false;
    float *importance = needs_importance ? values + cols : NULL;
    if (importance) {
        // Keep the fixture independent of a calibration corpus.
        for (int64_t col = 0; col < cols; ++col) importance[col] = 1.0f;
    }
    float *scales = NULL;
    if (rule->scale) {
        struct ggml_tensor *scale = ggml_new_tensor_1d(tensors, GGML_TYPE_F32, rule->per_row ? rows : 1);
        ggml_set_name(scale, rule->scale);
        scales = scale->data;
        gguf_add_tensor(out, scale);
    }
    if (rule->input_scale) {
        struct ggml_tensor *calibration = ggml_new_tensor_1d(tensors, GGML_TYPE_F32, 1);
        ggml_set_name(calibration, rule->input_scale);
        ((float *)calibration->data)[0] = 0.25f;
        gguf_add_tensor(out, calibration);
    }
    for (int64_t row = 0; row < rows; ++row) {
        const char *data = (const char *)source->data + row * source->nb[1];
        if (source->type == GGML_TYPE_F32) {
            memcpy(values, data, cols * sizeof(float));
        } else {
            from->to_float(data, values, cols);
        }
        if (scales) {
            // Use exact powers of two so this fixture isolates scale placement.
            const float scale = rule->per_row ? 0.25f * (1 << (row % 4)) : 0.5f;
            scales[rule->per_row ? row : 0] = scale;
            for (int64_t col = 0; col < cols; ++col) values[col] /= scale;
        }
        char *packed = (char *)weight->data + row * weight->nb[1];
        if (ggml_quantize_chunk(rule->type, values, packed, 0, 1, cols, importance) != weight->nb[1]) {
            free(values);
            return false;
        }
    }
    free(values);
    gguf_add_tensor(out, weight);
    return true;
}

int main(int argc, char **argv) {
    const bool iq1 = argc == 4 && strcmp(argv[3], "iq1-model") == 0;
    const bool iq2 = argc == 4 && strcmp(argv[3], "iq2-model") == 0;
    const bool iq3 = argc == 4 && strcmp(argv[3], "iq3-model") == 0;
    if (argc != 3 && !iq1 && !iq2 && !iq3) return 2;
    const struct replacement *rules = iq1 ? iq1_replacements : iq2 ? iq2_replacements
                                        : iq3 ? iq3_replacements : replacements;
    const size_t rule_count = iq1 ? sizeof(iq1_replacements) / sizeof(*iq1_replacements)
                                  : iq2 ? sizeof(iq2_replacements) / sizeof(*iq2_replacements)
                                  : iq3 ? sizeof(iq3_replacements) / sizeof(*iq3_replacements)
                                  : sizeof(replacements) / sizeof(*replacements);
    struct ggml_context *source_tensors = NULL;
    struct gguf_context *source = gguf_init_from_file(argv[1], (struct gguf_init_params){ .ctx = &source_tensors });
    struct ggml_context *tensors = ggml_init((struct ggml_init_params){ .mem_size = 512 * 1024 * 1024 });
    struct gguf_context *out = gguf_init_empty();
    if (!source || !tensors || !out) return 1;
    gguf_set_kv(out, source);
    gguf_remove_key(out, "general.file_type");
    int converted = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(source); ++i) {
        const char *name = gguf_get_tensor_name(source, i);
        const struct ggml_tensor *tensor = ggml_get_tensor(source_tensors, name);
        if (!tensor) return 1;
        const struct replacement *rule = NULL;
        for (size_t j = 0; j < rule_count; ++j) {
            if (strcmp(name, rules[j].name) == 0) {
                rule = &rules[j];
                break;
            }
        }
        if (rule) {
            if (!replace_weight(tensors, out, tensor, rule)) return 1;
            ++converted;
        } else if (ggml_is_quantized(tensor->type)) {
            // Keep other matrices in F32 to isolate the formats under comparison.
            const struct replacement dense = { .name = name, .type = GGML_TYPE_F32 };
            if (!replace_weight(tensors, out, tensor, &dense)) return 1;
        } else {
            gguf_add_tensor(out, tensor);
        }
    }
    const bool written = converted == rule_count && gguf_write_to_file(out, argv[2], false);
    gguf_free(out);
    ggml_free(tensors);
    gguf_free(source);
    ggml_free(source_tensors);
    return written ? 0 : 1;
}
