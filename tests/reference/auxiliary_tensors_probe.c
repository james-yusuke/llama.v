#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <stdio.h>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    ggml_cpu_init();
    struct ggml_context *tensors = ggml_init((struct ggml_init_params){ .mem_size = 1024 * 1024 });
    struct gguf_context *out = gguf_init_empty();
    if (!tensors || !out) return 1;

    const enum ggml_type kinds[] = { GGML_TYPE_Q8_1, GGML_TYPE_Q8_K, GGML_TYPE_I8, GGML_TYPE_I16,
                                     GGML_TYPE_I32, GGML_TYPE_I64, GGML_TYPE_F64 };
    const size_t count = sizeof(kinds) / sizeof(*kinds);
    for (size_t i = 0; i < count; ++i) {
        const enum ggml_type kind = kinds[i];
        const int64_t cols = ggml_is_quantized(kind) ? 2 * ggml_blck_size(kind) : 3;
        struct ggml_tensor *tensor = ggml_new_tensor_2d(tensors, kind, cols, 2);
        ggml_set_name(tensor, ggml_type_name(kind));
        if (ggml_is_quantized(kind)) {
            const ggml_from_float_t quantize = kind == GGML_TYPE_Q8_1 ?
                ggml_get_type_traits(kind)->from_float_ref : ggml_get_type_traits_cpu(kind)->from_float;
            float input[512];
            for (int64_t row = 0; row < 2; ++row) {
                for (int64_t col = 0; col < cols; ++col) {
                    input[col] = (float)((col * 37 + row * 11) % 255 - 127) / 64;
                }
                quantize(input, (unsigned char *)tensor->data + row * tensor->nb[1], cols);
            }
        } else {
            // Preserve the raw scalar bytes and their signs, including values too wide for F32.
            unsigned char *bytes = tensor->data;
            for (size_t j = 0; j < ggml_nbytes(tensor); ++j) bytes[j] = (unsigned char)(j * 37 + kind * 11);
        }
        gguf_add_tensor(out, tensor);
    }
    if (!gguf_write_to_file(out, argv[1], false)) return 1;
    gguf_free(out);
    ggml_free(tensors);

    tensors = NULL;
    struct gguf_context *in = gguf_init_from_file(argv[1], (struct gguf_init_params){ .ctx = &tensors });
    if (!in || !tensors || gguf_get_n_tensors(in) != (int64_t)count) return 1;
    printf("[");
    for (size_t i = 0; i < count; ++i) {
        const char *name = gguf_get_tensor_name(in, i);
        const struct ggml_tensor *tensor = ggml_get_tensor(tensors, name);
        if (!tensor) return 1;
        const unsigned char *bytes = tensor->data;
        const size_t size = gguf_get_tensor_size(in, i);
        printf("%s{\"name\":\"%s\",\"kind\":%d,\"cols\":%d,\"rows\":%d,"
               "\"block_elements\":%d,\"block_bytes\":%zu,\"offset\":%zu,\"data\":\"",
               i ? "," : "", name, (int)tensor->type, (int)tensor->ne[0], (int)tensor->ne[1],
               (int)ggml_blck_size(tensor->type), ggml_type_size(tensor->type), gguf_get_tensor_offset(in, i));
        for (size_t j = 0; j < size; ++j) printf("%02x", (unsigned)bytes[j]);
        printf("\"}");
    }
    puts("]");
    gguf_free(in);
    ggml_free(tensors);
}
