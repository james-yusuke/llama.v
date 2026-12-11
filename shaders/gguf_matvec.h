// Shared storage decoding for the Metal and OpenCL projection kernels.
// Each entry point supplies its own binary16-to-F32 conversion.
#ifdef __OPENCL_C_VERSION__
#define GGUF_GLOBAL __global
#define GGUF_CONSTANT __constant
#else
#define GGUF_GLOBAL device
#define GGUF_CONSTANT constant
#endif

// GGML tensor type IDs. The host uploads F16 and BF16 expanded to F32.
enum WeightType {
    F32 = 0,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    IQ4_NL = 20,
    IQ4_XS = 23,
};

GGUF_CONSTANT int iq4_values[16] = { -127, -104, -83, -65, -49, -35, -22, -10,
                               1, 13, 25, 38, 53, 69, 89, 113 };

static int gguf_signed_byte(uchar value) {
    return ((int)value ^ 128) - 128;
}

static float iq4_quant(GGUF_GLOBAL const uchar *quants, uint lane) {
    const uint code = (quants[lane % 16] >> (4 * (lane / 16))) & 15;
    return (float)(iq4_values[code]);
}

static float linear_weight(GGUF_GLOBAL const uchar *block, uint lane, uint kind) {
    const float scale = read_half(block);
    if (kind == Q8_0) {
        return scale * (float)(gguf_signed_byte(block[2 + lane]));
    }
    if (kind == IQ4_NL) {
        return scale * iq4_quant(block + 2, lane);
    }
    if (kind == Q4_0) {
        const uint low = (block[2 + lane % 16] >> (4 * (lane / 16))) & 15;
        return scale * (float)((int)(low) - 8);
    }
    if (kind == Q4_1) {
        const uint low = (block[4 + lane % 16] >> (4 * (lane / 16))) & 15;
        return scale * (float)(low) + read_half(block + 2);
    }
    const uint high_offset = kind == Q5_0 ? 2 : 4;
    const uint low = (block[high_offset + 4 + lane % 16] >> (4 * (lane / 16))) & 15;
    const uint high = (block[high_offset + lane / 8] >> (lane % 8)) & 1;
    const uint value = low | (high << 4);
    return kind == Q5_0 ? scale * (float)((int)(value) - 16)
                        : scale * (float)(value) + read_half(block + 2);
}

static float k_weight(GGUF_GLOBAL const uchar *block, uint group, uint lane, uint kind) {
    if (kind == IQ4_XS) {
        const uint high = (uint)(block[2]) | ((uint)(block[3]) << 8);
        const uint low = (block[4 + group / 2] >> (4 * (group % 2))) & 15;
        const int scale = (int)(low | (((high >> (2 * group)) & 3) << 4)) - 32;
        return read_half(block) * (float)(scale) * iq4_quant(block + 8 + group * 16, lane);
    }
    if (kind == Q2_K || kind == Q3_K) {
        const uint sub = group * 2 + lane / 16;
        const uint index = group / 4 * 32 + lane;
        const uint shift = 2 * (group % 4);
        if (kind == Q2_K) {
            const uint scales = block[sub];
            const uint value = (block[16 + index] >> shift) & 3;
            return read_half(block + 80) * (float)(scales & 15) * (float)(value)
                 - read_half(block + 82) * (float)(scales >> 4);
        }
        const uint low = (block[96 + sub % 8] >> (4 * (sub / 8))) & 15;
        const uint high = (block[104 + sub % 4] >> (2 * (sub / 4))) & 3;
        const int scale = (int)(low | (high << 4)) - 32;
        const int sign = (block[lane] & (1u << group)) == 0 ? 4 : 0;
        const int value = (int)((block[32 + index] >> shift) & 3) - sign;
        return read_half(block + 108) * (float)(scale) * (float)(value);
    }
    if (kind == Q6_K) {
        const uint half_block = group / 4;
        const uint low = (block[half_block * 64 + (group % 2) * 32 + lane]
                          >> (4 * ((group % 4) / 2))) & 15;
        const uint high = (block[128 + half_block * 32 + lane] >> (2 * (group % 4))) & 3;
        const float scale = read_half(block + 208)
                          * (float)(gguf_signed_byte(block[192 + group * 2 + lane / 16]));
        return scale * (float)((int)(low | (high << 4)) - 32);
    }
    uint scale, minimum;
    if (group < 4) {
        scale = block[4 + group] & 63;
        minimum = block[8 + group] & 63;
    } else {
        const uint packed = block[8 + group];
        scale = (packed & 15) | ((block[group] >> 6) << 4);
        minimum = (packed >> 4) | ((block[4 + group] >> 6) << 4);
    }
    const uint offset = kind == Q5_K ? 48 : 16;
    uint value = (block[offset + (group / 2) * 32 + lane] >> (4 * (group % 2))) & 15;
    if (kind == Q5_K) {
        value |= ((block[16 + lane] >> group) & 1) << 4;
    }
    return read_half(block) * (float)(scale) * (float)(value)
         - read_half(block + 2) * (float)(minimum);
}

static float gguf_dot_partial(
    GGUF_GLOBAL const uchar *weights,
    GGUF_GLOBAL const float *input,
    uint cols,
    uint block_bytes,
    uint block_items,
    uint kind,
    size_t row,
    uint lane,
    uint lanes
) {
    float sum = 0;
    if (kind == F32) {
        GGUF_GLOBAL const float *values = (GGUF_GLOBAL const float *)weights + row * cols;
        for (uint col = lane; col < cols; col += lanes) {
            sum += values[col] * input[col];
        }
    } else {
        const bool k_quant = block_items == 256;
        const size_t row_bytes = (size_t)(cols / block_items) * block_bytes;
        GGUF_GLOBAL const uchar *row_data = weights + row * row_bytes;
        for (uint col = lane; col < cols; col += lanes) {
            const uint offset = col % block_items;
            GGUF_GLOBAL const uchar *block = row_data + (size_t)(col / block_items) * block_bytes;
            const float value = k_quant ? k_weight(block, offset / 32, offset % 32, kind)
                                        : linear_weight(block, offset, kind);
            sum += value * input[col];
        }
    }
    return sum;
}

#undef GGUF_GLOBAL
#undef GGUF_CONSTANT
