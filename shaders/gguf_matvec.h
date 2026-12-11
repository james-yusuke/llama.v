// Shared storage decoding for the Metal and OpenCL projection kernels.
// Each entry point supplies its own binary16-to-F32 conversion.
#ifdef __OPENCL_C_VERSION__
#define GGUF_GLOBAL __global
#define GGUF_CONSTANT __constant
#else
#define GGUF_GLOBAL device
#define GGUF_CONSTANT constant
#endif

// GGML tensor type IDs. The host uploads F16, BF16 and FP8 expanded to F32.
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
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    IQ1_M = 29,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
    NVFP4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
};

GGUF_CONSTANT int iq4_values[16] = { -127, -104, -83, -65, -49, -35, -22, -10,
                               1, 13, 25, 38, 53, 69, 89, 113 };
GGUF_CONSTANT int fp4_values[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
GGUF_CONSTANT uint ternary_powers[5] = { 1, 3, 9, 27, 81 };

static float gguf_float_bits(uint bits) {
#ifdef __OPENCL_C_VERSION__
    return as_float(bits);
#else
    return as_type<float>(bits);
#endif
}

static float compact_weight(GGUF_GLOBAL const uchar *block, uint offset, uint kind) {
    if (kind == Q1_0) {
        const int value = (int)((block[2 + offset / 8] >> (offset % 8)) & 1);
        return read_half(block) * (float)(2 * value - 1);
    }
    if (kind == Q2_0) {
        const int value = (int)((block[2 + offset / 4] >> (2 * (offset % 4))) & 3);
        return read_half(block) * (float)(value - 1);
    }
    if (kind == MXFP4) {
        const uint e = block[0];
        const float scale = gguf_float_bits(e < 2 ? 0x00200000u << e : (e - 1) << 23);
        const uint code = (block[1 + offset % 16] >> (4 * (offset / 16))) & 15;
        return scale * (float)fp4_values[code];
    }
    const uint group = offset / 16;
    const uint e4m3 = block[group];
    if (e4m3 == 127) return 0.0f;
    const uint exponent = (e4m3 >> 3) & 15;
    const uint mantissa = e4m3 & 7;
    const float scale = exponent == 0 ? (float)mantissa * (1.0f / 1024.0f)
                                      : gguf_float_bits(((exponent + 119) << 23) | (mantissa << 20));
    const uint code = (block[4 + group * 8 + offset % 8] >> (4 * (offset % 16 / 8))) & 15;
    return scale * (float)fp4_values[code];
}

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

static float gguf_affine_partial(GGUF_GLOBAL const uchar *row_data, GGUF_GLOBAL const float *input,
                                 uint cols, uint block_bytes, uint kind, uint lane, uint lanes) {
    const uint blocks = cols / 32;
    const bool five_bits = kind == Q5_1;
    float sum = 0;
    for (uint index = lane; index < blocks; index += lanes) {
        GGUF_GLOBAL const uchar *block = row_data + index * block_bytes;
        GGUF_GLOBAL const uchar *low = block + (five_bits ? 8 : 4);
        int dot = 0;
        for (uint j = 0; j < 32; ++j) {
            uint quant = (low[j % 16] >> (4 * (j / 16))) & 15;
            if (five_bits) {
                quant |= ((block[4 + j / 8] >> (j % 8)) & 1) << 4;
            }
            dot += (int)quant * (int)input[index * 32 + j];
        }
        const float scale = input[cols + index];
        const float scaled_sum = input[cols + blocks + index];
        sum += (read_half(block) * scale) * (float)dot + read_half(block + 2) * scaled_sum;
    }
    return sum;
}

static float iq2_weight(GGUF_GLOBAL const uchar *block, uint group, uint lane, uint kind,
                        GGUF_GLOBAL const uint *codebooks) {
    const uint slot = lane / 8;
    const uint index = group * 4 + slot;
    uint grid, signs, scale;
    if (kind == IQ2_XXS) {
        GGUF_GLOBAL const uchar *packed = block + 2 + group * 8;
        const uint meta = (uint)packed[4] | ((uint)packed[5] << 8)
                        | ((uint)packed[6] << 16) | ((uint)packed[7] << 24);
        grid = packed[slot];
        signs = (meta >> (7 * slot)) & 127;
        scale = meta >> 28;
    } else if (kind == IQ2_XS) {
        const uint code = (uint)block[2 + index * 2] | ((uint)block[3 + index * 2] << 8);
        grid = 256 + (code & 511);
        signs = code >> 9;
        scale = (block[66 + group] >> (4 * (slot / 2))) & 15;
    } else {
        const uint high = (block[66 + group] >> (2 * slot)) & 3;
        grid = 768 + ((uint)block[2 + index] | (high << 8));
        signs = block[34 + index];
        scale = (block[74 + group] >> (4 * (slot / 2))) & 15;
    }
    if (kind != IQ2_S) signs |= (popcount(signs) & 1u) << 7;
    const uint code = (codebooks[grid / 2] >> (16 * (grid & 1u) + 2 * (lane % 8))) & 3;
    const int magnitude = code == 2 ? 43 : 8 + 17 * (int)code;
    const int quant = signs & (1u << (lane % 8)) ? -magnitude : magnitude;
    return read_half(block) * (0.125f * (float)(2 * scale + 1)) * (float)quant;
}

static uint iq1_word(GGUF_GLOBAL const uchar *bytes) {
    return (uint)bytes[0] | ((uint)bytes[1] << 8);
}

static float iq1_weight(GGUF_GLOBAL const uchar *block, uint group, uint lane, uint kind,
                        GGUF_GLOBAL const uint *codebooks) {
    const uint slot = lane / 8;
    const uint index = group * 4 + slot;
    uint grid, scale, down;
    float d;
    if (kind == IQ1_S) {
        const uint meta = iq1_word(block + 34 + group * 2);
        grid = block[2 + index] | (((meta >> (3 * slot)) & 7) << 8);
        scale = (meta >> 12) & 7;
        down = meta & 0x8000u;
        d = read_half(block);
    } else {
        const uint meta = block[32 + index / 2] >> (4 * (index % 2));
        grid = block[index] | ((meta & 7) << 8);
        down = meta & 8;
        const uint scales = iq1_word(block + 48 + (group / 2) * 2);
        scale = (scales >> (6 * (group % 2) + 3 * (slot / 2))) & 7;
        const uint bits = (iq1_word(block + 48) >> 12) | ((iq1_word(block + 50) >> 8) & 0x00f0u)
                        | ((iq1_word(block + 52) >> 4) & 0x0f00u) | (iq1_word(block + 54) & 0xf000u);
        d = half_value(bits);
    }
    const uint word = codebooks[1664 + grid / 2];
    const int quant = (int)((word >> (16 * (grid & 1) + 2 * (lane % 8))) & 3) - 1;
    const float delta = down ? -0.125f : 0.125f;
    return d * (float)(2 * scale + 1) * ((float)quant + delta);
}

static float k_weight(GGUF_GLOBAL const uchar *block, uint group, uint lane, uint kind,
                      GGUF_GLOBAL const uint *codebooks) {
    if (kind == IQ1_S || kind == IQ1_M) {
        return iq1_weight(block, group, lane, kind, codebooks);
    }
    if (kind == IQ3_XXS || kind == IQ3_S) {
        const uint slot = lane / 8;
        uint grid = block[2 + group * 8 + lane / 4];
        uint signs, scale;
        float factor;
        if (kind == IQ3_XXS) {
            GGUF_GLOBAL const uchar *packed = block + 66 + group * 4;
            const uint meta = (uint)packed[0] | ((uint)packed[1] << 8)
                            | ((uint)packed[2] << 16) | ((uint)packed[3] << 24);
            signs = (meta >> (7 * slot)) & 127;
            signs |= (popcount(signs) & 1u) << 7;
            grid += 896;
            scale = meta >> 28;
            factor = 0.25f;
        } else {
            const uint high = (block[66 + group] >> (lane / 4)) & 1;
            grid += 1152 + (high << 8);
            signs = block[74 + group * 4 + slot];
            scale = (block[106 + group / 2] >> (4 * (group % 2))) & 15;
            factor = 1.0f;
        }
        const int magnitude = (int)((codebooks[grid] >> (8 * (lane % 4))) & 255);
        const int quant = signs & (1u << (lane % 8)) ? -magnitude : magnitude;
        return read_half(block) * (factor * (float)(2 * scale + 1)) * (float)quant;
    }
    if (kind == IQ2_XXS || kind == IQ2_XS || kind == IQ2_S) {
        return iq2_weight(block, group, lane, kind, codebooks);
    }
    if (kind == TQ1_0) {
        const uint offset = group * 32 + lane;
        uint byte_index, trit;
        if (offset < 160) {
            byte_index = lane;
            trit = group;
        } else if (offset < 240) {
            byte_index = 32 + (offset - 160) % 16;
            trit = (offset - 160) / 16;
        } else {
            byte_index = 48 + (offset - 240) % 4;
            trit = (offset - 240) / 4;
        }
        const uint shifted = ((uint)block[byte_index] * ternary_powers[trit]) & 255u;
        return read_half(block + 52) * (float)((int)((shifted * 3) >> 8) - 1);
    }
    if (kind == TQ2_0) {
        const uint packed = block[group / 4 * 32 + lane];
        const int value = (int)((packed >> (2 * (group % 4))) & 3);
        return read_half(block + 64) * (float)(value - 1);
    }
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
    GGUF_GLOBAL const uint *codebooks,
    uint cols,
    uint block_bytes,
    uint block_items,
    uint kind,
    bool q8_1,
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
        const bool compact = kind >= MXFP4 && kind <= Q2_0;
        const size_t row_bytes = (size_t)(cols / block_items) * block_bytes;
        GGUF_GLOBAL const uchar *row_data = weights + row * row_bytes;
        if (q8_1) {
            return gguf_affine_partial(row_data, input, cols, block_bytes, kind, lane, lanes);
        }
        for (uint col = lane; col < cols; col += lanes) {
            const uint offset = col % block_items;
            GGUF_GLOBAL const uchar *block = row_data + (size_t)(col / block_items) * block_bytes;
            const float value = compact ? compact_weight(block, offset, kind)
                              : k_quant ? k_weight(block, offset / 32, offset % 32, kind, codebooks)
                                        : linear_weight(block, offset, kind);
            sum += value * input[col];
        }
    }
    return sum;
}

#undef GGUF_GLOBAL
#undef GGUF_CONSTANT
