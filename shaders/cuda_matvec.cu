// Regenerate the embedded PTX from the repository root (Clang with NVPTX):
// clang++ --target=x86_64-linux-gnu -x cuda --cuda-device-only --cuda-gpu-arch=sm_60 \
//   -nocudainc -nocudalib -Xclang -target-feature -Xclang +ptx63 -O3 -ffp-contract=off \
//   -S shaders/cuda_matvec.cu -o shaders/cuda_matvec.ptx
#ifdef __clang__
#include <__clang_cuda_builtin_vars.h>
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#endif

using u8 = unsigned char;
using u32 = unsigned int;
using u64 = unsigned long long;

static __device__ float fp16_at(const u8 *bytes) {
    const unsigned short bits = bytes[0] | (bytes[1] << 8);
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

static __device__ float dot_block_32(const u8 *block, const float *input, u32 lane,
                                     u32 block_bytes) {
    const float scale = fp16_at(block);
    if (block_bytes == 34) {
        return scale * (int(block[2 + lane] ^ 128u) - 128) * input[lane];
    }
    const bool affine = block_bytes == 20 || block_bytes == 24;
    const bool five_bits = block_bytes == 22 || block_bytes == 24;
    const u8 *quants = block + (affine ? 4 : 2);
    u32 high = 0;
    if (five_bits) {
        high = ((quants[lane / 8] >> (lane % 8)) & 1u) << 4;
        quants += 4;
    }
    const u8 packed = quants[lane % 16];
    const int value = ((packed >> (4 * (lane / 16))) & 15) | high;
    const float weight = affine ? scale * value + fp16_at(block + 2)
                                : scale * (value - (five_bits ? 16 : 8));
    return weight * input[lane];
}

static __device__ float dot_block_256(const u8 *block, const float *input, u32 lane,
                                      u32 block_bytes) {
    float sum = 0;
    if (block_bytes == 84 || block_bytes == 110) {
        const bool q3 = block_bytes == 110;
        const float d = fp16_at(block + (q3 ? 108 : 80));
        const float dmin = q3 ? 0.0f : fp16_at(block + 82);
        const u8 *quants = block + (q3 ? 32 : 16);
        for (u32 group = 0; group < 8; ++group) {
            const u32 sub = group * 2 + lane / 16;
            const u32 packed = quants[group / 4 * 32 + lane];
            int value = (packed >> (2 * (group % 4))) & 3;
            float weight;
            if (q3) {
                const u32 low = (block[96 + sub % 8] >> (4 * (sub / 8))) & 15;
                const u32 high = (block[104 + sub % 4] >> (2 * (sub / 4))) & 3;
                const int scale = int(low | (high << 4)) - 32;
                if ((block[lane] & (1u << group)) == 0) value -= 4;
                weight = d * scale * value;
            } else {
                const u32 scales = block[sub];
                weight = d * (scales & 15) * value - dmin * (scales >> 4);
            }
            sum += weight * input[group * 32 + lane];
        }
        return sum;
    }
    if (block_bytes == 210) {
        const float d = fp16_at(block + 208);
        for (u32 group = 0; group < 8; ++group) {
            const u32 half = group / 4;
            const u8 low = block[half * 64 + group % 2 * 32 + lane];
            const u8 high = block[128 + half * 32 + lane];
            const int value = ((low >> (4 * (group % 4 / 2))) & 15)
                            | (((high >> (2 * (group % 4))) & 3) << 4);
            const int scale = int(block[192 + group * 2 + lane / 16] ^ 128u) - 128;
            sum += d * scale * (value - 32) * input[group * 32 + lane];
        }
        return sum;
    }
    const bool q5 = block_bytes == 176;
    const float d = fp16_at(block);
    const float dmin = fp16_at(block + 2);
    const u8 *low = block + (q5 ? 48 : 16);
    for (u32 group = 0; group < 8; ++group) {
        u32 scale, minimum;
        if (group < 4) {
            scale = block[4 + group] & 63;
            minimum = block[8 + group] & 63;
        } else {
            const u8 packed = block[8 + group];
            scale = (packed & 15) | ((block[group] >> 6) << 4);
            minimum = (packed >> 4) | ((block[4 + group] >> 6) << 4);
        }
        const u8 packed = low[group / 2 * 32 + lane];
        u32 value = (packed >> (4 * (group % 2))) & 15;
        if (q5) {
            value |= ((block[16 + lane] >> group) & 1) << 4;
        }
        sum += (d * scale * value - dmin * minimum) * input[group * 32 + lane];
    }
    return sum;
}

extern "C" __global__ void llamav_matvec(const u8 *weights, const float *input, float *output,
                                        u32 rows, u32 cols, u32 block_bytes) {
    // Each 32-lane warp handles one output row. Invalid rows exit by full warp.
    const u32 row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const u32 lane = threadIdx.x % 32;
    if (row >= rows) return;

    float sum = 0;
    if (block_bytes == 4) {
        const float *values = reinterpret_cast<const float *>(weights) + u64(row) * cols;
        for (u32 col = lane; col < cols; col += 32) {
            sum += values[col] * input[col];
        }
    } else {
        const u32 block_values = block_bytes >= 84 ? 256 : 32;
        const u32 blocks = cols / block_values;
        const u8 *start = weights + u64(row) * blocks * block_bytes;
        for (u32 i = 0; i < blocks; ++i) {
            const u8 *block = start + i * block_bytes;
            const float *x = input + i * block_values;
            sum += block_values == 32 ? dot_block_32(block, x, lane, block_bytes)
                                     : dot_block_256(block, x, lane, block_bytes);
        }
    }
    for (u32 step = 16; step > 0; step /= 2) {
        float other;
        asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;"
            : "=f"(other) : "f"(sum), "r"(step));
        sum += other;
    }
    if (lane == 0) output[row] = sum;
}
