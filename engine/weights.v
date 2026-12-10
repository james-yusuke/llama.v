module engine

import encoding.binary
import math
import vtl

const quant_block_size = 32
const q4_block_bytes = 18
const q8_block_bytes = 34

// Values correspond to enum ggml_type in GGUF and the Metal shader.
enum WeightKind {
	fp32 = 0
	fp16 = 1
	q4_0 = 2
	q4_1 = 3
	q5_0 = 6
	q5_1 = 7
	q8_0 = 8
	q4_k = 12
	q5_k = 13
	q6_k = 14
	bf16 = 30
}

fn (kind WeightKind) is_quantized() bool {
	return kind.block_elements() > 1
}

fn (kind WeightKind) block_elements() int {
	return match kind {
		.fp32, .fp16, .bf16 { 1 }
		.q4_0, .q4_1, .q5_0, .q5_1, .q8_0 { quant_block_size }
		.q4_k, .q5_k, .q6_k { 256 }
	}
}

fn (kind WeightKind) block_bytes() int {
	return match kind {
		.fp32 { 4 }
		.fp16, .bf16 { 2 }
		.q4_0 { q4_block_bytes }
		.q8_0 { q8_block_bytes }
		.q4_1 { 20 }
		.q5_0 { 22 }
		.q5_1 { 24 }
		.q4_k { 144 }
		.q5_k { 176 }
		.q6_k { 210 }
	}
}

@[heap]
struct WeightMatrix {
	rows   int
	cols   int
	kind   WeightKind
	dense  &vtl.Tensor[f32] = unsafe { nil }
	packed []u8
mut:
	name   string
	expert int
}

fn matrix_from_weights(data []u8, kind WeightKind, rows int, cols int) &WeightMatrix {
	if kind.is_quantized() {
		return &WeightMatrix{ rows: rows, cols: cols, kind: kind, packed: data }
	}
	mut dense := vtl.zeros[f32]([rows, cols])
	decode_weights(data, kind, mut dense.data.data)
	return &WeightMatrix{ rows: rows, cols: cols, kind: kind, dense: dense }
}

fn (w &WeightMatrix) check_input(input []f32) ! {
	if input.len != w.cols {
		return error('projection expects ${w.cols} input values, got ${input.len}')
	}
}

fn (w &WeightMatrix) row(index int) []f32 {
	if !w.kind.is_quantized() {
		offset := index * w.cols
		return w.dense.data.data[offset..offset + w.cols].clone()
	}
	stride := w.cols / w.kind.block_elements() * w.kind.block_bytes()
	offset := index * stride
	mut out := []f32{len: w.cols}
	decode_weights(w.packed[offset..offset + stride], w.kind, mut out)
	return out
}

@[inline]
fn half_to_float(bits u16) f32 {
	sign := u32(bits & 0x8000) << 16
	exp := u32(bits >> 10) & 31
	mantissa := u32(bits & 1023)
	return match exp {
		0 {
			// Binary16 subnormals are mantissa * 2^-24.
			magnitude := f32(mantissa) * f32(1.0 / 16777216.0)
			math.f32_from_bits(math.f32_bits(magnitude) | sign)
		}
		31 { math.f32_from_bits(sign | 0x7f800000 | (mantissa << 13)) }
		else { math.f32_from_bits(sign | ((exp + 112) << 23) | (mantissa << 13)) }
	}
}

fn decode_weights(data []u8, kind WeightKind, mut out []f32) {
	match kind {
		.fp32 {
			for i in 0 .. out.len {
				out[i] = math.f32_from_bits(binary.little_endian_u32_at(data, i * 4))
			}
		}
		.fp16 {
			for i in 0 .. out.len {
				out[i] = half_to_float(binary.little_endian_u16_at(data, i * 2))
			}
		}
		.bf16 {
			for i in 0 .. out.len {
				bits := u32(binary.little_endian_u16_at(data, i * 2)) << 16
				out[i] = math.f32_from_bits(bits)
			}
		}
		.q4_0 {
			for block in 0 .. out.len / quant_block_size {
				base := block * kind.block_bytes()
				scale := half_to_float(binary.little_endian_u16_at(data, base))
				for i in 0 .. quant_block_size / 2 {
					packed := data[base + 2 + i]
					out[block * quant_block_size + i] = scale * f32(int(packed & 15) - 8)
					out[block * quant_block_size + quant_block_size / 2 + i] = scale * f32(int(packed >> 4) - 8)
				}
			}
		}
		.q8_0 {
			for block in 0 .. out.len / quant_block_size {
				base := block * kind.block_bytes()
				scale := half_to_float(binary.little_endian_u16_at(data, base))
				for i in 0 .. quant_block_size {
					out[block * quant_block_size + i] = scale * f32(i8(data[base + 2 + i]))
				}
			}
		}
		.q4_1, .q5_0, .q5_1, .q4_k, .q5_k, .q6_k {
			for block in 0 .. out.len / kind.block_elements() {
				decode_quant_block(data, block * kind.block_bytes(), kind, mut out, block * kind.block_elements())
			}
		}
	}
}
