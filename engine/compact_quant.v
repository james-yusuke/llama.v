module engine

import encoding.binary
import math

const fp4_values = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]!

@[inline]
fn e4m3_magnitude(code u8) f32 {
	exponent := u32(code >> 3) & 15
	mantissa := u32(code & 7)
	return if exponent == 0 {
		f32(mantissa) / f32(512)
	} else {
		math.f32_from_bits(((exponent + 120) << 23) | (mantissa << 20))
	}
}

fn fp8_e4m3_to_float(code u8) f32 {
	if code & 127 == 127 {
		return math.f32_from_bits(0x7fc00000)
	}
	magnitude := e4m3_magnitude(code)
	return math.f32_from_bits(math.f32_bits(magnitude) | (u32(code & 128) << 24))
}

// GGML stores twice the E2M1 value as an integer so both scale readers
// return half of the encoded scale.
@[inline]
fn mxfp4_scale(code u8) f32 {
	return math.f32_from_bits(if code < 2 { u32(0x00200000) << code } else { (u32(code) - 1) << 23 })
}

@[inline]
fn nvfp4_scale(code u8) f32 {
	return if code == 127 { f32(0) } else { e4m3_magnitude(code) * f32(0.5) }
}

@[inline]
fn (kind WeightKind) compact_group_width() int {
	return if kind == .nvfp4 { 16 } else { 32 }
}

@[direct_array_access; inline]
fn compact_scale(kind WeightKind, data []u8, start int, group int) f32 {
	return match kind {
		.mxfp4 { mxfp4_scale(data[start]) }
		.nvfp4 { nvfp4_scale(data[start + group]) }
		else { half_to_float(binary.little_endian_u16_at(data, start)) }
	}
}

@[direct_array_access; inline]
fn compact_value(kind WeightKind, data []u8, start int, lane int) int {
	return match kind {
		.q1_0 { 2 * int((data[start + 2 + lane / 8] >> (lane % 8)) & 1) - 1 }
		.q2_0 { int((data[start + 2 + lane / 4] >> (2 * (lane % 4))) & 3) - 1 }
		.mxfp4 { fp4_values[(data[start + 1 + lane % 16] >> (4 * (lane / 16))) & 15] }
		else {
			fp4_values[(data[start + 4 + lane / 16 * 8 + lane % 8] >> (4 * (lane % 16 / 8))) & 15]
		}
	}
}

@[direct_array_access]
fn project_compact_range(weight &WeightMatrix, input Q8Activations, out_ptr &f32, start int, end int) {
	kind := weight.kind
	width := kind.block_elements()
	group_width := kind.compact_group_width()
	stride := kind.block_bytes()
	data := weight.packed
	integer_block := kind == .q1_0 || kind == .q2_0
	mut offset := start * (weight.cols / width) * stride
	for row in start .. end {
		mut sum := f32(0)
		for col := 0; col < weight.cols; col += width {
			mut block_sum := f32(0)
			for group in 0 .. width / group_width {
				first := group * group_width
				mut dot := 0
				for lane in first .. first + group_width {
					dot += compact_value(kind, data, offset, lane) * int(input.quants[col + lane])
				}
				x_scale := input.scales[(col + first) / quant_block_size]
				if integer_block {
					block_sum += x_scale * f32(dot)
				} else {
					sum += (x_scale * compact_scale(kind, data, offset, group)) * f32(dot)
				}
			}
			if integer_block {
				sum += compact_scale(kind, data, offset, 0) * block_sum
			}
			offset += stride
		}
		unsafe {
			out_ptr[row] = sum
		}
	}
}

fn project_compact(weight &WeightMatrix, input Q8Activations) ![]f32 {
	mut output := []f32{len: weight.rows}
	out_ptr := unsafe { &f32(output.data) }
	project_row_stripes(weight.rows, projection_workers(weight.rows, weight.cols), fn [weight, input, out_ptr] (start int, end int) {
		project_compact_range(weight, input, out_ptr, start, end)
	})!
	return output
}
