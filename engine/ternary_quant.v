module engine

import encoding.binary

const ternary_powers = [1, 3, 9, 27, 81]!

@[inline]
fn ternary_scale(data []u8, start int, kind WeightKind) f32 {
	return half_to_float(binary.little_endian_u16_at(data, start + kind.block_bytes() - 2))
}

@[direct_array_access; inline]
fn ternary_value(data []u8, start int, kind WeightKind, lane int) int {
	if kind == .tq2_0 {
		packed := data[start + lane / 128 * 32 + lane % 32]
		return int((packed >> (2 * (lane / 32 % 4))) & 3) - 1
	}
	// TQ1_0 interleaves five trits over 32 and 16 bytes, then four over 4 bytes.
	byte_index, trit := if lane < 160 {
		lane % 32, lane / 32
	} else if lane < 240 {
		32 + (lane - 160) % 16, (lane - 160) / 16
	} else {
		48 + (lane - 240) % 4, (lane - 240) / 4
	}
	shifted := u8(int(data[start + byte_index]) * ternary_powers[trit])
	return ((int(shifted) * 3) >> 8) - 1
}

@[direct_array_access]
fn project_ternary_range(weight &WeightMatrix, input Q8Activations, out_ptr &f32, start int, end int) {
	width := weight.kind.block_elements()
	stride := weight.kind.block_bytes()
	mut offset := start * input.scales.len * stride
	for row in start .. end {
		mut sum := f32(0)
		for block, input_scale in input.scales {
			first := block * width
			mut dot := 0
			for lane in 0 .. width {
				dot += ternary_value(weight.packed, offset, weight.kind, lane) * int(input.quants[first + lane])
			}
			sum += (ternary_scale(weight.packed, offset, weight.kind) * input_scale) * f32(dot)
			offset += stride
		}
		unsafe {
			out_ptr[row] = sum
		}
	}
}

fn project_ternary(weight &WeightMatrix, input Q8Activations) ![]f32 {
	mut output := []f32{len: weight.rows}
	out_ptr := unsafe { &f32(output.data) }
	project_row_stripes(weight.rows, projection_workers(weight.rows, weight.cols), fn [weight, input, out_ptr] (start int, end int) {
		project_ternary_range(weight, input, out_ptr, start, end)
	})!
	return output
}
