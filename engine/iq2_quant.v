module engine

import encoding.binary
import math.bits

// Codebook entries from the pinned GGML, two bits per magnitude in lane order.
// Their source and license are recorded in docs/engine-parity.md.
const iq2_codebooks = $embed_file('../shaders/iq2_codebooks.bin')
const iq2_codebook_data = iq2_codebooks.data()
const iq2_magnitudes = [8, 25, 43]!
const iq2_xs_grid_offset = 256
const iq2_s_grid_offset = 768

struct Iq2Lanes {
	grid  u16
	signs u8
	scale int
}

@[inline]
fn iq2_parity_signs(code u8) u8 {
	return code | (u8(bits.ones_count_8(code) & 1) << 7)
}

@[direct_array_access; inline]
fn iq2_lanes(data []u8, start int, kind WeightKind, group int, slot int) Iq2Lanes {
	index := group * 4 + slot
	mut grid_index := 0
	mut signs := u8(0)
	mut scale := 0
	if kind == .iq2_xxs {
		base := start + 2 + group * 8
		meta := binary.little_endian_u32_at(data, base + 4)
		grid_index = int(data[base + slot])
		signs = iq2_parity_signs(u8((meta >> (7 * slot)) & 127))
		scale = int(meta >> 28)
	} else {
		scale_offset := if kind == .iq2_s { 74 } else { 66 }
		scale = int((data[start + scale_offset + group] >> (4 * (slot / 2))) & 15)
		if kind == .iq2_xs {
			code := binary.little_endian_u16_at(data, start + 2 + index * 2)
			grid_index = iq2_xs_grid_offset + int(code & 511)
			signs = iq2_parity_signs(u8(code >> 9))
		} else {
			high := (u16(data[start + 66 + group]) >> (2 * slot)) & 3
			grid_index = iq2_s_grid_offset + int(u16(data[start + 2 + index]) | (high << 8))
			signs = data[start + 34 + index]
		}
	}
	grid := unsafe {
		codebook := iq2_codebook_data + grid_index * 2
		u16(codebook[0]) | (u16(codebook[1]) << 8)
	}
	return Iq2Lanes{ grid: grid, signs: signs, scale: 2 * scale + 1 }
}

@[direct_array_access; inline]
fn (values Iq2Lanes) quant(lane int) int {
	magnitude := iq2_magnitudes[(values.grid >> (2 * lane)) & 3]
	return if values.signs & (1 << lane) == 0 { magnitude } else { -magnitude }
}

@[direct_array_access]
fn decode_iq2_block(data []u8, start int, kind WeightKind, mut output []f32, dest int) {
	scale := half_to_float(binary.little_endian_u16_at(data, start)) * 0.125
	for group in 0 .. 8 {
		for slot in 0 .. 4 {
			values := iq2_lanes(data, start, kind, group, slot)
			d := scale * f32(values.scale)
			for lane in 0 .. 8 {
				output[dest + group * 32 + slot * 8 + lane] = d * f32(values.quant(lane))
			}
		}
	}
}

@[direct_array_access]
fn dot_iq2_block(data []u8, start int, kind WeightKind, input []f32, col int) f32 {
	scale := half_to_float(binary.little_endian_u16_at(data, start)) * 0.125
	mut dot := f32(0)
	for group in 0 .. 8 {
		for slot in 0 .. 4 {
			values := iq2_lanes(data, start, kind, group, slot)
			d := scale * f32(values.scale)
			for lane in 0 .. 8 {
				dot += (d * f32(values.quant(lane))) * input[col + group * 32 + slot * 8 + lane]
			}
		}
	}
	return dot
}

@[direct_array_access]
fn project_iq2_range(weight &WeightMatrix, input Q8Activations, out_ptr &f32, start int, end int) {
	stride := weight.kind.block_bytes()
	mut offset := start * input.scales.len * stride
	for row in start .. end {
		mut sum := f32(0)
		for block, input_scale in input.scales {
			mut dot := 0
			for group in 0 .. 8 {
				for slot in 0 .. 4 {
					values := iq2_lanes(weight.packed, offset, weight.kind, group, slot)
					first := block * 256 + group * 32 + slot * 8
					mut slot_dot := 0
					for lane in 0 .. 8 {
						slot_dot += values.quant(lane) * int(input.quants[first + lane])
					}
					dot += values.scale * slot_dot
				}
			}
			scale := half_to_float(binary.little_endian_u16_at(weight.packed, offset))
			sum += (scale * input_scale) * f32(dot)
			offset += stride
		}
		unsafe {
			out_ptr[row] = sum * 0.125
		}
	}
}

fn project_iq2(weight &WeightMatrix, input Q8Activations) ![]f32 {
	mut output := []f32{len: weight.rows}
	out_ptr := unsafe { &f32(output.data) }
	project_row_stripes(weight.rows, projection_workers(weight.rows, weight.cols), fn [weight, input, out_ptr] (start int, end int) {
		project_iq2_range(weight, input, out_ptr, start, end)
	})!
	return output
}
