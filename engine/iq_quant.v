module engine

import encoding.binary
import math.bits

// Codebook entries from the pinned GGML in lane order.
// Their source and license are recorded in docs/engine-parity.md.
const iq_codebooks = $embed_file('../shaders/iq_codebooks.bin')
const iq_codebook_data = iq_codebooks.data()
const iq2_magnitudes = [8, 25, 43]!
const iq2_xs_grid_offset = 256
const iq2_s_grid_offset = 768
const iq3_xxs_grid_words = 896
const iq3_s_grid_words = 1152

struct IqLanes {
	grid  u64
	signs u8
	scale int
}

@[inline]
fn iq_parity_signs(code u8) u8 {
	return code | (u8(bits.ones_count_8(code) & 1) << 7)
}

@[direct_array_access; inline]
fn iq2_lanes(data []u8, start int, kind WeightKind, group int, slot int) IqLanes {
	index := group * 4 + slot
	mut grid_index := 0
	mut signs := u8(0)
	mut scale := 0
	if kind == .iq2_xxs {
		base := start + 2 + group * 8
		meta := binary.little_endian_u32_at(data, base + 4)
		grid_index = int(data[base + slot])
		signs = iq_parity_signs(u8((meta >> (7 * slot)) & 127))
		scale = int(meta >> 28)
	} else {
		scale_offset := if kind == .iq2_s { 74 } else { 66 }
		scale = int((data[start + scale_offset + group] >> (4 * (slot / 2))) & 15)
		if kind == .iq2_xs {
			code := binary.little_endian_u16_at(data, start + 2 + index * 2)
			grid_index = iq2_xs_grid_offset + int(code & 511)
			signs = iq_parity_signs(u8(code >> 9))
		} else {
			high := (u16(data[start + 66 + group]) >> (2 * slot)) & 3
			grid_index = iq2_s_grid_offset + int(u16(data[start + 2 + index]) | (high << 8))
			signs = data[start + 34 + index]
		}
	}
	grid := unsafe {
		codebook := iq_codebook_data + grid_index * 2
		u64(codebook[0]) | (u64(codebook[1]) << 8)
	}
	return IqLanes{ grid: grid, signs: signs, scale: 2 * scale + 1 }
}

@[direct_array_access; inline]
fn iq3_lanes(data []u8, start int, kind WeightKind, group int, slot int) IqLanes {
	index := group * 4 + slot
	mut low := int(data[start + 2 + index * 2])
	mut high := int(data[start + 3 + index * 2])
	mut signs := u8(0)
	mut scale := 0
	if kind == .iq3_xxs {
		meta := binary.little_endian_u32_at(data, start + 66 + group * 4)
		signs = iq_parity_signs(u8((meta >> (7 * slot)) & 127))
		scale = int(meta >> 28)
		low += iq3_xxs_grid_words
		high += iq3_xxs_grid_words
	} else {
		high_bits := int(data[start + 66 + group]) >> (2 * slot)
		low += iq3_s_grid_words + ((high_bits & 1) << 8)
		high += iq3_s_grid_words + ((high_bits & 2) << 7)
		signs = data[start + 74 + index]
		scale = int((data[start + 106 + group / 2] >> (4 * (group % 2))) & 15)
	}
	books := unsafe { iq_codebook_data.vbytes(iq_codebooks.len) }
	grid := u64(binary.little_endian_u32_at(books, low * 4)) |
		(u64(binary.little_endian_u32_at(books, high * 4)) << 32)
	return IqLanes{ grid: grid, signs: signs, scale: 2 * scale + 1 }
}

@[inline]
fn iq_lanes(data []u8, start int, kind WeightKind, group int, slot int, iq3 bool) IqLanes {
	return if iq3 {
		iq3_lanes(data, start, kind, group, slot)
	} else {
		iq2_lanes(data, start, kind, group, slot)
	}
}

@[direct_array_access; inline]
fn (values IqLanes) quant(lane int, iq3 bool) int {
	magnitude := if iq3 {
		int((values.grid >> (8 * lane)) & 255)
	} else {
		iq2_magnitudes[(values.grid >> (2 * lane)) & 3]
	}
	return if values.signs & (1 << lane) == 0 { magnitude } else { -magnitude }
}

@[inline]
fn (kind WeightKind) iq_grid_scale() f32 {
	return match kind {
		.iq3_xxs { f32(0.25) }
		.iq3_s { f32(1) }
		else { f32(0.125) }
	}
}

@[direct_array_access]
fn decode_iq_block(data []u8, start int, kind WeightKind, mut output []f32, dest int) {
	iq3 := kind.is_iq3()
	scale := half_to_float(binary.little_endian_u16_at(data, start)) * kind.iq_grid_scale()
	for group in 0 .. 8 {
		for slot in 0 .. 4 {
			values := iq_lanes(data, start, kind, group, slot, iq3)
			d := scale * f32(values.scale)
			for lane in 0 .. 8 {
				output[dest + group * 32 + slot * 8 + lane] = d * f32(values.quant(lane, iq3))
			}
		}
	}
}

@[direct_array_access]
fn dot_iq_block(data []u8, start int, kind WeightKind, input []f32, col int) f32 {
	iq3 := kind.is_iq3()
	scale := half_to_float(binary.little_endian_u16_at(data, start)) * kind.iq_grid_scale()
	mut dot := f32(0)
	for group in 0 .. 8 {
		for slot in 0 .. 4 {
			values := iq_lanes(data, start, kind, group, slot, iq3)
			d := scale * f32(values.scale)
			for lane in 0 .. 8 {
				dot += (d * f32(values.quant(lane, iq3))) * input[col + group * 32 + slot * 8 + lane]
			}
		}
	}
	return dot
}

@[direct_array_access]
fn project_iq_range(weight &WeightMatrix, input Q8Activations, out_ptr &f32, start int, end int) {
	iq3 := weight.kind.is_iq3()
	grid_scale := weight.kind.iq_grid_scale()
	stride := weight.kind.block_bytes()
	mut offset := start * input.scales.len * stride
	for row in start .. end {
		mut sum := f32(0)
		for block, input_scale in input.scales {
			mut dot := 0
			for group in 0 .. 8 {
				for slot in 0 .. 4 {
					values := iq_lanes(weight.packed, offset, weight.kind, group, slot, iq3)
					first := block * 256 + group * 32 + slot * 8
					mut slot_dot := 0
					for lane in 0 .. 8 {
						slot_dot += values.quant(lane, iq3) * int(input.quants[first + lane])
					}
					dot += values.scale * slot_dot
				}
			}
			scale := half_to_float(binary.little_endian_u16_at(weight.packed, offset))
			sum += (scale * input_scale) * f32(dot)
			offset += stride
		}
		unsafe {
			out_ptr[row] = sum * grid_scale
		}
	}
}

fn project_iq(weight &WeightMatrix, input Q8Activations) ![]f32 {
	mut output := []f32{len: weight.rows}
	out_ptr := unsafe { &f32(output.data) }
	project_row_stripes(weight.rows, projection_workers(weight.rows, weight.cols), fn [weight, input, out_ptr] (start int, end int) {
		if weight.kind in [.iq1_s, .iq1_m] {
			project_iq1_range(weight, input, out_ptr, start, end)
		} else {
			project_iq_range(weight, input, out_ptr, start, end)
		}
	})!
	return output
}
