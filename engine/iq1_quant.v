module engine

import encoding.binary

const iq1_grid_offset = 6656

struct Iq1Lanes {
	grid  u16
	scale int
	delta int
}

@[inline]
fn iq1_block_scale(data []u8, start int, kind WeightKind) f32 {
	if kind == .iq1_s {
		return half_to_float(binary.little_endian_u16_at(data, start))
	}
	// IQ1_M stores the four nibbles of its FP16 scale in the scale words.
	first := binary.little_endian_u16_at(data, start + 48)
	second := binary.little_endian_u16_at(data, start + 50)
	third := binary.little_endian_u16_at(data, start + 52)
	last := binary.little_endian_u16_at(data, start + 54)
	return half_to_float((first >> 12) | ((second >> 8) & 0x00f0) | ((third >> 4) & 0x0f00) |
		(last & 0xf000))
}

@[direct_array_access; inline]
fn iq1_lanes(data []u8, start int, kind WeightKind, group int, slot int) Iq1Lanes {
	index := group * 4 + slot
	mut grid_index := 0
	mut scale := 0
	mut shifted_down := false
	if kind == .iq1_s {
		meta := binary.little_endian_u16_at(data, start + 34 + group * 2)
		grid_index = int(data[start + 2 + index]) | (int((meta >> (3 * slot)) & 7) << 8)
		scale = int((meta >> 12) & 7)
		shifted_down = meta & 0x8000 != 0
	} else {
		meta := data[start + 32 + index / 2] >> (4 * (index % 2))
		grid_index = int(data[start + index]) | (int(meta & 7) << 8)
		scales := binary.little_endian_u16_at(data, start + 48 + (group / 2) * 2)
		scale = int((scales >> (6 * (group % 2) + 3 * (slot / 2))) & 7)
		shifted_down = meta & 8 != 0
	}
	grid := unsafe {
		bytes := iq_codebook_data + iq1_grid_offset + grid_index * 2
		u16(bytes[0]) | (u16(bytes[1]) << 8)
	}
	return Iq1Lanes{ grid: grid, scale: 2 * scale + 1, delta: if shifted_down { -1 } else { 1 } }
}

// Return the weight in units of one eighth to keep the Q8_K inner product integral.
@[inline]
fn (values Iq1Lanes) quant(lane int) int {
	return 8 * (int((values.grid >> (2 * lane)) & 3) - 1) + values.delta
}

@[direct_array_access]
fn decode_iq1_block(data []u8, start int, kind WeightKind, mut output []f32, dest int) {
	scale := iq1_block_scale(data, start, kind) * f32(0.125)
	for group in 0 .. 8 {
		for slot in 0 .. 4 {
			values := iq1_lanes(data, start, kind, group, slot)
			d := scale * f32(values.scale)
			for lane in 0 .. 8 {
				output[dest + group * 32 + slot * 8 + lane] = d * f32(values.quant(lane))
			}
		}
	}
}

@[direct_array_access]
fn dot_iq1_block(data []u8, start int, kind WeightKind, input []f32, col int) f32 {
	scale := iq1_block_scale(data, start, kind) * f32(0.125)
	mut dot := f32(0)
	for group in 0 .. 8 {
		for slot in 0 .. 4 {
			values := iq1_lanes(data, start, kind, group, slot)
			d := scale * f32(values.scale)
			for lane in 0 .. 8 {
				dot += (d * f32(values.quant(lane))) * input[col + group * 32 + slot * 8 + lane]
			}
		}
	}
	return dot
}

@[direct_array_access]
fn project_iq1_range(weight &WeightMatrix, input Q8Activations, out_ptr &f32, start int, end int) {
	stride := weight.kind.block_bytes()
	mut offset := start * input.scales.len * stride
	for row in start .. end {
		mut sum := f32(0)
		for block, input_scale in input.scales {
			mut dot := 0
			for group in 0 .. 8 {
				for slot in 0 .. 4 {
					values := iq1_lanes(weight.packed, offset, weight.kind, group, slot)
					first := block * 256 + group * 32 + slot * 8
					mut slot_dot := 0
					for lane in 0 .. 8 {
						slot_dot += values.quant(lane) * int(input.quants[first + lane])
					}
					dot += values.scale * slot_dot
				}
			}
			scale := iq1_block_scale(weight.packed, offset, weight.kind)
			sum += (scale * input_scale) * (f32(dot) * f32(0.125))
			offset += stride
		}
		unsafe {
			out_ptr[row] = sum
		}
	}
}
