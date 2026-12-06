module main

import encoding.binary

// K-quants store eight groups of 32 values in each 256-value block.
@[direct_array_access]
fn decode_quant_block(data []u8, start int, kind WeightKind, mut output []f32, dest int) {
	if kind == .q6_k {
		scale := half_to_float(binary.little_endian_u16_at(data, start + 208))
		for group in 0 .. 8 {
			half := group / 4
			low := start + half * 64 + (group % 2) * 32
			high := start + 128 + half * 32
			shift := 4 * (group % 4 / 2)
			high_shift := 2 * (group % 4)
			for lane in 0 .. 32 {
				local_scale := f32(i8(data[start + 192 + group * 2 + lane / 16])) * scale
				value := int((data[low + lane] >> shift) & 15) | (int((data[high + lane] >> high_shift) & 3) << 4)
				output[dest + group * 32 + lane] = local_scale * f32(value - 32)
			}
		}
		return
	}
	scale := half_to_float(binary.little_endian_u16_at(data, start))
	minimum := half_to_float(binary.little_endian_u16_at(data, start + 2))
	if kind == .q4_1 {
		for lane in 0 .. 16 {
			packed := data[start + 4 + lane]
			output[dest + lane] = scale * f32(packed & 15) + minimum
			output[dest + lane + 16] = scale * f32(packed >> 4) + minimum
		}
		return
	}
	low := start + if kind == .q5_k { 48 } else { 16 }
	for group in 0 .. 8 {
		local_scale, local_min := if group < 4 {
			data[start + 4 + group] & 63, data[start + 8 + group] & 63
		} else {
			packed := data[start + 8 + group]
			sc := (packed & 15) | ((data[start + group] >> 6) << 4)
			mn := (packed >> 4) | ((data[start + 4 + group] >> 6) << 4)
			sc, mn
		}
		for lane in 0 .. 32 {
			packed := data[low + (group / 2) * 32 + lane]
			mut value := (packed >> (4 * (group % 2))) & 15
			if kind == .q5_k {
				value |= ((data[start + 16 + lane] >> group) & 1) << 4
			}
			output[dest + group * 32 + lane] = scale * f32(local_scale) * f32(value) - minimum * f32(local_min)
		}
	}
}

@[direct_array_access]
fn project_quant_blocks(data []u8, kind WeightKind, input []f32, mut output []f32) {
	width := kind.block_elements()
	stride := kind.block_bytes()
	mut values := []f32{len: width}
	mut offset := 0
	for row in 0 .. output.len {
		mut sum := f32(0)
		for col := 0; col < input.len; col += width {
			decode_quant_block(data, offset, kind, mut values, 0)
			for j in 0 .. width {
				sum += values[j] * input[col + j]
			}
			offset += stride
		}
		output[row] = sum
	}
}

// The loader verifies that each row has complete blocks. The projector checks
// the input width before calling these kernels.
@[direct_array_access]
fn project_q8_0(data []u8, input []f32, mut output []f32) {
	mut block := 0
	for row in 0 .. output.len {
		mut sum := f32(0)
		for col := 0; col < input.len; col += quant_block_size {
			scale := half_to_float(binary.little_endian_u16_at(data, block))
			mut dot := f32(0)
			for j in 0 .. quant_block_size {
				dot += f32(i8(data[block + 2 + j])) * input[col + j]
			}
			sum += scale * dot
			block += q8_block_bytes
		}
		output[row] = sum
	}
}

@[direct_array_access]
fn project_q4_0(data []u8, input []f32, mut output []f32) {
	mut block := 0
	for row in 0 .. output.len {
		mut sum := f32(0)
		for col := 0; col < input.len; col += quant_block_size {
			scale := half_to_float(binary.little_endian_u16_at(data, block))
			mut low := f32(0)
			mut high := f32(0)
			for j in 0 .. quant_block_size / 2 {
				value := data[block + 2 + j]
				low += f32(int(value & 15) - 8) * input[col + j]
				high += f32(int(value >> 4) - 8) * input[col + quant_block_size / 2 + j]
			}
			sum += scale * (low + high)
			block += q4_block_bytes
		}
		output[row] = sum
	}
}
