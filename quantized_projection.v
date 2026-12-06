module main

import encoding.binary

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
