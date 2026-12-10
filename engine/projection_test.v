module engine

import os
import encoding.binary
import vtl

fn projection_test_backend() !Projector {
	// CUDA tests require an explicit opt-in so the CUDA package can also be
	// tested on Windows runners without an NVIDIA GPU.
	if os.getenv('LLAMA_V_TEST_CUDA') == '1' {
		return new_projector(.cuda)
	}
	if os.getenv('LLAMA_V_TEST_METAL') == '1' {
		return new_projector(.metal)
	}
	$if vulkan ? {
		return new_projector(.vulkan)
	}
	return new_projector(.cpu)
}

fn test_projection_matches_known_product() ! {
	mut backend := projection_test_backend()!
	defer {
		backend.close()
	}
	dense := vtl.from_array([f32(1), 2, 3, 4, 5, 6], [2, 3])!
	weight := &WeightMatrix{ rows: 2, cols: 3, dense: dense }
	first := backend.project(weight, [f32(7), 8, 9])!
	assert first == [f32(50), 122]
	second := backend.project(weight, [f32(1), 0, -1])!
	assert second == [f32(-2), -2]
}

fn test_bf16_matrix_projects_as_f32() ! {
	mut data := []u8{}
	for bits in [u16(0x3fc0), 0xc000, 0x3f00, 0x4080] {
		data << binary.little_endian_get_u16(bits)
	}
	weight := matrix_from_weights(data, .bf16, 2, 2)
	assert weight.row(0) == [f32(1.5), -2]
	assert weight.row(1) == [f32(0.5), 4]
	mut backend := projection_test_backend()!
	defer { backend.close() }
	actual := backend.project(weight, [f32(2), 3])!
	assert actual == [f32(-3), 13]
}

fn test_packed_projections_match_f32() ! {
	mut reference := CpuProjector{}
	mut backend := projection_test_backend()!
	defer {
		backend.close()
	}
	rows := 9
	cols := 3 * quant_block_size
	input := []f32{len: cols, init: f32(index % 13 - 6) / 4}
	other_input := []f32{len: cols, init: f32(index % 7 - 3) / 8}
	scales := [u16(0x3800), 0xbc00, 0x4000, 0x3400]
	for kind in [WeightKind.q4_0, .q8_0] {
		stride := kind.block_bytes()
		block_count := rows * cols / quant_block_size
		mut packed := []u8{len: block_count * stride}
		for block in 0 .. block_count {
			scale := scales[block % scales.len]
			start := block * stride
			packed[start] = u8(scale)
			packed[start + 1] = u8(scale >> 8)
			for j in 0 .. stride - 2 {
				packed[start + 2 + j] = if kind == .q4_0 {
					u8(((j + block) & 15) | (((2 * j + block + 1) & 15) << 4))
				} else {
					u8((j * 17 + block * 39) & 255)
				}
			}
		}
		weight := &WeightMatrix{ rows: rows, cols: cols, kind: kind, packed: packed }
		mut decoded := vtl.zeros[f32]([rows, cols])
		decode_weights(packed, kind, mut decoded.data.data)
		dense := &WeightMatrix{ rows: rows, cols: cols, dense: decoded }
		assert weight.row(rows - 1) == dense.row(rows - 1)
		for vector in [input, other_input] {
			expected := reference.project(dense, vector)!
			actual := backend.project(weight, vector)!
			assert actual == expected
		}
	}
}

fn test_mixed_ggml_formats_match_known_values() ! {
	mut backend := projection_test_backend()!
	defer { backend.close() }
	for kind in [WeightKind.q4_1, .q5_0, .q5_1, .q4_k, .q5_k, .q6_k] {
		cols := kind.block_elements()
		mut packed := []u8{len: kind.block_bytes()}
		mut expected := []f32{}
		if kind == .q4_1 {
			packed[1], packed[3] = u8(0x38), u8(0x34)
			for i in 4 .. packed.len { packed[i] = 0x21 }
			expected = []f32{len: cols, init: if index < 16 { f32(0.75) } else { f32(1.25) }}
		} else if kind in [.q5_0, .q5_1] {
			packed[1] = 0x38
			high := if kind == .q5_0 { 2 } else { 4 }
			if kind == .q5_1 {
				packed[3] = 0x34
			}
			for i in high .. high + 4 { packed[i] = 0x55 }
			for i in high + 4 .. packed.len { packed[i] = 0x21 }
			for lane in 0 .. cols {
				low := if lane < 16 { 1 } else { 2 }
				value := low + if lane % 2 == 0 { 16 } else { 0 }
				expected << if kind == .q5_0 {
					f32(value - 16) * 0.5
				} else {
					f32(value) * 0.5 + 0.25
				}
			}
		} else if kind == .q6_k {
			packed[209] = 0x3c
			for i in 0 .. 128 { packed[i] = 0x21 }
			for i in 128 .. 192 { packed[i] = 0xaa }
			for i in 192 .. 208 { packed[i] = 1 }
			expected = []f32{len: cols, init: f32(1 + index % 128 / 64)}
		} else {
			packed[1], packed[3] = u8(0x3c), u8(0x3c)
			for i in 4 .. 12 { packed[i] = 1 }
			for i in 12 .. 16 { packed[i] = 0x11 }
			if kind == .q5_k {
				for i in 16 .. 48 { packed[i] = 0xaa }
			}
			for i in packed.len - 128 .. packed.len { packed[i] = 0x32 }
			high := if kind == .q5_k { f32(18) } else { f32(2) }
			expected = []f32{len: cols, init: if index / 32 % 2 == 0 { f32(1) } else { high }}
		}
		weight := matrix_from_weights(packed, kind, 1, cols)
		assert weight.row(0) == expected
		input := []f32{len: cols, init: f32(index % 11 - 5)}
		mut sum := f32(0)
		for i, value in expected { sum += value * input[i] }
		actual := backend.project(weight, input)!
		assert actual == [sum]
	}
}

fn test_parallel_quantized_projections_match_serial_bit_for_bit() ! {
	rows := 256
	cols := 256
	input := []f32{len: cols, init: f32((index % 17) - 8) * 0.125}
	mut backend := projection_test_backend()!
	defer { backend.close() }
	for kind in [WeightKind.q4_0, .q8_0, .q4_1, .q5_0, .q5_1, .q4_k, .q5_k, .q6_k] {
		blocks := (rows * cols) / kind.block_elements()
		stride := kind.block_bytes()
		mut packed := []u8{len: blocks * stride}
		for b in 0 .. blocks {
			base := b * stride
			packed[base + 1] = 0x38
			if kind in [.q4_1, .q4_k, .q5_k] {
				packed[base + 3] = 0x34
			} else if kind == .q6_k {
				packed[base + 209] = 0x38
			}
			for j in 4 .. stride - 2 {
				packed[base + j] = u8((b * 13 + j * 7) & 255)
			}
		}
		mut serial := []f32{len: rows}
		project_quantized_range(packed, kind, input, unsafe { &f32(serial.data) }, 0, rows)
		mut parallel := []f32{len: rows}
		project_quantized_with_workers(packed, kind, input, mut parallel, 4)!
		assert parallel == serial
		weight := &WeightMatrix{ rows: rows, cols: cols, kind: kind, packed: packed }
		actual := backend.project(weight, input)!
		assert actual == serial
	}
}

fn test_k_quantized_projections_round_q8_k_activations() {
	mut input := []f32{len: 3 * 256}
	input[0], input[1], input[2], input[3] = -127, 0.5, 1.5, -2.5
	input[256], input[257], input[258], input[259] = 254, 1, 3, -5
	for kind in [WeightKind.q4_k, .q5_k, .q6_k] {
		values := projection_activations(kind, input)
		assert values[..4] == [f32(-127), 0, 2, -2]
		assert values[256..260] == [f32(254), 0, 4, -4]
		assert values[512..].all(it == 0)
	}
	assert projection_activations(.q4_0, input) == input
}
