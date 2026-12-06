module main

import vtl

fn test_projection_matches_known_product() ! {
	mut backend := Projector(CpuProjector{})
	$if vulkan ? {
		backend = new_gpu_projector()!
	}
	defer {
		backend.close()
	}
	dense := vtl.from_array([f32(1), 2, 3, 4, 5, 6], [2, 3])!
	weight := &WeightMatrix{ rows: 2, cols: 3, dense: dense }
	assert backend.project(weight, [f32(7), 8, 9])! == [f32(50), 122]
	assert backend.project(weight, [f32(1), 0, -1])! == [f32(-2), -2]
}

fn test_packed_projections_match_f32() ! {
	mut reference := CpuProjector{}
	mut backend := Projector(CpuProjector{})
	$if vulkan ? {
		backend = new_gpu_projector()!
	}
	defer {
		backend.close()
	}
	cols := 2 * quant_block_size
	input := []f32{len: cols, init: f32(index % 13 - 6) / 4}
	scales := [u16(0x3800), 0xbc00, 0x4000, 0x3400]
	for kind in [WeightKind.q4_0, .q8_0] {
		stride := kind.block_bytes()
		mut packed := []u8{len: scales.len * stride}
		for block, scale in scales {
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
		weight := &WeightMatrix{ rows: 2, cols: cols, kind: kind, packed: packed }
		dense := &WeightMatrix{ rows: 2, cols: cols, dense: weight.f32_tensor() }
		assert weight.row(1) == dense.row(1)
		expected := reference.project(dense, input)!
		assert backend.project(weight, input)! == expected
	}
}
