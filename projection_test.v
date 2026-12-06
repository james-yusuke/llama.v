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
	weight := vtl.from_array([f32(1), 2, 3, 4, 5, 6], [2, 3])!
	assert backend.project(weight, [f32(7), 8, 9])! == [f32(50), 122]
	assert backend.project(weight, [f32(1), 0, -1])! == [f32(-2), -2]
}
