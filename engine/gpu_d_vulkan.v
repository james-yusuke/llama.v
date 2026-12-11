module engine

import os
import vtl
import vtl.storage

struct VulkanProjector {
	anchor &vtl.VulkanTensor[f32] = unsafe { nil }
mut:
	weights map[u64]&vtl.VulkanTensor[f32]
	packed  VulkanPackedProjection
	inputs  map[int]&vtl.VulkanTensor[f32]
	outputs map[int]&vtl.VulkanTensor[f32]
}

fn new_vulkan_projector() !Projector {
	$if macos {
		// Keep MoltenVK warnings and errors and respect an explicit log level.
		os.setenv('MVK_CONFIG_LOG_LEVEL', '2', false)
	}
	anchor := vtl.zeros[f32]([1]).vulkan()!
	mut device := anchor.data.data.device
	// CI builds the tests with a software Vulkan driver. Release builds
	// keep the requirement to select a physical or virtual GPU.
	$if !vulkan_software_test ? {
		if device.device_type() == 'CPU' {
			name := device.gpu_name()
			anchor.release()
			device.release()!
			return error('Vulkan selected a CPU device (${name}); a GPU is required')
		}
	}
	eprintln('llama-v: VTL Vulkan on ${device.gpu_name()}')
	return VulkanProjector{ anchor: anchor }
}

fn (mut backend VulkanProjector) project(weight &WeightMatrix, input []f32, options ProjectionOptions) ![]f32 {
	weight.check_input(input)!
	device := backend.anchor.data.data.device
	values := options.upload_vector(input)
	x := backend.inputs[values.len] or {
		buffer := vtl.vulkan_tensor_zeros_f32([values.len, 1], device)!
		backend.inputs[values.len] = buffer
		buffer
	}
	bytes := unsafe { values.data.vbytes(values.len * int(sizeof(f32))) }
	x.data.data.load(bytes)!
	if weight.kind.is_quantized() {
		return backend.project_packed(weight, x, values.len != input.len)
	}

	// Model tensors live for the entire inference session and have stable addresses.
	key := u64(voidptr(weight))
	matrix := backend.weights[key] or {
		uploaded := weight.dense.vulkan(storage.vulkan_params_for_device(device))!
		backend.weights[key] = uploaded
		uploaded
	}
	y := backend.output_buffer(weight.rows)!
	// Use the one-column GEMM path. VTL beta.3's GEMV returns zeros on MoltenVK.
	vtl.gemm_vulkan(y, matrix, x)!
	return y.data.to_array()
}

fn (mut backend VulkanProjector) output_buffer(rows int) !&vtl.VulkanTensor[f32] {
	if buffer := backend.outputs[rows] {
		return buffer
	}
	buffer := vtl.vulkan_tensor_zeros_f32([rows, 1], backend.anchor.data.data.device)!
	backend.outputs[rows] = buffer
	return buffer
}

fn (mut backend VulkanProjector) close() {
	backend.packed.close()
	for _, value in backend.weights {
		value.release()
	}
	for _, value in backend.inputs {
		value.release()
	}
	for _, value in backend.outputs {
		value.release()
	}
	mut device := backend.anchor.data.data.device
	backend.anchor.release()
	device.release() or { eprintln('llama-v: Vulkan cleanup: ${err}') }
}
