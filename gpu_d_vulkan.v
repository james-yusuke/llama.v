module main

import vtl
import vtl.storage

struct GpuProjector {
	anchor &vtl.VulkanTensor[f32] = unsafe { nil }
mut:
	weights map[u64]&vtl.VulkanTensor[f32]
	inputs  map[int]&vtl.VulkanTensor[f32]
	outputs map[int]&vtl.VulkanTensor[f32]
}

fn new_gpu_projector() !Projector {
	anchor := vtl.zeros[f32]([1]).vulkan()!
	mut device := anchor.data.data.device
	if device.device_type() == 'CPU' {
		name := device.gpu_name()
		anchor.release()
		device.release()!
		return error('Vulkan selected a CPU device (${name}); a GPU is required')
	}
	eprintln('llama-v: VTL Vulkan on ${device.gpu_name()}')
	return GpuProjector{ anchor: anchor }
}

fn (mut backend GpuProjector) project(weight &WeightMatrix, input []f32) ![]f32 {
	weight.check_input(input)!
	device := backend.anchor.data.data.device
	// Model tensors live for the entire inference session and have stable addresses.
	key := u64(voidptr(weight))
	matrix := backend.weights[key] or {
		uploaded := weight.f32_tensor().vulkan(storage.vulkan_params_for_device(device))!
		backend.weights[key] = uploaded
		uploaded
	}
	mut x := backend.inputs[input.len] or {
		buffer := vtl.vulkan_tensor_zeros_f32([input.len, 1], device)!
		backend.inputs[input.len] = buffer
		buffer
	}
	rows := weight.rows
	y := backend.outputs[rows] or {
		buffer := vtl.vulkan_tensor_zeros_f32([rows, 1], device)!
		backend.outputs[rows] = buffer
		buffer
	}
	bytes := unsafe { input.data.vbytes(input.len * int(sizeof(f32))) }
	x.data.data.load(bytes)!
	// Use the one-column GEMM path. VTL beta.3's GEMV returns zeros on MoltenVK.
	vtl.gemm_vulkan(y, matrix, x)!
	return y.data.to_array()
}

fn (mut backend GpuProjector) close() {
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
