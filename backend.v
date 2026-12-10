module main

import vtl
import vtl.la

interface Projector {
mut:
	project(weight &WeightMatrix, input []f32) ![]f32
	close()
}

enum Backend {
	cpu
	gpu
	vulkan
	cuda
}

fn parse_backend(value string) !Backend {
	return match value {
		'cpu' { .cpu }
		'vulkan' { .vulkan }
		'cuda' { .cuda }
		else { error('--backend must be cpu, vulkan, or cuda') }
	}
}

fn new_projector(backend Backend) !Projector {
	match backend {
		.cpu { return CpuProjector{} }
		.vulkan { return new_vulkan_projector() }
		.cuda { return new_cuda_projector() }
		.gpu {
			$if vulkan ? {
				return new_vulkan_projector()
			} $else $if cuda_driver ? {
				return new_cuda_projector()
			} $else {
				return error('--gpu requires a build with -d vulkan or -d cuda_driver')
			}
		}
	}
}

struct CpuProjector {}

fn (mut backend CpuProjector) project(weight &WeightMatrix, input []f32) ![]f32 {
	weight.check_input(input)!
	if weight.kind.is_quantized() {
		mut output := []f32{len: weight.rows}
		match weight.kind {
			.q4_0 { project_q4_0(weight.packed, input, mut output) }
			.q8_0 { project_q8_0(weight.packed, input, mut output) }
			else { project_quant_blocks(weight.packed, weight.kind, input, mut output) }
		}
		return output
	}
	x := vtl.from_array(input, [input.len, 1])!
	y := la.matmul(weight.dense, x)!
	return y.data.data
}

fn (mut backend CpuProjector) close() {}
