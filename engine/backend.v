module engine

import vsl.blas

interface Projector {
mut:
	project(weight &WeightMatrix, input []f32) ![]f32
	close()
}

@[heap]
struct ProjectorHandle {
mut:
	projector Projector
}

pub enum Backend {
	cpu
	gpu
	vulkan
	cuda
}

pub fn parse_backend(value string) !Backend {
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
		project_quantized(weight.packed, weight.kind, input, mut output)!
		return output
	}
	mut output := []f32{len: weight.rows}
	blas.sgemv(.no_trans, weight.rows, weight.cols, 1.0, weight.dense.data.data, weight.cols,
		input, 1, 0.0, mut output, 1)
	return output
}

fn (mut backend CpuProjector) close() {}
