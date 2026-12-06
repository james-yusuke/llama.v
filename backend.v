module main

import vtl
import vtl.la

interface Projector {
mut:
	project(weight &WeightMatrix, input []f32) ![]f32
	close()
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
