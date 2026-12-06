module main

import vtl
import vtl.la

interface Projector {
mut:
	project(weight &vtl.Tensor[f32], input []f32) ![]f32
	close()
}

struct CpuProjector {}

fn (mut backend CpuProjector) project(weight &vtl.Tensor[f32], input []f32) ![]f32 {
	x := vtl.from_array(input, [input.len, 1])!
	y := la.matmul(weight, x)!
	return y.data.data
}

fn (mut backend CpuProjector) close() {}
