module engine

import math

struct ClippedProjection {
	weight     &WeightMatrix
	bias       []f32
	input_min  f32
	input_max  f32
	output_min f32
	output_max f32
}

fn optional_clip_scalar(g &Gguf, name string, fallback f32) !f32 {
	return if name in g.tensors { g.vector(name, 1)![0] } else { fallback }
}

fn load_clipped_projection(g &Gguf, name string, rows int, columns int, mut loaded []string) !ClippedProjection {
	for suffix in ['weight', 'bias', 'input_min', 'input_max', 'output_min', 'output_max'] {
		key := '${name}.${suffix}'
		if key in g.tensors {
			loaded << key
		}
	}
	limits := ClippedProjection{
		weight:     g.matrix(name + '.weight', rows, columns)!
		bias:       if name + '.bias' in g.tensors {
			g.vector(name + '.bias', rows)!
		} else {
			[]f32{}
		}
		input_min:  optional_clip_scalar(g, name + '.input_min', f32(math.inf(-1)))!
		input_max:  optional_clip_scalar(g, name + '.input_max', f32(math.inf(1)))!
		output_min: optional_clip_scalar(g, name + '.output_min', f32(math.inf(-1)))!
		output_max: optional_clip_scalar(g, name + '.output_max', f32(math.inf(1)))!
	}
	if !(limits.input_min <= limits.input_max && limits.output_min <= limits.output_max) {
		return error('invalid projector clipping limits for ${name}')
	}
	return limits
}

fn (projection ClippedProjection) project(row []f32, mut backend ProjectorHandle) ![]f32 {
	input := if math.is_inf(projection.input_min, -1) && math.is_inf(projection.input_max, 1) {
		row
	} else {
		row.map(math.min(projection.input_max, math.max(projection.input_min, it)))
	}
	mut output := backend.project(projection.weight, input)!
	if !math.is_inf(projection.output_min, -1) || !math.is_inf(projection.output_max, 1) {
		for i, value in output {
			output[i] = math.min(projection.output_max, math.max(projection.output_min, value))
		}
	}
	add_bias(mut output, projection.bias)
	return output
}
