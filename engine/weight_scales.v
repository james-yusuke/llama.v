module engine

import math

// The pinned matmul multiplies each output row by the companion .scale value.
// The .input_scale describes activation calibration for hardware kernels.
fn (g &Gguf) with_weight_scales() !Gguf {
	mut tensors := g.tensors.clone()
	architecture := g.optional[string]('general.architecture', '')!
	for name, companion in g.tensors {
		// Gemma 4 applies this vector to the router input before the matmul.
		if architecture == 'gemma4' && name.ends_with('.ffn_gate_inp.scale') {
			continue
		}
		input_scale := name.ends_with('.input_scale')
		if !input_scale && !name.ends_with('.scale') {
			continue
		}
		suffix := if input_scale { '.input_scale' } else { '.scale' }
		weight_name := name[..name.len - suffix.len] + '.weight'
		mut weight := tensors[weight_name] or { return error('missing matrix ${weight_name} for ${name}') }
		if weight.shape.len !in [2, 3] || weight_name in ['token_embd.weight', 'position_embd.weight']
			|| weight_name.ends_with('.ssm_conv1d.weight') || weight_name.ends_with('.shortconv.conv.weight') {
			return error('tensor ${weight_name} does not use matmul scales')
		}
		values := read_weight_scales(name, companion, weight.shape, input_scale)!
		if !input_scale {
			weight.scales = values
			tensors[weight_name] = weight
		}
		tensors.delete(name)
	}
	for name, weight in tensors {
		if weight.kind.needs_weight_scale() && weight.scales.len == 0 {
			return error('GGML type ${weight.kind} for ${name} requires a weight scale')
		}
	}
	return Gguf{ ...g, tensors: tensors }
}

fn read_weight_scales(name string, info TensorInfo, weight_shape []int, input_scale bool) ![]f32 {
	mut dims := info.shape.len
	for dims > 1 && info.shape[dims - 1] == 1 {
		dims--
	}
	shape := info.shape[..dims]
	rows := weight_shape[1]
	valid := info.count == 1 || if weight_shape.len == 2 {
		!input_scale && shape == [rows]
	} else {
		experts := weight_shape[2]
		per_channel := if experts == 1 { [rows] } else { [rows, experts] }
		shape == [experts] || (!input_scale && shape == per_channel)
	}
	if info.kind != .fp32 || !valid {
		return error('invalid F32 matmul scale shape for ${name}')
	}
	data := info.bytes(0, info.size)!
	mut values := []f32{len: int(info.count)}
	decode_weights(data, .fp32, mut values)
	if values.any(math.is_nan(it) || math.is_inf(it, 0)) {
		return error('non-finite matmul scale in ${name}')
	}
	return values
}

fn (info TensorInfo) matrix_scales(rows int, expert int) []f32 {
	if info.shape.len != 3 || info.scales.len <= 1 {
		return info.scales
	}
	if info.scales.len == info.shape[2] {
		return info.scales[expert..expert + 1]
	}
	start := expert * rows
	return info.scales[start..start + rows]
}
