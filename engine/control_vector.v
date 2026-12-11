module engine

import crypto.sha256
import encoding.binary
import math
import strconv
import vsl.float.float32

pub struct ControlVectorSource {
pub:
	path  string
	scale f32 = 1
}

@[params]
pub struct ControlVectorOptions {
pub:
	start_layer int = 1
	end_layer   int // zero selects the model's last eligible layer
}

// ControlVector owns its directions and can be shared by contexts of its model.
@[heap; noinit]
pub struct ControlVector {
	owner      &Model
	directions [][]f32
	digest     []u8
}

// load_control_vectors adds the scaled GGUF directions at each selected layer.
// The file index is the zero-based block index. Block zero has no direction.
pub fn (mut model Model) load_control_vectors(sources []ControlVectorSource, options ControlVectorOptions) !&ControlVector {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.closed {
		return error('model is closed')
	}
	if sources.len == 0 {
		return error('provide at least one control-vector GGUF')
	}
	end := if options.end_layer == 0 { model.layers.len } else { options.end_layer }
	if options.start_layer < 1 || end < options.start_layer {
		return error('control-vector layer range must be positive and ordered')
	}
	mut directions := [][]f32{len: model.layers.len}
	for source in sources {
		if math.is_nan(source.scale) || math.is_inf(source.scale, 0) {
			return error('control-vector scale must be finite')
		}
		file_directions := model.read_control_vectors(source, options.start_layer, end)!
		for layer, direction in file_directions {
			if directions[layer].len == 0 {
				directions[layer] = direction
			} else {
				for i, value in direction {
					directions[layer][i] += value
				}
			}
		}
	}
	mut digest := sha256.new()
	mut encoded := []u8{len: model.config.dim * int(sizeof(f32))}
	for direction in directions {
		digest.write(binary.little_endian_get_u32(u32(direction.len)))!
		if direction.len == 0 {
			continue
		}
		for i, value in direction {
			if math.is_nan(value) || math.is_inf(value, 0) {
				return error('combined control-vector values must be finite')
			}
			binary.little_endian_put_u32_at(mut encoded, math.f32_bits(value), i * 4)
		}
		digest.write(encoded)!
	}
	return &ControlVector{ owner: model, directions: directions, digest: digest.sum([]u8{}) }
}

fn (model &Model) read_control_vectors(source ControlVectorSource, start int, end int) ![][]f32 {
	g, mut mappings := read_model_files(source.path, model.lora_budget.max_model_bytes)!
	defer { close_mappings(mut mappings) }
	if g.tensors.len == 0 {
		return error('control-vector GGUF must contain direction tensors')
	}
	mut directions := [][]f32{len: model.layers.len}
	for name, info in g.tensors {
		if !name.starts_with('direction.') {
			return error('invalid control-vector tensor name ${name}')
		}
		layer := int(strconv.parse_uint(name['direction.'.len..], 10, 31)!)
		if layer < 1 || layer > model.layers.len {
			return error('control-vector tensor ${name} is outside the model layer range')
		}
		dim := model.config.dim
		if info.kind != .fp32 || info.shape[0] != dim || !info.shape[1..].all(it == 1) {
			return error('control-vector tensor ${name} must be an F32 vector of width ${dim}')
		}
		// Upstream accepts direction.<n_layer> in the file, but the model
		// graph only applies directions at block indices 1 through n_layer-1.
		if layer >= directions.len || layer < start || layer > end {
			continue
		}
		if directions[layer].len == 0 {
			directions[layer] = []f32{len: dim}
		}
		data := info.bytes(0, info.size)!
		for i in 0 .. dim {
			value := math.f32_from_bits(binary.little_endian_u32_at(data, i * 4))
			directions[layer][i] += value * source.scale
		}
	}
	return directions
}

fn (model &Model) validate_control_vector(vector &ControlVector) ! {
	if !isnil(vector) && voidptr(vector.owner) != voidptr(model) {
		return error('control vector was not loaded by this model')
	}
}

fn (vector &ControlVector) apply(layer int, mut residual []f32) {
	direction := vector.directions[layer]
	if direction.len > 0 {
		float32.axpy_unitary(1, direction, mut residual)
	}
}

// set_control_vector changes future evaluations while keeping the existing cache.
// A nil vector disables the adjustment.
pub fn (mut context Context) set_control_vector(vector &ControlVector) ! {
	if context.closed {
		return error('context is closed')
	}
	context.model.validate_control_vector(vector)!
	context.backend.control_vector = vector
}

// set_control_vector changes future evaluations in every sequence of the batch.
pub fn (mut batch BatchContext) set_control_vector(vector &ControlVector) ! {
	if batch.closed {
		return error('batch context is closed')
	}
	batch.model.validate_control_vector(vector)!
	batch.backend.control_vector = vector
}
