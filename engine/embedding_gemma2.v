module engine

import math
import vsl.float.float32

struct EncoderAttentionShape {
	heads      int
	kv_heads   int
	head_size  int
	rope_width int
}

struct GemmaEmbedding2Config {
	layers       []EncoderAttentionShape
	local_layers []bool
	layer_width  int
	output_width int
	max_query    int
	max_kv       int
}

fn layer_attention_counts(g &Gguf, key string, layers int, fallback []u32) ![]u32 {
	value := g.meta[key] or {
		if fallback.len != 0 {
			return fallback
		}
		return error('missing GGUF metadata: ${key}')
	}
	return match value {
		u32 { []u32{len: layers, init: value} }
		[]u32 {
			if value.len != layers {
				return error('${key} requires one value per layer')
			}
			value
		}
		else { error('invalid GGUF metadata type: ${key}') }
	}
}

fn read_gemma_embedding2_config(g &Gguf, dim int, layers int) !GemmaEmbedding2Config {
	arch := 'gemma-embedding2'
	local := gemma_sliding_layers(g, arch, layers)!
	heads := layer_attention_counts(g, '${arch}.attention.head_count', layers, [])!
	kv_heads := layer_attention_counts(g, '${arch}.attention.head_count_kv', layers, heads)!
	if heads[0] == 0 {
		return error('invalid EmbeddingGemma 2 head count')
	}
	global_head := g.optional[u32]('${arch}.attention.key_length', u32(dim) / heads[0])!
	global_value := g.optional[u32]('${arch}.attention.value_length', global_head)!
	local_head := g.optional[u32]('${arch}.attention.key_length_swa', global_head)!
	local_value := g.optional[u32]('${arch}.attention.value_length_swa', global_value)!
	global_rope := g.optional[u32]('${arch}.rope.dimension_count', global_head)!
	local_rope := g.optional[u32]('${arch}.rope.dimension_count_swa', global_rope)!
	layer_width := g.value[u32]('${arch}.embedding_length_per_layer_input')!
	output_width := g.optional[u32]('${arch}.embedding_length_out', u32(dim))!
	if global_head != global_value || local_head != local_value || layer_width == 0
		|| u64(layer_width) * u64(layers) > max_int || output_width == 0 || output_width > max_int
		|| g.optional[u32]('${arch}.attention.shared_kv_layers', 0)! != 0 {
		return error('invalid EmbeddingGemma 2 attention or projection dimensions')
	}
	mut shapes := []EncoderAttentionShape{cap: layers}
	mut max_query := 0
	mut max_kv := 0
	for index in 0 .. layers {
		head_size := if local[index] { local_head } else { global_head }
		rope_width := if local[index] { local_rope } else { global_rope }
		query := u64(head_size) * heads[index]
		if heads[index] == 0 || kv_heads[index] == 0 || heads[index] % kv_heads[index] != 0
			|| head_size == 0 || head_size % 2 != 0 || rope_width == 0 || rope_width > head_size
			|| rope_width % 2 != 0 || query > u64(f32_weight_byte_limit / 4) / u64(dim) {
			return error('invalid EmbeddingGemma 2 attention shape in layer ${index}')
		}
		shapes << EncoderAttentionShape{int(heads[index]), int(kv_heads[index]), int(head_size), int(rope_width)}
		max_query = math.max(max_query, int(query))
		max_kv = math.max(max_kv, int(u64(head_size) * kv_heads[index]))
	}
	return GemmaEmbedding2Config{
		layers:       shapes
		local_layers: local
		layer_width:  int(layer_width)
		output_width: int(output_width)
		max_query:    max_query
		max_kv:       max_kv
	}
}

fn (c Config) encoder_attention(index int) Config {
	if c.embedding_gemma2.layers.len == 0 {
		return c
	}
	shape := c.embedding_gemma2.layers[index]
	return Config{
		...c
		heads:      shape.heads
		kv_heads:   shape.kv_heads
		head_size:  shape.head_size
		q_size:     shape.head_size * shape.heads
		kv_size:    shape.head_size * shape.kv_heads
		rope_width: shape.rope_width
	}
}

struct GemmaEmbedding2Weights {
	layer_input &WeightMatrix = unsafe { nil }
	input_norm  []f32
	output      &WeightMatrix = unsafe { nil }
}

fn load_gemma_embedding2_weights(g &Gguf, c Config) !GemmaEmbedding2Weights {
	width := c.embedding_gemma2.layer_width
	return GemmaEmbedding2Weights{
		layer_input: g.matrix('per_layer_model_proj.weight', width * c.layers, c.dim)!
		input_norm:  g.vector('per_layer_proj_norm.weight', width)!
		output:      g.matrix('output.weight', c.embedding_gemma2.output_width, c.dim)!
	}
}

fn (weights GemmaEmbedding2Weights) project_inputs(row []f32, c Config, mut backend ProjectorHandle) ![]f32 {
	// The portable BF16 inner product converts activations before taking the dot product.
	input := if weights.layer_input.kind == .bf16 && backend.q8_activation_mode != .unrounded {
		row.map(bfloat16_activation(it))
	} else {
		row
	}
	mut projected := backend.project(weights.layer_input, input)!
	float32.scal_unitary(1.0 / c.gemma.embedding_scale, mut projected)
	rms_norm_heads(mut projected, weights.input_norm, c.epsilon, round_variance: true)
	return projected
}

fn bfloat16_activation(value f32) f32 {
	bits := math.f32_bits(value)
	if bits & 0x7f800000 == 0x7f800000 {
		return value
	}
	rounded := bits + 0x7fff + ((bits >> 16) & 1)
	return math.f32_from_bits(rounded & 0xffff0000)
}

struct PerLayerEmbedding {
	gate         &WeightMatrix = unsafe { nil }
	projection   &WeightMatrix = unsafe { nil }
	norm         []f32
	output_scale f32
}

fn load_per_layer_embedding(g &Gguf, prefix string, c Config) !PerLayerEmbedding {
	scale := g.vector(prefix + 'layer_output_scale.weight', 1)![0]
	if math.is_nan(scale) || math.is_inf(scale, 0) {
		return error('invalid ${prefix}layer_output_scale.weight')
	}
	return read_per_layer_embedding(g, prefix, c.dim, c.embedding_gemma2.layer_width, scale)
}

fn read_per_layer_embedding(g &Gguf, prefix string, dim int, width int, scale f32) !PerLayerEmbedding {
	return PerLayerEmbedding{
		gate:         g.matrix(prefix + 'inp_gate.weight', width, dim)!
		projection:   g.matrix(prefix + 'proj.weight', dim, width)!
		norm:         g.vector(prefix + 'post_norm.weight', dim)!
		output_scale: scale
	}
}

fn (layer PerLayerEmbedding) apply(mut hidden []f32, input []f32, epsilon f32, mut backend ProjectorHandle) ! {
	mut gated := backend.project(layer.gate, hidden)!
	for i, value in gated {
		gated[i] = gelu_with_half_rounding(value) * input[i]
	}
	projected := backend.project(layer.projection, gated)!
	residual := rms_norm(projected, layer.norm, epsilon, round_variance: true)
	float32.axpy_unitary(1, residual, mut hidden)
	float32.scal_unitary(layer.output_scale, mut hidden)
}

fn normalize_attention_values(mut values []f32, shape Config) {
	for start := 0; start < values.len; start += shape.head_size {
		mut head := unsafe { values[start..start + shape.head_size] }
		float32.scal_unitary(ggml_rms_scale(head, shape.epsilon), mut head)
	}
}
