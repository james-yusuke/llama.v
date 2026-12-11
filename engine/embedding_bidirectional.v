module engine

import math
import vsl.float.float32

struct EmbeddingHead {
	first  &WeightMatrix = unsafe { nil }
	second &WeightMatrix = unsafe { nil }
}

fn load_gemma_embedding_head(g &Gguf, width int) !EmbeddingHead {
	arch := 'gemma-embedding'
	mut intermediate := width
	first := if 'dense_2.weight' in g.tensors {
		input := g.value[u32]('${arch}.dense_2_feat_in')!
		output := g.value[u32]('${arch}.dense_2_feat_out')!
		if input != u32(width) || output == 0 || output > max_int {
			return error('invalid EmbeddingGemma first dense projection dimensions')
		}
		intermediate = int(output)
		g.matrix('dense_2.weight', intermediate, width)!
	} else {
		&WeightMatrix(unsafe { nil })
	}
	second := if 'dense_3.weight' in g.tensors {
		input := g.value[u32]('${arch}.dense_3_feat_in')!
		output := g.value[u32]('${arch}.dense_3_feat_out')!
		if input != u32(intermediate) || output != u32(width) {
			return error('invalid EmbeddingGemma second dense projection dimensions')
		}
		g.matrix('dense_3.weight', width, intermediate)!
	} else {
		if intermediate != width {
			return error('EmbeddingGemma requires a second dense projection to restore the embedding width')
		}
		&WeightMatrix(unsafe { nil })
	}
	return EmbeddingHead{ first: first, second: second }
}

fn symmetric_attention_bounds(position int, positions int, window int) (int, int) {
	radius := window / 2
	return math.max(0, position - radius), math.min(positions, position + radius + 1)
}

fn (mut model Model) embed_bidirectional(tokens []int, pooling EmbeddingPooling, options EmbeddingOptions) ![][]f32 {
	c := model.config
	positions := tokens.len
	width := u64(c.dim) + u64(c.q_size) + 2 * u64(c.kv_size)
	if u64(positions) * u64(c.kv_size) > max_int
		|| u64(positions) * width * sizeof(f32) > model.options.max_cache_bytes {
		return error('bidirectional embedding workspace exceeds the context cache budget')
	}
	mut context := model.new_inference_context(positions,
		loras:          options.loras
		control_vector: options.control_vector
	)!
	defer { context.close() }
	mut backend := context.backend
	$if macos {
		// The pinned Apple BLAS backend keeps float activations for batches of 32 or more rows.
		if positions >= 32 && backend.projector is CpuProjector {
			backend.q8_activation_mode = .unrounded
		}
	}
	activations := lora_activations(backend.loras, tokens)
	mut selections := [][]LoraSelection{len: positions}
	mut hidden := [][]f32{len: positions}
	for position, id in tokens {
		backend.activate_loras(activations, position)
		selections[position] = backend.loras
		mut row := backend.embedding(model.embedding, id)!
		float32.scal_unitary(c.gemma.embedding_scale, mut row)
		hidden[position] = row
	}
	mut queries := [][]f32{len: positions}
	mut keys := []f32{len: positions * c.kv_size}
	mut values := []f32{len: keys.len}
	norm_options := RmsNormOptions{ round_variance: true }
	for index, layer in model.layers {
		local := c.gemma.sliding_layers[index]
		base := if local { c.gemma.local_rope_base } else { c.rope_base }
		factor := if local { c.gemma.local_rope_factor } else { c.rope_factor }
		// Each layer needs every token's keys and values before attending.
		for position, row in hidden {
			backend.loras = selections[position]
			normed := rms_norm(row, layer.attn_norm, c.epsilon, norm_options)
			cosine, sine := ggml_rope_angles(c.rope_width, base, factor, position)
			q, k, v, _ := layer.attention.positioned_qkv(normed, c, cosine, sine, mut backend)!
			queries[position] = q
			start := position * c.kv_size
			copy(mut keys[start..start + c.kv_size], k)
			copy(mut values[start..start + c.kv_size], v)
		}
		for position, mut row in hidden {
			backend.loras = selections[position]
			first, end := if local {
				symmetric_attention_bounds(position, positions, layer.window)
			} else {
				0, positions
			}
			start := first * c.kv_size
			limit := end * c.kv_size
			attended := attention(queries[position], keys[start..limit], values[start..limit], c,
				end - first - 1)
			projected := backend.project(layer.attention.wo, attended)!
			layer.finish(mut row, projected, c, index, norm_options, mut backend)!
		}
	}
	return model.pool_bidirectional(hidden, pooling, options.normalization, selections, mut backend)
}

fn (model &Model) pool_bidirectional(hidden [][]f32, pooling EmbeddingPooling, normalization int, selections [][]LoraSelection, mut backend ProjectorHandle) ![][]f32 {
	c := model.config
	first := if pooling == .last { hidden.len - 1 } else { 0 }
	end := if pooling == .cls { 1 } else { hidden.len }
	mut rows := [][]f32{cap: if pooling == .none { hidden.len } else { 1 }}
	mut sum := []f64{len: if pooling == .mean { c.dim } else { 0 }}
	for position in first .. end {
		mut row := rms_norm(hidden[position], model.norm, c.epsilon, round_variance: true)
		if pooling == .mean {
			for i, value in row {
				sum[i] += value
			}
		} else {
			backend.loras = selections[position]
			rows << model.embedding_head.project(mut row, normalization, mut backend)!
		}
	}
	if pooling == .mean {
		mut mean := []f32{len: c.dim, init: f32(sum[index] / hidden.len)}
		backend.loras = selections.last()
		rows << model.embedding_head.project(mut mean, normalization, mut backend)!
	}
	return rows
}

fn (head EmbeddingHead) project(mut row []f32, normalization int, mut backend ProjectorHandle) ![]f32 {
	if !isnil(head.first) {
		row = backend.project(head.first, row)!
	}
	if !isnil(head.second) {
		row = backend.project(head.second, row)!
	}
	normalize_embedding(mut row, normalization)
	return row
}
