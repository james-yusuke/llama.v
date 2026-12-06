module main

import math

enum RopeLayout {
	interleaved
	split_half
}

struct Config {
	dim          int
	hidden       int
	heads        int
	kv_heads     int
	head_size    int
	kv_size      int
	layers       int
	context      int
	epsilon      f32
	rope_base    f32
	rope_layout  RopeLayout
	expert_count int
	experts_used int
	expert_scale f32
}

struct Layer {
	attn_norm []f32
	wq        &WeightMatrix = unsafe { nil }
	wk        &WeightMatrix = unsafe { nil }
	wv        &WeightMatrix = unsafe { nil }
	q_bias    []f32
	k_bias    []f32
	v_bias    []f32
	wo        &WeightMatrix = unsafe { nil }
	ffn_norm  []f32
	ffn       FeedForward
}

struct Model {
	config     Config
	tokenizer  Tokenizer
	embedding  &WeightMatrix = unsafe { nil }
	norm       []f32
	classifier &WeightMatrix = unsafe { nil }
	layers     []Layer
	rope_freq  []f64
}

fn read_config(g &Gguf, architecture string) !Config {
	dim := g.value[u32]('${architecture}.embedding_length')!
	hidden := g.value[u32]('${architecture}.feed_forward_length')!
	heads := g.value[u32]('${architecture}.attention.head_count')!
	kv_heads := g.optional[u32]('${architecture}.attention.head_count_kv', heads)!
	layers := g.value[u32]('${architecture}.block_count')!
	context := g.value[u32]('${architecture}.context_length')!
	epsilon := g.value[f32]('${architecture}.attention.layer_norm_rms_epsilon')!
	rope_base := g.optional[f32]('${architecture}.rope.freq_base', 10000)!
	if dim == 0 || dim > 8192 || hidden == 0 || hidden > 32768 || heads == 0 || kv_heads == 0
		|| dim % heads != 0 || heads % kv_heads != 0 || layers == 0 || layers > 128 || context == 0
		|| context > 131072 || epsilon <= 0 || math.is_nan(epsilon) || math.is_inf(epsilon, 0)
		|| rope_base <= 0 || math.is_nan(rope_base) || math.is_inf(rope_base, 0) {
		return error('invalid or unsupported ${architecture} model parameters')
	}
	head_size := dim / heads
	if head_size % 2 != 0 || g.optional[u32]('${architecture}.rope.dimension_count', head_size)! != head_size
		|| g.optional[u32]('${architecture}.attention.key_length', head_size)! != head_size
		|| g.optional[u32]('${architecture}.attention.value_length', head_size)! != head_size
		|| g.optional[string]('${architecture}.rope.scaling.type', 'none')! != 'none'
		|| g.optional[f32]('${architecture}.rope.scale_linear', 1)! != 1
		|| g.optional[u32]('${architecture}.attention.sliding_window', 0)! != 0 {
		return error('expected ${architecture} layers with full attention and full, unscaled RoPE')
	}
	expert_count := g.optional[u32]('${architecture}.expert_count', 0)!
	experts_used := g.optional[u32]('${architecture}.expert_used_count', 0)!
	if expert_count > 256 || experts_used > expert_count || (expert_count > 0 && experts_used == 0) {
		return error('invalid MoE expert counts')
	}
	mut expert_scale := f32(1)
	if expert_count > 0 {
		if architecture != 'llama' || g.optional[u32]('llama.expert_group_count', 0)! > 1
			|| g.optional[u32]('llama.expert_shared_count', 0)! != 0 {
			return error('MoE requires Llama layers with ungrouped, routed experts')
		}
		scale := g.optional[f32]('llama.expert_weights_scale', 1)!
		if scale < 0 || math.is_nan(scale) || math.is_inf(scale, 0) {
			return error('invalid MoE expert weights scale')
		}
		if scale != 0 {
			expert_scale = scale
		}
	}
	return Config{
		dim:          int(dim)
		hidden:       int(hidden)
		heads:        int(heads)
		kv_heads:     int(kv_heads)
		head_size:    int(head_size)
		kv_size:      int(head_size * kv_heads)
		layers:       int(layers)
		context:      int(context)
		epsilon:      epsilon
		rope_base:    rope_base
		rope_layout:  if architecture == 'qwen2' { .split_half } else { .interleaved }
		expert_count: int(expert_count)
		experts_used: int(experts_used)
		expert_scale: expert_scale
	}
}

fn load_model(g &Gguf, gpu bool) !Model {
	architecture := g.value[string]('general.architecture')!
	if architecture !in ['llama', 'qwen2'] {
		return error('unsupported model architecture: ${architecture}')
	}
	g.check_weight_budget(gpu)!
	c := read_config(g, architecture)!
	tokenizer := new_tokenizer(g)!
	vocab_size := tokenizer.tokens.len
	embedding := g.matrix('token_embd.weight', vocab_size, c.dim)!
	norm := g.vector('output_norm.weight', c.dim)!
	has_output := 'output.weight' in g.tensors
	classifier := if has_output {
		g.matrix('output.weight', vocab_size, c.dim)!
	} else {
		embedding
	}
	has_attention_bias := architecture == 'qwen2'
	weights_per_layer := 9 + 3 * int(has_attention_bias) + int(c.expert_count > 0)
	expected_count := 2 + c.layers * weights_per_layer + int(has_output)
	mut layers := []Layer{cap: c.layers}
	for i in 0 .. c.layers {
		prefix := 'blk.${i}.'
		layers << Layer{
			attn_norm: g.vector(prefix + 'attn_norm.weight', c.dim)!
			wq:        g.matrix(prefix + 'attn_q.weight', c.dim, c.dim)!
			wk:        g.matrix(prefix + 'attn_k.weight', c.kv_size, c.dim)!
			wv:        g.matrix(prefix + 'attn_v.weight', c.kv_size, c.dim)!
			q_bias:    if has_attention_bias {
				g.vector(prefix + 'attn_q.bias', c.dim)!
			} else {
				[]f32{}
			}
			k_bias:    if has_attention_bias {
				g.vector(prefix + 'attn_k.bias', c.kv_size)!
			} else {
				[]f32{}
			}
			v_bias:    if has_attention_bias {
				g.vector(prefix + 'attn_v.bias', c.kv_size)!
			} else {
				[]f32{}
			}
			wo:        g.matrix(prefix + 'attn_output.weight', c.dim, c.dim)!
			ffn_norm:  g.vector(prefix + 'ffn_norm.weight', c.dim)!
			ffn:       load_feed_forward(g, prefix, c)!
		}
	}
	if g.tensors.len != expected_count {
		return error('model contains tensors outside the supported ${architecture} layout')
	}
	mut rope_freq := []f64{len: c.head_size / 2}
	for i in 0 .. rope_freq.len {
		rope_freq[i] = math.pow(c.rope_base, -2.0 * f64(i) / c.head_size)
	}
	return Model{
		config:     c
		tokenizer:  tokenizer
		embedding:  embedding
		norm:       norm
		classifier: classifier
		layers:     layers
		rope_freq:  rope_freq
	}
}

struct KvCache {
mut:
	keys   []f32
	values []f32
}

fn new_cache(c Config, positions int) !KvCache {
	elements := i64(c.layers) * positions * c.kv_size
	if elements * 2 * sizeof(f32) > 128 * 1024 * 1024 {
		return error('KV cache exceeds 128 MiB; choose a smaller --ctx-size')
	}
	return KvCache{
		keys:   []f32{len: int(elements)}
		values: []f32{len: int(elements)}
	}
}

fn rms_norm(x []f32, weight []f32, epsilon f32) []f32 {
	mut squares := f64(0)
	for value in x {
		squares += f64(value) * value
	}
	scale := f32(1.0 / math.sqrt(squares / x.len + epsilon))
	mut out := []f32{len: x.len}
	for i, value in x {
		out[i] = value * scale * weight[i]
	}
	return out
}

fn rotate(mut x []f32, head_size int, layout RopeLayout, cosine []f32, sine []f32) {
	stride, pair_offset := if layout == .split_half { 1, head_size / 2 } else { 2, 1 }
	for start := 0; start < x.len; start += head_size {
		for pair in 0 .. cosine.len {
			i := start + pair * stride
			j := i + pair_offset
			first, second := x[i], x[j]
			x[i] = first * cosine[pair] - second * sine[pair]
			x[j] = first * sine[pair] + second * cosine[pair]
		}
	}
}

fn softmax(mut values []f32) {
	mut maximum := values[0]
	for value in values {
		maximum = math.max(maximum, value)
	}
	mut sum := f32(0)
	for i, value in values {
		values[i] = f32(math.exp(f64(value) - maximum))
		sum += values[i]
	}
	for i in 0 .. values.len {
		values[i] /= sum
	}
}

fn attention(query []f32, keys []f32, values []f32, c Config, position int) []f32 {
	mut result := []f32{len: c.dim}
	mut scores := []f32{len: position + 1}
	scale := f32(1.0 / math.sqrt(c.head_size))
	group_size := c.heads / c.kv_heads
	for head in 0 .. c.heads {
		q_start := head * c.head_size
		kv_head := head / group_size * c.head_size
		for time in 0 .. position + 1 {
			offset := time * c.kv_size + kv_head
			mut dot := f32(0)
			for j in 0 .. c.head_size {
				dot += query[q_start + j] * keys[offset + j]
			}
			scores[time] = dot * scale
		}
		softmax(mut scores)
		for time, weight in scores {
			offset := time * c.kv_size + kv_head
			for j in 0 .. c.head_size {
				result[q_start + j] += weight * values[offset + j]
			}
		}
	}
	return result
}

fn (m &Model) forward(id int, position int, context int, need_logits bool, mut cache KvCache, mut backend Projector) ![]f32 {
	c := m.config
	mut x := m.embedding.row(id)
	mut cosine := []f32{len: m.rope_freq.len}
	mut sine := []f32{len: m.rope_freq.len}
	for i, freq in m.rope_freq {
		angle := freq * position
		cosine[i] = f32(math.cos(angle))
		sine[i] = f32(math.sin(angle))
	}

	for index, layer in m.layers {
		normed := rms_norm(x, layer.attn_norm, c.epsilon)
		mut q := backend.project(layer.wq, normed)!
		mut k := backend.project(layer.wk, normed)!
		mut v := backend.project(layer.wv, normed)!
		for j, bias in layer.q_bias {
			q[j] += bias
		}
		for j, bias in layer.k_bias {
			k[j] += bias
			v[j] += layer.v_bias[j]
		}
		rotate(mut q, c.head_size, c.rope_layout, cosine, sine)
		rotate(mut k, c.head_size, c.rope_layout, cosine, sine)
		layer_start := index * context * c.kv_size
		token_start := layer_start + position * c.kv_size
		for j in 0 .. c.kv_size {
			cache.keys[token_start + j] = k[j]
			cache.values[token_start + j] = v[j]
		}
		end := token_start + c.kv_size
		attended := attention(q, cache.keys[layer_start..end], cache.values[layer_start..end], c, position)
		projected := backend.project(layer.wo, attended)!
		for i in 0 .. c.dim {
			x[i] += projected[i]
		}

		ffn_input := rms_norm(x, layer.ffn_norm, c.epsilon)
		ffn := layer.ffn
		down := match ffn {
			DenseFfn { ffn.project(ffn_input, mut backend)! }
			MoeFfn { ffn.project(ffn_input, c, mut backend)! }
		}
		for i in 0 .. c.dim {
			x[i] += down[i]
		}
	}

	if !need_logits {
		return []f32{}
	}
	return backend.project(m.classifier, rms_norm(x, m.norm, c.epsilon))
}
