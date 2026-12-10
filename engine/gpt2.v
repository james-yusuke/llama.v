module engine

import math

struct GeluFfn {
	up        &WeightMatrix
	up_bias   []f32
	down      &WeightMatrix
	down_bias []f32
}

fn load_gpt2_feed_forward(g &Gguf, prefix string, c Config) !FeedForward {
	return GeluFfn{
		up:        g.matrix(prefix + 'ffn_up.weight', c.hidden, c.dim)!
		up_bias:   g.vector(prefix + 'ffn_up.bias', c.hidden)!
		down:      g.matrix(prefix + 'ffn_down.weight', c.dim, c.hidden)!
		down_bias: g.vector(prefix + 'ffn_down.bias', c.dim)!
	}
}

fn (ffn &GeluFfn) project(input []f32, mut backend Projector) ![]f32 {
	mut hidden := backend.project(ffn.up, input)!
	for i, bias in ffn.up_bias {
		x := hidden[i] + bias
		argument := f32(0.7978845608028654) * x * (1 + f32(0.044715) * x * x)
		hidden[i] = f32(0.5) * x * (1 + f32(math.tanh(argument)))
	}
	mut output := backend.project(ffn.down, hidden)!
	add_bias(mut output, ffn.down_bias)
	return output
}

fn load_gpt2_attention(g &Gguf, prefix string, c Config) !AttentionWeights {
	rows := c.q_size + 2 * c.kv_size
	return AttentionWeights{
		wqkv:     g.matrix(prefix + 'attn_qkv.weight', rows, c.dim)!
		qkv_bias: g.vector(prefix + 'attn_qkv.bias', rows)!
		wo:       g.matrix(prefix + 'attn_output.weight', c.dim, c.q_size)!
		o_bias:   g.vector(prefix + 'attn_output.bias', c.dim)!
	}
}

fn (layer &AttentionWeights) project_qkv(normed []f32, c Config, mut backend Projector) !([]f32, []f32, []f32) {
	if !isnil(layer.wqkv) {
		mut qkv := backend.project(layer.wqkv, normed)!
		add_bias(mut qkv, layer.qkv_bias)
		end_key := c.q_size + c.kv_size
		return unsafe { qkv[..c.q_size] }, unsafe { qkv[c.q_size..end_key] }, unsafe { qkv[end_key..] }
	}
	mut q := backend.project(layer.wq, normed)!
	mut k := backend.project(layer.wk, normed)!
	mut v := backend.project(layer.wv, normed)!
	add_bias(mut q, layer.q_bias)
	add_bias(mut k, layer.k_bias)
	add_bias(mut v, layer.v_bias)
	return q, k, v
}

fn add_bias(mut values []f32, bias []f32) {
	for i, value in bias {
		values[i] += value
	}
}

@[direct_array_access]
fn normalize(x []f32, weight []f32, bias []f32, epsilon f32) []f32 {
	if bias.len == 0 {
		return rms_norm(x, weight, epsilon)
	}
	mut sum := f64(0)
	for value in x {
		sum += value
	}
	mean := f32(sum / x.len)
	mut out := []f32{len: x.len}
	mut variance := f64(0)
	for i, value in x {
		delta := value - mean
		out[i] = delta
		variance += f64(delta * delta)
	}
	scale := f32(1 / math.sqrt(f32(variance / x.len) + epsilon))
	for i, value in weight {
		out[i] = out[i] * scale * value + bias[i]
	}
	return out
}
