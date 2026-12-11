module engine

import vsl.float.float32

struct EncoderNorm {
	weight []f32
	bias   []f32
}

struct EncoderLayer {
	attn_norm EncoderNorm
	ffn_norm  EncoderNorm
	attention AttentionWeights
	ffn       GeluFfn
}

fn load_encoder_norm(g &Gguf, name string, width int) !EncoderNorm {
	return EncoderNorm{
		weight: g.vector(name + '.weight', width)!
		bias:   g.vector(name + '.bias', width)!
	}
}

fn (norm EncoderNorm) apply(values []f32, epsilon f32) []f32 {
	return normalize(values, norm.weight, norm.bias, epsilon)
}

@[params]
struct EncoderLayerOptions {
	erf_gelu  bool
	fused_qkv bool
}

fn load_encoder_layer(g &Gguf, prefix string, dim int, ffn int, options EncoderLayerOptions) !EncoderLayer {
	projection := if options.fused_qkv {
		AttentionWeights{
			wqkv:     g.matrix(prefix + 'attn_qkv.weight', 3 * dim, dim)!
			qkv_bias: g.vector(prefix + 'attn_qkv.bias', 3 * dim)!
		}
	} else {
		AttentionWeights{
			wq:     g.matrix(prefix + 'attn_q.weight', dim, dim)!
			wk:     g.matrix(prefix + 'attn_k.weight', dim, dim)!
			wv:     g.matrix(prefix + 'attn_v.weight', dim, dim)!
			q_bias: g.vector(prefix + 'attn_q.bias', dim)!
			k_bias: g.vector(prefix + 'attn_k.bias', dim)!
			v_bias: g.vector(prefix + 'attn_v.bias', dim)!
		}
	}
	return EncoderLayer{
		attn_norm: load_encoder_norm(g, prefix + 'ln1', dim)!
		ffn_norm:  load_encoder_norm(g, prefix + 'ln2', dim)!
		attention: AttentionWeights{
			...projection
			wo:     g.matrix(prefix + 'attn_out.weight', dim, dim)!
			o_bias: g.vector(prefix + 'attn_out.bias', dim)!
		}
		ffn:       GeluFfn{
			erf_gelu:  options.erf_gelu
			up:        g.matrix(prefix + 'ffn_up.weight', ffn, dim)!
			up_bias:   g.vector(prefix + 'ffn_up.bias', ffn)!
			down:      g.matrix(prefix + 'ffn_down.weight', dim, ffn)!
			down_bias: g.vector(prefix + 'ffn_down.bias', dim)!
		}
	}
}

struct EncoderRotary {
	cosine []f32
	sine   []f32
}

fn (layer &EncoderLayer) encode(mut rows [][]f32, dim int, heads int, epsilon f32, rotary []EncoderRotary, mut backend ProjectorHandle) ! {
	mut keys := []f32{cap: rows.len * dim}
	mut values := []f32{cap: rows.len * dim}
	mut queries := [][]f32{cap: rows.len}
	config := Config{
		q_size:    dim
		kv_size:   dim
		head_size: dim / heads
		heads:     heads
		kv_heads:  heads
	}
	for i, row in rows {
		normalized := layer.attn_norm.apply(row, epsilon)
		mut q, mut k, v := layer.attention.project_qkv(normalized, config, mut backend)!
		if rotary.len > 0 {
			angles := rotary[i]
			rotate(mut q, config.head_size, .split_half, angles.cosine, angles.sine)
			rotate(mut k, config.head_size, .split_half, angles.cosine, angles.sine)
		}
		queries << q
		keys << k
		values << v
	}
	for i, query in queries {
		attended := attention(query, keys, values, config, rows.len - 1)
		mut output := backend.project(layer.attention.wo, attended)!
		add_bias(mut output, layer.attention.o_bias)
		float32.axpy_unitary(1.0, output, mut rows[i])
		normalized := layer.ffn_norm.apply(rows[i], epsilon)
		ffn := layer.ffn.project(normalized, mut backend)!
		float32.axpy_unitary(1.0, ffn, mut rows[i])
	}
}
