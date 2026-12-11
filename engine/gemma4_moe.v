module engine

import math
import vsl.float.float32

struct Gemma4Moe {
	shared       DenseFfn
	routed       MoeFfn
	router_scale []f32
	routed_norm  []f32
	shared_post  []f32
	routed_post  []f32
}

fn load_gemma4_ffn(g &Gguf, prefix string, c Config, expert_width int) !(FeedForward, int) {
	shared := load_dense_ffn(g, prefix, c)!
	name := prefix + 'ffn_gate_inp.weight'
	if name !in g.tensors {
		return shared, 3
	}
	if c.expert_count == 0 || expert_width == 0 {
		return error('Gemma 4 layer ${prefix} has a router without expert dimensions')
	}
	router := g.matrix(name, c.expert_count, c.dim)!
	router_scale := g.vector(prefix + 'ffn_gate_inp.scale', c.dim)!
	if router_scale.any(math.is_nan(it) || math.is_inf(it, 0)) {
		return error('invalid Gemma 4 router input scale: ${prefix}ffn_gate_inp.scale')
	}
	experts, extra := load_gemma4_experts(g, prefix, c, expert_width)!
	return Gemma4Moe{
		shared:       shared
		routed:       MoeFfn{ router: router, experts: experts }
		router_scale: router_scale
		routed_norm:  g.vector(prefix + 'pre_ffw_norm_2.weight', c.dim)!
		shared_post:  g.vector(prefix + 'post_ffw_norm_1.weight', c.dim)!
		routed_post:  g.vector(prefix + 'post_ffw_norm_2.weight', c.dim)!
	}, 8 + extra
}

fn load_gemma4_experts(g &Gguf, prefix string, c Config, width int) !([]DenseFfn, int) {
	fused_name := prefix + 'ffn_gate_up_exps.weight'
	fused := fused_name in g.tensors
	gate := if fused {
		[]&WeightMatrix{}
	} else {
		g.expert_matrices(prefix + 'ffn_gate_exps.weight', width, c.dim, c.expert_count)!
	}
	up := if fused {
		g.expert_matrices(fused_name, 2 * width, c.dim, c.expert_count)!
	} else {
		g.expert_matrices(prefix + 'ffn_up_exps.weight', width, c.dim, c.expert_count)!
	}
	down := g.expert_matrices(prefix + 'ffn_down_exps.weight', c.dim, width, c.expert_count)!
	mut experts := []DenseFfn{cap: c.expert_count}
	for i in 0 .. c.expert_count {
		experts << DenseFfn{
			gate:     if fused { unsafe { nil } } else { gate[i] }
			up:       up[i]
			down:     down[i]
			use_gelu: true
		}
	}
	return experts, if fused { 2 } else { 3 }
}

fn (ffn &Gemma4Moe) project(shared_input []f32, residual []f32, c Config, mut backend ProjectorHandle) ![]f32 {
	shared := ffn.shared.project(shared_input, mut backend)!
	mut result := rms_norm(shared, ffn.shared_post, c.epsilon, round_variance: true)
	// The router reads the post-attention residual with its own RMS normalization.
	rms := ggml_rms_scale(residual, c.epsilon)
	dim_scale := f32(1) / c.gemma.embedding_scale
	router_input := []f32{len: c.dim, init: residual[index] * rms * dim_scale * ffn.router_scale[index]}
	logits := backend.project(ffn.routed.router, router_input)!
	routed_input := rms_norm(residual, ffn.routed_norm, c.epsilon, round_variance: true)
	routed := ffn.routed.project_experts(routed_input, logits, c, mut backend)!
	float32.axpy_unitary(1, rms_norm(routed, ffn.routed_post, c.epsilon, round_variance: true), mut result)
	return result
}
