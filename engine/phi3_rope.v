module engine

import math

struct Phi3Rope {
	original_context int
	amplitude        f32 = 1
	short_factors    []f32
	long_factors     []f32
}

fn read_phi3_rope(g &Gguf, width u32, context u32) !Phi3Rope {
	original := g.optional[u32]('phi3.rope.scaling.original_context_length', context)!
	attention_scale := g.optional[f32]('phi3.rope.scaling.attn_factor', 1)!
	yarn_scale := g.optional[f32]('phi3.rope.scaling.yarn_attn_factor', 1)!
	extension := g.optional[f32]('phi3.rope.scaling.yarn_ext_factor', -1)!
	amplitude := attention_scale * yarn_scale
	if attention_scale <= 0 || yarn_scale <= 0
		|| amplitude <= 0 || math.is_nan(amplitude) || math.is_inf(amplitude, 0) {
		return error('invalid Phi-3 RoPE attention scale')
	}
	if extension > 0 || math.is_nan(extension) || math.is_inf(extension, 0) {
		return error('Phi-3 YaRN extrapolation is unsupported')
	}
	return Phi3Rope{
		original_context: int(original)
		amplitude:        amplitude
		short_factors:    read_phi3_rope_factors(g, 'rope_factors_short.weight', int(width / 2))!
		long_factors:     read_phi3_rope_factors(g, 'rope_factors_long.weight', int(width / 2))!
	}
}

fn read_phi3_rope_factors(g &Gguf, name string, length int) ![]f32 {
	info := g.tensors[name] or { return []f32{} }
	if info.kind != .fp32 {
		return error('${name} must contain F32 RoPE factors')
	}
	factors := g.vector(name, length)!
	for i, factor in factors {
		if factor <= 0 || math.is_nan(factor) || math.is_inf(factor, 0) {
			return error('invalid ${name} RoPE factor at index ${i}')
		}
	}
	return factors
}

fn (rope &Phi3Rope) uses_long_factors(capacity int) bool {
	// llama.cpp selects factors from the per-sequence context padded to 256 positions.
	return ((capacity + 255) / 256) * 256 > rope.original_context
}

fn (rope &Phi3Rope) factors(capacity int) []f32 {
	return if rope.uses_long_factors(capacity) { rope.long_factors } else { rope.short_factors }
}

fn (rope &Phi3Rope) context_dependent() bool {
	if rope.short_factors.len == 0 {
		return rope.long_factors.any(it != 1)
	}
	if rope.long_factors.len == 0 {
		return rope.short_factors.any(it != 1)
	}
	return rope.short_factors != rope.long_factors
}
