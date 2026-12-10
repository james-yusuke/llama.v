module engine

import math

struct Gemma3Config {
	embedding_scale f32
	query_scale     f32
	logit_softcap   f32
	local_rope_base f32
	sliding_window  int
	sliding_layers  []bool
}

fn read_gemma3_config(g &Gguf, dim u32, heads u32, head_size u32, layers u32, window u32) !Gemma3Config {
	softcap := g.optional[f32]('gemma3.final_logit_softcapping', 0)!
	if softcap < 0 || math.is_nan(softcap) || math.is_inf(softcap, 0) || window > 262144 {
		return error('invalid Gemma 3 softcap or attention window')
	}
	mut local_base := f32(10000)
	mut sliding := []bool{}
	if window > 0 {
		local_base = g.optional[f32]('gemma3.rope.freq_base_swa', local_base)!
		if local_base <= 0 || math.is_nan(local_base) || math.is_inf(local_base, 0) {
			return error('invalid Gemma 3 local RoPE base')
		}
		sliding = gemma3_sliding_layers(g, int(layers))!
	}
	// The 27B configuration uses the hidden width per head as its scale.
	scale_width := if layers == 62 { dim / heads } else { head_size }
	if scale_width == 0 {
		return error('invalid Gemma 3 attention scale width')
	}
	return Gemma3Config{
		embedding_scale: f32(math.sqrt(dim))
		query_scale:     1.0 / f32(math.sqrt(scale_width))
		logit_softcap:   softcap
		local_rope_base: local_base
		sliding_window:  int(window)
		sliding_layers:  sliding
	}
}

fn gemma3_sliding_layers(g &Gguf, layers int) ![]bool {
	key := 'gemma3.attention.sliding_window_pattern'
	if pattern := g.meta[key] {
		if pattern is []bool {
			return []bool{len: layers, init: index < pattern.len && pattern[index]}
		}
	}
	period := g.optional[u32](key, 6)!
	return []bool{len: layers, init: period == 0 || u32(index) % period != period - 1}
}

fn (config Gemma3Config) window_at(layer int) int {
	return if config.sliding_layers.len > 0 && config.sliding_layers[layer] {
		config.sliding_window
	} else {
		0
	}
}

fn gemma3_rope_angles(width int, base f32, factor f32, position int) ([]f32, []f32) {
	mut cosine := []f32{len: width / 2}
	mut sine := []f32{len: width / 2}
	step := math.powf(base, -2.0 / f32(width))
	scale := f32(1) / factor
	mut theta := f32(position)
	for i in 0 .. cosine.len {
		angle := theta * scale
		cosine[i] = math.cosf(angle)
		sine[i] = math.sinf(angle)
		theta *= step
	}
	return cosine, sine
}
