module engine

import math

struct MropePosition {
	axes [4]int
}

fn mrope_text_position(position int) MropePosition {
	return MropePosition{ axes: [position, position, position, 0]! }
}

struct Qwen3VLConfig {
	rope_axes        []int
	deepstack_layers int
}

fn read_qwen3vl_config(g &Gguf, rope_width u32, layers u32) !Qwen3VLConfig {
	deepstack_layers := g.optional[u32]('qwen3vl.n_deepstack_layers', 0)!
	if deepstack_layers > layers {
		return error('Qwen3VL DeepStack has more entries than decoder layers')
	}
	sections := g.value[[]u32]('qwen3vl.rope.dimension_sections')!
	mut frequencies := u64(0)
	for section in sections {
		frequencies += section
	}
	if frequencies == 0 || frequencies > rope_width {
		return error('invalid Qwen3VL interleaved M-RoPE dimensions')
	}
	mut axes := []int{len: int(rope_width / 2)}
	for i in 0 .. axes.len {
		sector := i % int(frequencies)
		axis := sector % 3
		axes[i] = if u64(sector) < 3 * u64(sections[axis]) { axis } else { 3 }
	}
	return Qwen3VLConfig{ rope_axes: axes, deepstack_layers: int(deepstack_layers) }
}

fn (config Qwen3VLConfig) angles(base f32, position MropePosition) ([]f32, []f32) {
	mut theta := [f32(position.axes[0]), f32(position.axes[1]), f32(position.axes[2]),
		f32(position.axes[3])]!
	step := math.powf(base, -1.0 / f32(config.rope_axes.len))
	mut cosine := []f32{len: config.rope_axes.len}
	mut sine := []f32{len: config.rope_axes.len}
	for i, axis in config.rope_axes {
		cosine[i] = math.cosf(theta[axis])
		sine[i] = math.sinf(theta[axis])
		for j in 0 .. 4 {
			theta[j] *= step
		}
	}
	return cosine, sine
}
