module engine

import math

fn (mut sampler Sampler) reset_adaptive() {
	rate := f32(1) - sampler.options.adaptive_decay
	sampler.adaptive_weighted_sum = sampler.options.adaptive_target / rate
	sampler.adaptive_total_weight = 1 / rate
	sampler.adaptive_pending = -1
}

fn (mut sampler Sampler) accept_adaptive(token int) {
	if sampler.adaptive_pending >= 0 && sampler.adaptive_pending == token {
		decay := sampler.options.adaptive_decay
		sampler.adaptive_weighted_sum = sampler.adaptive_original + decay * sampler.adaptive_weighted_sum
		sampler.adaptive_total_weight = 1 + decay * sampler.adaptive_total_weight
	}
	sampler.adaptive_pending = -1
}

// Sample the already-normalized probabilities. Consume a draw for singleton
// arrays as the pinned libc++ reference does.
fn (mut sampler Sampler) draw_adaptive_index() int {
	mut sum := f64(0)
	for item in sampler.candidates {
		sum += f64(item.probability)
	}
	dart := sampler.draw.uniform_f64() * sum
	mut cumulative := f64(0)
	mut last := 0
	for i, item in sampler.candidates {
		if item.probability == 0 {
			continue
		}
		cumulative += f64(item.probability)
		if cumulative > dart {
			return i
		}
		last = i
	}
	return last
}

fn (mut sampler Sampler) select_adaptive() !int {
	sampler.normalize()!
	if sampler.options.adaptive_target < 0 {
		return sampler.candidates[sampler.draw_adaptive_index()].id
	}
	target := f32(math.clamp(2 * sampler.options.adaptive_target -
		sampler.adaptive_weighted_sum / sampler.adaptive_total_weight, 0, 1))
	mut original := []f32{cap: sampler.candidates.len}
	for mut item in sampler.candidates {
		original << item.probability
		if !math.is_inf(item.logit, -1) {
			distance := f32(math.abs((item.probability - target) * (f32(1) / 0.3)))
			item.logit = 5 - 10 * distance * distance / (1 + distance)
		}
	}
	sampler.sorted = false
	sampler.normalize()!
	selected := sampler.draw_adaptive_index()
	sampler.adaptive_pending = sampler.candidates[selected].id
	sampler.adaptive_original = original[selected]
	return sampler.adaptive_pending
}
