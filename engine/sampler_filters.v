module engine

import datatypes
import math

fn (a SampleCandidate) < (b SampleCandidate) bool {
	return a.logit < b.logit || (a.logit == b.logit && a.id > b.id)
}

fn (mut sampler Sampler) sort_candidates() {
	if !sampler.sorted {
		sampler.candidates.sort(a > b)
		sampler.sorted = true
	}
}

fn (mut sampler Sampler) normalize() ! {
	best := sampler.best_candidate()!
	maximum := sampler.candidates[best].logit
	mut total := f32(0)
	for mut item in sampler.candidates {
		item.probability = probability_weight(item.logit - maximum)
		total += item.probability
	}
	for mut item in sampler.candidates {
		item.probability /= total
	}
}

fn (mut sampler Sampler) apply_penalties() {
	cfg := sampler.options
	for mut item in sampler.candidates {
		count := sampler.counts[item.id] or { continue }
		if item.logit <= 0 {
			item.logit *= cfg.repeat_penalty
		} else {
			item.logit /= cfg.repeat_penalty
		}
		item.logit -= f32(count) * cfg.frequency_penalty + cfg.presence_penalty
	}
	sampler.sorted = false
}

fn (mut sampler Sampler) apply_top_n_sigma() {
	n := sampler.options.top_n_sigma
	if n <= 0 || sampler.candidates.len <= 1 {
		return
	}
	mut maximum := f32(math.inf(-1))
	mut total := f32(0)
	mut count := 0
	for item in sampler.candidates {
		if !math.is_inf(item.logit, -1) {
			maximum = math.max(maximum, item.logit)
			total += item.logit
			count++
		}
	}
	mean := total / f32(count)
	mut squared := f32(0)
	for item in sampler.candidates {
		if !math.is_inf(item.logit, -1) {
			delta := f64(item.logit - mean)
			squared = f32(f64(squared) + delta * delta)
		}
	}
	threshold := maximum - n * math.sqrtf(squared / f32(count))
	for mut item in sampler.candidates {
		if item.logit < threshold {
			item.logit = f32(math.inf(-1))
		}
	}
}

fn (mut sampler Sampler) apply_top_k() {
	k := math.min(sampler.options.top_k, sampler.candidates.len)
	if k <= 0 {
		return
	}
	if !sampler.sorted && k < sampler.candidates.len / 4 {
		// Keep only k items in the heap for large vocabularies.
		mut best := datatypes.MinHeap[SampleCandidate]{}
		for item in sampler.candidates[..k] {
			best.insert(item)
		}
		for item in sampler.candidates[k..] {
			worst := best.peek() or { return }
			if item > worst {
				best.pop() or { return }
				best.insert(item)
			}
		}
		for i := k - 1; i >= 0; i-- {
			sampler.candidates[i] = best.pop() or { return }
		}
		sampler.sorted = true
	} else {
		sampler.sort_candidates()
	}
	sampler.candidates.trim(k)
}

fn (mut sampler Sampler) apply_top_p() ! {
	if sampler.options.top_p >= 1 {
		return
	}
	sampler.normalize()!
	sampler.sort_candidates()
	mut total := f32(0)
	for i, item in sampler.candidates {
		total += item.probability
		if total >= sampler.options.top_p && i + 1 >= sampler.options.min_keep {
			sampler.candidates.trim(i + 1)
			break
		}
	}
}

fn (mut sampler Sampler) apply_min_p() ! {
	if sampler.options.min_p <= 0 {
		return
	}
	best := sampler.best_candidate()!
	threshold := sampler.candidates[best].logit + math.logf(sampler.options.min_p)
	if !sampler.sorted {
		mut count := 0
		for item in sampler.candidates {
			if item.logit >= threshold {
				count++
			}
		}
		if count >= sampler.options.min_keep {
			mut keep := 0
			for item in sampler.candidates {
				if item.logit >= threshold {
					sampler.candidates[keep] = item
					keep++
				}
			}
			sampler.candidates.trim(keep)
			return
		}
		sampler.sort_candidates()
	}
	for i in 1 .. sampler.candidates.len {
		if sampler.candidates[i].logit < threshold && i >= sampler.options.min_keep {
			sampler.candidates.trim(i)
			return
		}
	}
}

fn (sampler &Sampler) entropy() f32 {
	mut result := f32(0)
	for item in sampler.candidates {
		if item.probability > 0 {
			result -= item.probability * math.logf(item.probability)
		}
	}
	return result
}

struct TypicalCandidate {
	candidate SampleCandidate
	distance  f32
}

fn (mut sampler Sampler) apply_typical() ! {
	if sampler.options.typical_p >= 1 {
		return
	}
	sampler.sort_candidates()
	sampler.normalize()!
	entropy := sampler.entropy()
	mut ordered := []TypicalCandidate{cap: sampler.candidates.len}
	for item in sampler.candidates {
		ordered << TypicalCandidate{
			candidate: item
			distance:  math.abs(-math.logf(item.probability) - entropy)
		}
	}
	ordered.sort_with_compare(fn (a &TypicalCandidate, b &TypicalCandidate) int {
		if a.distance == b.distance {
			return a.candidate.id - b.candidate.id
		}
		return if a.distance < b.distance { -1 } else { 1 }
	})
	mut total := f32(0)
	for i, item in ordered {
		sampler.candidates[i] = item.candidate
		total += item.candidate.probability
		if total > sampler.options.typical_p && i + 1 >= sampler.options.min_keep {
			sampler.candidates.trim(i + 1)
			break
		}
	}
	sampler.sorted = false
}

fn (mut sampler Sampler) apply_xtc() ! {
	cfg := sampler.options
	if cfg.xtc_probability <= 0 || cfg.xtc_threshold > 0.5 || sampler.candidates.len < 2 {
		return
	}
	if sampler.xtc_draw.uniform_f32() > cfg.xtc_probability {
		return
	}
	sampler.sort_candidates()
	sampler.normalize()!
	mut last := 0
	for i, item in sampler.candidates {
		if item.probability < cfg.xtc_threshold {
			break
		}
		last = i
	}
	if last > 0 && sampler.candidates.len - last >= cfg.min_keep {
		sampler.candidates.delete_many(0, last)
	}
}

fn (mut sampler Sampler) apply_temperature() ! {
	cfg := sampler.options
	mut temperature := cfg.temperature
	if cfg.dynamic_range > 0 {
		if sampler.candidates.len <= 1 {
			return
		}
		sampler.sort_candidates()
		sampler.normalize()!
		max_entropy := -math.logf(1.0 / f32(sampler.candidates.len))
		scaled := math.powf(sampler.entropy() / max_entropy, cfg.dynamic_exponent)
		minimum := math.max(f32(0), temperature - cfg.dynamic_range)
		temperature = minimum + (temperature + cfg.dynamic_range - minimum) * scaled
	}
	if temperature <= 0 {
		best := sampler.best_candidate()!
		for i, mut item in sampler.candidates {
			if i != best {
				item.logit = f32(math.inf(-1))
			}
		}
	} else {
		for mut item in sampler.candidates {
			item.logit /= temperature
		}
	}
}
