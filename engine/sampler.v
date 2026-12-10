module engine

import math
import rand

pub fn sample(mut logits []f32, temperature f64) !int {
	mut best := 0
	for i, logit in logits {
		if math.is_nan(logit) || math.is_inf(logit, 0) {
			return error('inference produced non-finite logits')
		}
		if logit > logits[best] {
			best = i
		}
	}
	if temperature == 0 {
		return best
	}
	maximum := logits[best]
	mut total := f64(0)
	for i, logit in logits {
		logits[i] = f32(math.exp((f64(logit) - maximum) / temperature))
		total += logits[i]
	}
	mut target := rand.f64() * total
	for i, weight in logits {
		target -= weight
		if target < 0 {
			return i
		}
	}
	return best
}
