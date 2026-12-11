module engine

import math

fn (mut sampler Sampler) select_mirostat(vocab_size int) !int {
	sampler.sort_candidates()
	sampler.normalize()!
	mut keep := sampler.candidates.len
	match sampler.options.mirostat {
		1 { keep = sampler.mirostat_v1_cutoff(vocab_size) }
		2 {
			for i, candidate in sampler.candidates {
				if -f32(math.log2(candidate.probability)) > sampler.mirostat_mu {
					keep = math.max(i, 1)
					break
				}
			}
		}
		else {}
	}
	sampler.candidates.trim(keep)
	id := sampler.select_distribution()!
	sampler.observe_mirostat(id)
	return id
}

fn (mut sampler Sampler) observe_mirostat(id int) {
	for candidate in sampler.candidates {
		if candidate.id == id {
			surprise := -f32(math.log2(candidate.probability))
			sampler.mirostat_mu -= sampler.options.mirostat_eta * (surprise - sampler.options.mirostat_tau)
			break
		}
	}
}

fn (sampler &Sampler) mirostat_v1_cutoff(vocab_size int) int {
	// The pinned CLI estimates the Zipf slope from its first 100 candidates.
	count := math.min(100, sampler.candidates.len)
	mut numerator := f32(0)
	mut denominator := f32(0)
	for i in 0 .. count - 1 {
		next := sampler.candidates[i + 1].probability
		if next == 0 {
			break
		}
		t := math.logf(f32(i + 2) / f32(i + 1))
		b := math.logf(sampler.candidates[i].probability / next)
		numerator += t * b
		denominator += t * t
	}
	if numerator <= 0 || denominator == 0 {
		return 1
	}
	slope := numerator / denominator
	epsilon := slope - 1
	divisor := 1 - math.powf(f32(vocab_size), -epsilon)
	factor := if divisor == 0 { 1 / math.logf(f32(vocab_size)) } else { epsilon / divisor }
	k := math.powf(factor * math.powf(2, sampler.mirostat_mu), 1 / slope)
	if math.is_nan(k) || k < 1 {
		return 1
	}
	if k >= f32(sampler.candidates.len) {
		return sampler.candidates.len
	}
	return int(k)
}
