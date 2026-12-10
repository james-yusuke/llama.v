module engine

import math

@[params]
pub struct DryOptions {
pub mut:
	multiplier     f32
	base           f32 = 1.75
	allowed_length int = 2
	last_n         int = 64
	// Each breaker is a token sequence. V callers can use Model.dry_breakers
	// to compile text into the vocabulary's overlapping token sequences.
	breakers [][]int
}

fn (cfg DryOptions) enabled() bool {
	return cfg.multiplier != 0 && cfg.base >= 1 && cfg.last_n > 0
}

fn (mut sampler Sampler) accept_dry(token int) {
	if sampler.dry_history.len == sampler.options.dry.last_n {
		sampler.dry_history[sampler.dry_oldest] = token
		sampler.dry_oldest = (sampler.dry_oldest + 1) % sampler.dry_history.len
	} else {
		sampler.dry_history << token
	}
}

@[inline]
fn (sampler &Sampler) dry_recent(distance int) int {
	return sampler.dry_history[(sampler.dry_oldest + sampler.dry_history.len - 1 - distance) %
		sampler.dry_history.len]
}

fn (sampler &Sampler) dry_repeat_limit() int {
	size := sampler.dry_history.len
	for distance in 0 .. size {
		tails := sampler.dry_breakers[sampler.dry_recent(distance)] or { continue }
		mut longest := -1
		for tail in tails {
			if tail.len <= longest || tail.len > distance {
				continue
			}
			mut matches := true
			for i, token in tail {
				if sampler.dry_recent(distance - 1 - i) != token {
					matches = false
					break
				}
			}
			if matches {
				longest = tail.len
			}
		}
		if longest >= 0 {
			return distance - longest
		}
	}
	return size
}

// The reversed Z scan matches the pinned DRY sampler's suffix lengths and
// reuses the current matching interval as the scan advances.
fn (sampler &Sampler) dry_repetitions(limit int) []int {
	size := sampler.dry_history.len
	mut repetitions := []int{len: size}
	mut left := 0
	mut right := 0
	for start in 1 .. size {
		mut matched := 0
		if start <= right {
			within := right - start + 1
			known := repetitions[start - left]
			if known < within {
				repetitions[start] = math.min(known, limit)
				continue
			}
			matched = within
		}
		for start + matched < size && sampler.dry_recent(matched) == sampler.dry_recent(start + matched) {
			matched++
		}
		repetitions[start] = math.min(matched, limit)
		if matched > 0 {
			left = start
			right = start + matched - 1
		}
	}
	return repetitions
}

fn (mut sampler Sampler) apply_dry() {
	cfg := sampler.options.dry
	if sampler.dry_history.len <= cfg.allowed_length {
		return
	}
	limit := sampler.dry_repeat_limit()
	if limit < cfg.allowed_length {
		return
	}
	repetitions := sampler.dry_repetitions(limit)
	mut longest := map[int]int{}
	for distance in 1 .. repetitions.len {
		length := repetitions[distance]
		if length >= cfg.allowed_length {
			token := sampler.dry_recent(distance - 1)
			longest[token] = math.max(longest[token], length)
		}
	}
	max_exponent := if cfg.base > 1.000001 {
		int(f32(88.7228391) / f32(math.log(f64(cfg.base))))
	} else {
		0
	}
	for mut item in sampler.candidates {
		length := longest[item.id] or { continue }
		if item.id in sampler.dry_single_breakers {
			continue
		}
		mut exponent := length - cfg.allowed_length
		if max_exponent > 0 {
			exponent = math.min(exponent, max_exponent)
		}
		penalty := f32(f64(cfg.multiplier) * math.pow(f64(cfg.base), f64(exponent)))
		item.logit -= penalty
	}
	sampler.sorted = false
}

// dry_breakers mirrors the pinned sampler's vocabulary scan. It includes
// pieces that contain a breaker and pieces ending partway through one.
pub fn (mut model Model) dry_breakers(text []string) ![][]int {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.closed {
		return error('model is closed')
	}
	return model.tokenizer.dry_breakers(text)
}

fn (tokenizer &Tokenizer) dry_breakers(text []string) ![][]int {
	if text.len == 0 {
		return []
	}
	mut unique := map[string]bool{}
	mut pieces := []string{cap: tokenizer.tokens.len}
	for id, label in tokenizer.tokens {
		mut piece := if tokenizer.types[id] in [i32(2), 3, 5] { label } else { tokenizer.piece(id) }
		if tokenizer.space_prefix && piece.starts_with(' ') {
			piece = piece[1..]
		}
		pieces << piece
	}
	mut sequences := [][]int{}
	for original in text {
		if original == '' {
			continue
		}
		breaker := original[..math.min(original.len, 40)]
		if breaker in unique {
			continue
		}
		if unique.len == 64 {
			break
		}
		unique[breaker] = true
		mut tails := map[int][]int{}
		for id, piece in pieces {
			if piece.contains(breaker) {
				sequences << [id]
				continue
			}
			for offset in 0 .. piece.len {
				length := piece.len - offset
				if length >= breaker.len || piece[offset] != breaker[0]
					|| piece[offset..] != breaker[..length] {
					continue
				}
				tail := tails[length] or {
					encoded := tokenizer.encode_text(breaker[length..], max_int, false, false)!
					tokens := encoded[..math.min(encoded.len, 20)]
					tails[length] = tokens
					tokens
				}
				mut sequence := []int{cap: 1 + tail.len}
				sequence << id
				sequence << tail
				sequences << sequence
			}
		}
	}
	return sequences
}
