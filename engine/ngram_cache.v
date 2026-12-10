module engine

import encoding.binary
import math
import os

const ngram_cache_empty = -1
const ngram_cache_max_order = 4
const ngram_cache_key_bytes = ngram_cache_max_order * 4
const ngram_cache_static_order = 2
const ngram_cache_draft_tokens = 8

struct NgramCacheThresholds {
	samples [ngram_cache_max_order]int
	percent [ngram_cache_max_order]int
}

const ngram_cache_lax = NgramCacheThresholds{
	samples: [2, 2, 1, 1]!
	percent: [66, 50, 50, 50]!
}
const ngram_cache_strict = NgramCacheThresholds{
	samples: [4, 3, 2, 2]!
	percent: [75, 66, 66, 66]!
}

@[heap]
struct NgramCounts {
mut:
	tokens map[int]u32
}

// Cache keys are four little-endian token IDs, padded with -1.
type NgramTable = map[string]&NgramCounts

@[params]
pub struct NgramCacheOptions {
pub:
	static_path  string
	dynamic_path string
}

// NgramCache proposes continuations for one committed token history.
@[heap]
pub struct NgramCache {
	corpus       NgramTable
	dynamic_path string
mut:
	context  NgramTable
	dynamic  NgramTable
	pending  NgramTable
	observed int
}

pub fn new_ngram_cache(options NgramCacheOptions) !&NgramCache {
	static_path := ngram_cache_path(options.static_path)
	dynamic_path := ngram_cache_path(options.dynamic_path)
	if static_path != '' && dynamic_path != '' {
		same_path := $if windows { static_path.to_lower() == dynamic_path.to_lower() } $else { static_path == dynamic_path }
		if same_path {
			return error('the static and dynamic n-gram caches require different paths')
		}
	}
	corpus := if static_path != '' { read_ngram_table(static_path, false)! } else { NgramTable{} }
	dynamic := if dynamic_path != '' { read_ngram_table(dynamic_path, true)! } else { NgramTable{} }
	return &NgramCache{
		corpus:       corpus
		dynamic:      dynamic
		dynamic_path: dynamic_path
	}
}

fn ngram_cache_path(path string) string {
	if path == '' {
		return ''
	}
	if os.exists(path) {
		return os.real_path(path)
	}
	return os.join_path(os.real_path(os.dir(path)), os.file_name(path))
}

fn ngram_cache_key(tokens []int) string {
	mut key := [ngram_cache_key_bytes]u8{init: 0xff}
	for i, token in tokens {
		binary.little_endian_put_u32_at(mut key[..], u32(token), i * 4)
	}
	return key[..].bytestr()
}

fn (mut table NgramTable) record(key string, token int) {
	mut counts := table[key] or {
		row := &NgramCounts{}
		table[key] = row
		row
	}
	counts.tokens[token] = math.min(counts.tokens[token] + 1, u32(max_i32))
}

// begin starts another committed history while retaining prior counts.
pub fn (mut cache NgramCache) begin() {
	cache.observed = 0
}

fn (mut cache NgramCache) observe(history []int) ! {
	if history.len < cache.observed {
		return error('call n-gram cache begin before replacing the token history')
	}
	for token in history[cache.observed..] {
		if token < 0 {
			return error('n-gram cache requires nonnegative token IDs')
		}
	}
	for order in 1 .. ngram_cache_max_order + 1 {
		for end in math.max(cache.observed, order) .. history.len {
			key := ngram_cache_key(history[end - order..end])
			cache.context.record(key, history[end])
			if cache.dynamic_path != '' {
				cache.pending.record(key, history[end])
			}
		}
	}
	cache.observed = history.len
}

// Count products use the exact score in hundredths. Splitting the score keeps
// corpus weighting and confidence checks within u64 for every on-disk count.
// Use the lower token ID when scores tie to keep proposals deterministic.
fn best_ngram_candidate(counts &NgramCounts, corpus &NgramCounts, min_samples int, min_percent int) int {
	mut best := ngram_cache_empty
	mut best_count := u32(0)
	mut best_weight := u64(0)
	mut best_remainder := u32(0)
	mut total := u64(0)
	for token, count in counts.tokens {
		total += u64(count)
		boost := corpus.tokens[token] or { u32(0) }
		weight := if boost == 0 { u64(count / 100) } else { u64(count) * boost }
		remainder := if boost == 0 { count % 100 } else { u32(0) }
		if best == ngram_cache_empty || weight > best_weight
			|| (weight == best_weight && (remainder > best_remainder
				|| (remainder == best_remainder && token < best))) {
			best = token
			best_count = count
			best_weight = weight
			best_remainder = remainder
		}
	}
	if total < u64(min_samples) || total > u64(best_count) * 100 / u64(min_percent) {
		return ngram_cache_empty
	}
	return best
}

fn (table &NgramTable) draft_token(keys []string, corpus &NgramCounts, thresholds NgramCacheThresholds) int {
	for i := keys.len - 1; i >= 0; i-- {
		counts := (*table)[keys[i]] or { continue }
		token := best_ngram_candidate(counts, corpus, thresholds.samples[i], thresholds.percent[i])
		if token != ngram_cache_empty {
			return token
		}
	}
	return ngram_cache_empty
}

// propose indexes new committed tokens and drafts up to eight tokens using
// context counts, remembered generations and the static corpus, in that order.
pub fn (mut cache NgramCache) propose(history []int) ![]int {
	cache.observe(history)!
	if history.len < ngram_cache_static_order {
		return []
	}
	start := math.max(0, history.len - ngram_cache_max_order)
	mut chain := []int{cap: ngram_cache_max_order + ngram_cache_draft_tokens}
	chain << history[start..]
	prefix_len := chain.len
	for _ in 0 .. ngram_cache_draft_tokens {
		end := chain.len
		mut keys := []string{cap: ngram_cache_max_order}
		for order in 1 .. math.min(ngram_cache_max_order, end) + 1 {
			keys << ngram_cache_key(chain[end - order..end])
		}
		corpus := cache.corpus[keys[ngram_cache_static_order - 1]] or { &NgramCounts{} }
		mut token := cache.context.draft_token(keys, corpus, ngram_cache_lax)
		if token == ngram_cache_empty {
			token = cache.dynamic.draft_token(keys, corpus, ngram_cache_strict)
		}
		if token == ngram_cache_empty {
			token = best_ngram_candidate(corpus, NgramCounts{}, ngram_cache_lax.samples[ngram_cache_static_order - 1],
				ngram_cache_lax.percent[ngram_cache_static_order - 1])
		}
		if token == ngram_cache_empty {
			break
		}
		chain << token
	}
	return chain[prefix_len..].clone()
}

// accept leaves the cache unchanged. Only committed histories contribute counts.
pub fn (mut cache NgramCache) accept(_ int) {}

// save merges newly observed counts into the current dynamic file. A
// successful save clears the pending counts so later saves only add new data.
pub fn (mut cache NgramCache) save() ! {
	path := cache.dynamic_path
	if path == '' || (cache.pending.len == 0 && os.exists(path)) {
		return
	}
	cache.dynamic = merge_ngram_file(path, cache.pending)!
	cache.pending.clear()
}
