module engine

import math

const ngram_hash_slots = 262144
const ngram_max_hits = 16380

@[params]
pub struct NgramMapOptions {
pub mut:
	size_n   int = 12
	size_m   int = 48
	min_hits int = 1
	key_only bool
}

struct NgramContinuation {
mut:
	start    int
	hits     int
	accepted int
}

struct NgramKey {
mut:
	start   int
	checked int
	hits    int
	values  [4]NgramContinuation
}

// NgramMap tracks one sequence across turns. Create a new map when replacing
// the prefix shared with earlier turns.
@[heap]
pub struct NgramMap {
	options NgramMapOptions
mut:
	index      []int
	indexed    int
	keys       []NgramKey
	prompt_len int
	previous   int
	last_key   int = -1
	last_value int
}

pub fn new_ngram_map(options NgramMapOptions) !&NgramMap {
	if options.size_n < 1 || options.size_n > 1024 || options.size_m < 1 || options.size_m > 1024 {
		return error('n-gram and m-gram sizes must be between 1 and 1024')
	}
	if options.min_hits < 1 || options.min_hits > max_u16 {
		return error('n-gram minimum hits must be between 1 and 65535')
	}
	return &NgramMap{
		options: options
		index:   []int{len: ngram_hash_slots}
	}
}

// begin starts a turn. Pass the number of history tokens before the last token,
// which is treated as the most recently sampled token.
pub fn (mut state NgramMap) begin(prefix_len int) ! {
	if prefix_len < 0 {
		return error('n-gram prompt length cannot be negative')
	}
	if prefix_len < state.previous {
		// A shortened turn can remove an earlier reasoning block and its continuations.
		cleanup := if state.prompt_len > prefix_len {
			math.max(0, prefix_len - state.options.size_n - state.options.size_m)
		} else {
			state.prompt_len
		}
		for slot, position in state.index {
			if position >= cleanup {
				state.index[slot] = 0
			}
		}
		state.indexed = math.max(0, cleanup - 1)
		mut retained := []NgramKey{cap: state.keys.len}
		for mut key in state.keys {
			if key.start >= cleanup {
				continue
			}
			if !state.options.key_only {
				mut values := [4]NgramContinuation{}
				mut count := 0
				for value in key.values {
					if value.start != 0 && value.start < cleanup
						&& value.start + state.options.size_m <= prefix_len {
						values[count] = value
						count++
					}
				}
				if count == 0 {
					continue
				}
				key.values = values
			}
			retained << key
		}
		state.keys = retained
	}
	state.last_key = -1
	state.prompt_len = prefix_len
	state.previous = prefix_len
}

fn ngram_slot(tokens []int) int {
	mut hash := u32(0)
	for token in tokens {
		hash = hash * u32(2654435761) + u32(token)
	}
	return int(hash % ngram_hash_slots)
}

fn (mut state NgramMap) index_matches(history []int, pattern []int, first int, stop int) int {
	mut position := 0
	for start := first; start > stop; start-- {
		tokens := history[start..start + pattern.len]
		if position == 0 && tokens == pattern {
			position = start
		}
		slot := ngram_slot(tokens)
		if state.index[slot] == 0 {
			state.index[slot] = start
		}
	}
	return position
}

fn (mut state NgramMap) lookup_ngram(history []int, pattern []int, last_searchable int) int {
	position := state.index[ngram_slot(pattern)]
	cached := position > 0 && position < last_searchable
		&& history[position..position + pattern.len] == pattern
	// The pinned index keeps the first position in a hash slot. Search the
	// original prompt and newly generated history as separate descending ranges.
	prompt_match := state.index_matches(history, pattern,
		state.prompt_len - pattern.len - state.options.size_m - 1, state.indexed)
	new_match := state.index_matches(history, pattern, last_searchable,
		math.max(state.prompt_len, state.indexed))
	state.indexed = math.max(last_searchable, state.indexed)
	return if cached {
		position
	} else if prompt_match > 0 {
		prompt_match
	} else {
		new_match
	}
}

fn (mut key NgramKey) preferred_value(history []int, pattern []int, position int, length int) ?int {
	for start in key.checked .. position + 1 {
		offset := start + pattern.len
		if history[start..offset] != pattern {
			continue
		}
		for mut value in key.values {
			if value.start == 0 {
				value = NgramContinuation{
					start:    offset
					accepted: length
				}
			}
			if history[offset..offset + length] == history[value.start..value.start + length] {
				value.hits = math.min(value.hits + 1, ngram_max_hits)
				break
			}
		}
	}
	key.checked = position
	mut best := 0
	mut total := 0
	for i, value in key.values {
		total += value.hits
		if value.hits > key.values[best].hits {
			best = i
		}
	}
	best_hits := key.values[best].hits
	if best_hits < 2 * (total - best_hits) {
		return none
	}
	return best
}

// propose returns a continuation for the suffix of history, including the last
// token already committed to the target sequence.
pub fn (mut state NgramMap) propose(history []int) ![]int {
	state.last_key = -1
	n, m := state.options.size_n, state.options.size_m
	previous := history.len - 1
	if previous < 2 * n + m {
		return []
	}
	if previous < state.previous {
		return error('call n-gram begin before shortening the token history')
	}
	state.previous = previous
	pattern := history[history.len - n..]
	position := state.lookup_ngram(history, pattern, previous - n - m - 1)
	if position == 0 {
		return []
	}
	mut index := state.keys.len
	for i, key in state.keys {
		if history[key.start..key.start + n] == pattern {
			index = i
			break
		}
	}
	if index == state.keys.len {
		state.keys << NgramKey{
			start:  position
			values: [4]NgramContinuation{init: NgramContinuation{ accepted: m }}
		}
	}
	mut key := &state.keys[index]
	key.hits = math.min(key.hits + 1, ngram_max_hits)
	mut value := 0
	if !state.options.key_only {
		if key.hits < state.options.min_hits {
			return []
		}
		value = key.preferred_value(history, pattern, position, m) or { return [] }
	}
	state.last_key = index
	state.last_value = value
	start := position + n
	length := math.min(m, key.values[value].accepted)
	return history[start..start + length].clone()
}

// accept feeds the verified prefix length back to the last proposal.
pub fn (mut state NgramMap) accept(count int) {
	if state.last_key >= 0 {
		state.keys[state.last_key].values[state.last_value].accepted = math.min(math.max(count,
			0), state.options.size_m)
	}
}
