module engine

import sync

const ngram_mod_slots = 4 * 1024 * 1024
const ngram_mod_empty = -1

@[params]
pub struct NgramModOptions {
pub mut:
	n_match int = 24
	n_max   int = 64
	n_min   int = 48
}

@[heap]
struct NgramModIndex {
	options NgramModOptions
mut:
	guard  &sync.Mutex = sync.new_mutex()
	tokens []int
	used   int
}

// NgramMod keeps one sequence's cursor and feedback in a shared token index.
@[heap]
pub struct NgramMod {
mut:
	index         &NgramModIndex
	indexed       int
	last_draft    int
	reject_streak int
}

pub fn new_ngram_mod(options NgramModOptions) !&NgramMod {
	if options.n_match < 1 || options.n_match > 1024
		|| options.n_min < 0 || options.n_min > 1024 || options.n_max < 0 || options.n_max > 1024 {
		return error('n-gram match length must be 1 to 1024 and continuation lengths 0 to 1024')
	}
	mut state := &NgramMod{
		index: &NgramModIndex{
			options: options
			tokens:  []int{len: ngram_mod_slots}
		}
	}
	state.index.clear_tokens()
	return state
}

// new_sequence creates independent feedback state over the same index.
pub fn (mut state NgramMod) new_sequence() &NgramMod {
	return &NgramMod{ index: state.index }
}

fn (mut index NgramModIndex) clear_tokens() {
	for i in 0 .. index.tokens.len {
		index.tokens[i] = ngram_mod_empty
	}
	index.used = 0
}

fn ngram_mod_slot(tokens []int) int {
	mut hash := u64(0)
	for token in tokens {
		hash = hash * u64(6364136223846793005) + u64(token)
	}
	return int(hash % ngram_mod_slots)
}

fn (mut state NgramMod) update(prefix []int) {
	n := state.index.options.n_match
	end := prefix.len - n
	for start in state.indexed .. end {
		slot := ngram_mod_slot(prefix[start..start + n])
		if state.index.tokens[slot] == ngram_mod_empty {
			state.index.used++
		}
		state.index.tokens[slot] = prefix[start + n]
	}
	state.indexed = end
}

// begin ingests a turn's prompt up to its last token, which is passed in history
// when proposing. The index can carry useful continuations across turns.
pub fn (mut state NgramMod) begin(prefix []int) {
	state.index.guard.lock()
	defer { state.index.guard.unlock() }
	state.indexed = 0
	state.last_draft = 0
	if prefix.len < state.index.options.n_match {
		return
	}
	state.update(prefix)
	if state.index.used > ngram_mod_slots / 4 {
		state.index.clear_tokens()
	}
}

// propose follows the indexed continuation of the current suffix, including
// the last token already committed to the target sequence.
pub fn (mut state NgramMod) propose(history []int) ![]int {
	state.index.guard.lock()
	defer { state.index.guard.unlock() }
	state.last_draft = 0
	opts := state.index.options
	n := opts.n_match
	previous := history.len - 1
	if previous < n || opts.n_max == 0 {
		return []
	}
	if previous - n < state.indexed {
		return error('call n-gram mod begin before shortening the token history')
	}
	// Update in groups to amortize hashing while decoding.
	if previous > state.indexed + 32 {
		state.update(history[..previous])
	}
	mut chain := []int{cap: n + opts.n_max}
	chain << history[history.len - n..]
	for i in 0 .. opts.n_max {
		token := state.index.tokens[ngram_mod_slot(chain[i..i + n])]
		if token == ngram_mod_empty {
			if i < opts.n_min {
				return []
			}
			break
		}
		chain << token
	}
	state.last_draft = chain.len - n
	return chain[n..].clone()
}

// accept resets the index after five consecutive drafts with fewer than a
// quarter of their proposed tokens accepted.
pub fn (mut state NgramMod) accept(count int) {
	state.index.guard.lock()
	defer { state.index.guard.unlock() }
	if state.last_draft == 0 {
		return
	}
	if count >= (state.last_draft + 3) / 4 {
		state.reject_streak = 0
		return
	}
	state.reject_streak++
	if state.reject_streak >= 5 {
		state.index.clear_tokens()
		state.reject_streak = 0
		state.indexed = 0
	}
}
