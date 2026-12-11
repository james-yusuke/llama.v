module engine

struct SpmFragment {
	start int
	end   int
	token int = -1
}

fn (t &Tokenizer) append_spm(prompt string, context int, parse_special bool, mut ids []int) ! {
	mut fragments := [SpmFragment{ end: prompt.len }]
	// Reserve longer special tokens first, including user-defined whitespace
	// pieces. Normal SentencePiece merges cannot cross these boundaries.
	for id in t.spm_special {
		if !parse_special && t.types[id] != 4 {
			continue
		}
		token := t.tokens[id]
		if !prompt.contains(token) {
			continue
		}
		strip_after := t.spm_rstrip && token !in ['<unk>', '<s>', '<|endoftext|>']
		mut split := []SpmFragment{cap: fragments.len}
		for fragment in fragments {
			if fragment.token >= 0 {
				split << fragment
				continue
			}
			mut start := fragment.start
			for start + token.len <= fragment.end {
				at := prompt[..fragment.end].index_after(token, start) or { break }
				if at > start {
					split << SpmFragment{ start: start, end: at }
				}
				start = at + token.len
				split << SpmFragment{ start: at, end: start, token: id }
				if strip_after {
					for start < fragment.end && (prompt[start] == ` `
						|| (prompt[start] >= 9 && prompt[start] <= 13)) {
						start++
					}
				}
			}
			if start < fragment.end {
				split << SpmFragment{ start: start, end: fragment.end }
			}
		}
		fragments = split.clone()
	}
	mut prepend := t.space_prefix
	for fragment in fragments {
		if fragment.token >= 0 {
			ids << fragment.token
			if ids.len > context {
				return error('prompt exceeds the ${context}-token context')
			}
			prepend = t.space_prefix && !t.space_first
			continue
		}
		mut text := prompt[fragment.start..fragment.end].replace(' ', space_marker)
		if prepend && (!t.space_first || !text.starts_with(space_marker)) {
			text = space_marker + text
		}
		t.append_merged(text, context, mut ids)!
		prepend = false
	}
}
