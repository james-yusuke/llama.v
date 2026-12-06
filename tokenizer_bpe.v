module main

import encoding.utf8
import strings

struct BpeVocabulary {
	ranks    map[string]int
	alphabet []string
	bytes    map[rune]u8
	special  map[u8][]int
}

fn new_bpe_tokenizer(g &Gguf, tokens []string, types []i32) !Tokenizer {
	pre := g.value[string]('tokenizer.ggml.pre')!
	if pre != 'smollm' || g.optional[bool]('tokenizer.ggml.add_space_prefix', false)! {
		return error('unsupported GPT-2 BPE pre-tokenizer or space prefix setting: ${pre}')
	}
	bos := g.value[u32]('tokenizer.ggml.bos_token_id')!
	eos := g.value[u32]('tokenizer.ggml.eos_token_id')!
	if bos >= u32(tokens.len) || eos >= u32(tokens.len) {
		return error('invalid GGUF special token ID')
	}

	mut vocab := map[string]int{}
	mut special := map[u8][]int{}
	for id, token in tokens {
		if token == '' {
			continue
		}
		match types[id] {
			1 {
				vocab[token] = id
			}
			2, 3, 4 {
				special[token[0]] << id
			}
			else {}
		}
	}

	// GPT-2 byte-level BPE keeps printable Latin-1 bytes and assigns the
	// remaining bytes consecutive code points starting at U+0100.
	mut alphabet := []string{len: 256}
	mut bytes := map[rune]u8{}
	mut extra := 256
	for byte in 0 .. 256 {
		mut symbol := rune(byte)
		printable := (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174
		if !printable {
			symbol = rune(extra)
			extra++
		}
		alphabet[byte] = symbol.str()
		bytes[symbol] = u8(byte)
	}

	merges := g.value[[]string]('tokenizer.ggml.merges')!
	mut ranks := map[string]int{}
	for rank, pair in merges {
		separator := pair.index(' ') or { return error('invalid BPE merge at rank ${rank}') }
		if separator == 0 || separator == pair.len - 1 || pair in ranks
			|| (pair[..separator] + pair[separator + 1..]) !in vocab {
			return error('invalid BPE merge at rank ${rank}')
		}
		ranks[pair] = rank
	}

	return Tokenizer{
		tokens:  tokens
		types:   types
		vocab:   vocab
		bos:     int(bos)
		eos:     int(eos)
		add_bos: g.optional[bool]('tokenizer.ggml.add_bos_token', false)!
		bpe:     BpeVocabulary{ ranks: ranks, alphabet: alphabet, bytes: bytes, special: special }
	}
}

fn (bpe &BpeVocabulary) decode(token string) string {
	mut raw := []u8{cap: token.len}
	for character in token.runes() {
		raw << bpe.bytes[character] or { return token }
	}
	return raw.bytestr()
}

fn (t &Tokenizer) append_bpe(prompt string, bpe &BpeVocabulary, context int, mut ids []int) ! {
	mut start := 0
	for i := 0; i < prompt.len; i++ {
		candidates := bpe.special[prompt[i]] or { continue }
		mut match_id := -1
		mut length := 0
		for id in candidates {
			token := t.tokens[id]
			if token.len > length && token.len <= prompt.len - i && prompt[i..i + token.len] == token {
				match_id = id
				length = token.len
			}
		}
		if match_id < 0 {
			continue
		}
		t.append_bpe_text(prompt[start..i], bpe, context, mut ids)!
		ids << match_id
		if ids.len > context {
			return error('prompt exceeds the ${context}-token context')
		}
		start = i + length
		i = start - 1
	}
	t.append_bpe_text(prompt[start..], bpe, context, mut ids)!
}

fn (t &Tokenizer) append_bpe_text(text string, bpe &BpeVocabulary, context int, mut ids []int) ! {
	for start := 0; start < text.len; {
		end := smollm_chunk_end(text, start)
		mut word := strings.new_builder(2 * (end - start))
		for pos in start .. end {
			word.write_string(bpe.alphabet[text[pos]])
		}
		t.append_merged(word.str(), context, mut ids)!
		start = end
	}
}

enum CharacterClass {
	letter
	number
	space
	other
}

fn character_class(character rune) CharacterClass {
	if utf8.is_letter(character) {
		return .letter
	}
	if utf8.is_number(character) {
		return .number
	}
	if utf8.is_space(character) {
		return .space
	}
	return .other
}

// SmolLM splits individual numbers first, then applies GPT-2-style splits.
// A single ASCII space can join a following word or punctuation run.
fn smollm_chunk_end(text string, start int) int {
	first, width := utf8.decode_rune_at(text, start)
	mut end := start + width
	mut class := character_class(first)
	if class == .number {
		return end
	}
	if first == `'` {
		for contraction in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
			if contraction.len <= text.len - start && text[start..start + contraction.len] == contraction {
				return start + contraction.len
			}
		}
	}
	if class == .space {
		mut last_space := start
		for end < text.len {
			next, size := utf8.decode_rune_at(text, end)
			class = character_class(next)
			if class != .space {
				break
			}
			last_space = end
			end += size
		}
		if end == text.len || class == .number {
			return end
		}
		// The whitespace pattern leaves the final space before non-whitespace.
		if last_space > start {
			return last_space
		}
		if first != ` ` {
			return end
		}
	}
	for end < text.len {
		next, size := utf8.decode_rune_at(text, end)
		if character_class(next) != class {
			break
		}
		end += size
	}
	return end
}
