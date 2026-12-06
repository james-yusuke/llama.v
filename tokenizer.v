module main

import datatypes
import math
import strconv

const space_marker = '▁'

struct Tokenizer {
	tokens       []string
	scores       []f32
	types        []i32
	vocab        map[string]int
	bytes        []int
	bos          int
	eos          int
	add_bos      bool
	space_prefix bool
}

fn new_tokenizer(g &Gguf) !Tokenizer {
	if g.value[string]('tokenizer.ggml.model')! != 'llama'
		|| g.optional[bool]('tokenizer.ggml.remove_extra_whitespaces', false)!
		|| g.optional[bool]('tokenizer.ggml.add_eos_token', false)! {
		return error('expected a Llama SentencePiece tokenizer with standard whitespace handling')
	}
	tokens := g.value[[]string]('tokenizer.ggml.tokens')!
	scores := g.value[[]f32]('tokenizer.ggml.scores')!
	types := g.value[[]i32]('tokenizer.ggml.token_type')!
	if tokens.len == 0 || scores.len != tokens.len || types.len != tokens.len {
		return error('GGUF tokenizer arrays have inconsistent lengths')
	}
	bos := g.optional[u32]('tokenizer.ggml.bos_token_id', 1)!
	eos := g.optional[u32]('tokenizer.ggml.eos_token_id', 2)!
	unknown := g.optional[u32]('tokenizer.ggml.unknown_token_id', 0)!
	if bos >= u32(tokens.len) || eos >= u32(tokens.len) || unknown >= u32(tokens.len) {
		return error('invalid GGUF special token ID')
	}
	mut vocab := map[string]int{}
	mut bytes := []int{len: 256, init: int(unknown)}
	for i, token in tokens {
		match types[i] {
			1 { // Normal vocabulary piece
				if math.is_nan(scores[i]) {
					return error('invalid SentencePiece token at ID ${i}')
				}
				if token != '' {
					vocab[token] = i
				}
			}
			6 { // Byte fallback
				if token.len != 6 || !token.starts_with('<0x') || !token.ends_with('>') {
					return error('invalid SentencePiece byte token: ${token}')
				}
				value := strconv.parse_uint(token[3..5], 16, 8)!
				bytes[int(value)] = i
			}
			else {}
		}
	}
	return Tokenizer{
		tokens:       tokens
		scores:       scores
		types:        types
		vocab:        vocab
		bytes:        bytes
		bos:          int(bos)
		eos:          int(eos)
		add_bos:      g.optional[bool]('tokenizer.ggml.add_bos_token', true)!
		space_prefix: g.optional[bool]('tokenizer.ggml.add_space_prefix', true)!
	}
}

struct Merge {
	left  int
	right int
	end   int
	score f32
}

// The heap pops the highest score first and the leftmost pair on ties.
fn (a Merge) < (b Merge) bool {
	return a.score > b.score || (a.score == b.score && a.left < b.left)
}

struct Symbol {
	start int
mut:
	end  int
	prev int
	next int
}

fn (t &Tokenizer) queue_merge(text string, symbols []Symbol, left int, mut queue datatypes.MinHeap[Merge]) {
	if left < 0 {
		return
	}
	right := symbols[left].next
	if right < 0 {
		return
	}
	end := symbols[right].end
	id := t.vocab[text[symbols[left].start..end]] or { return }
	queue.insert(Merge{ left: left, right: right, end: end, score: t.scores[id] })
}

fn (t &Tokenizer) encode(prompt string, context int) ![]int {
	mut ids := []int{}
	if t.add_bos {
		ids << t.bos
	}
	if prompt.len == 0 {
		return ids
	}
	text := (if t.space_prefix { space_marker } else { '' }) + prompt.replace(' ', space_marker)
	mut symbols := []Symbol{}
	for start := 0; start < text.len; {
		end := start + math.min(utf8_char_len(text[start]), text.len - start)
		symbols << Symbol{ start: start, end: end, prev: symbols.len - 1, next: symbols.len + 1 }
		start = end
	}
	symbols.last().next = -1
	mut queue := datatypes.MinHeap[Merge]{}
	for i in 0 .. symbols.len - 1 {
		t.queue_merge(text, symbols, i, mut queue)
	}
	for queue.len() > 0 {
		merge := queue.pop()!
		left, right := merge.left, merge.right
		// A neighboring merge can invalidate a queued pair.
		if symbols[left].next != right || symbols[right].end != merge.end || symbols[left].end != symbols[right].start {
			continue
		}
		next := symbols[right].next
		symbols[left].end = merge.end
		symbols[left].next = next
		symbols[right].next = -1
		symbols[right].end = -1
		if next >= 0 {
			symbols[next].prev = left
		}
		t.queue_merge(text, symbols, symbols[left].prev, mut queue)
		t.queue_merge(text, symbols, left, mut queue)
	}
	for i := 0; i >= 0; i = symbols[i].next {
		symbol := symbols[i]
		piece := text[symbol.start..symbol.end]
		if id := t.vocab[piece] {
			ids << id
		} else {
			for j in symbol.start .. symbol.end {
				ids << t.bytes[text[j]]
			}
		}
		if ids.len > context {
			return error('prompt exceeds the ${context}-token context')
		}
	}
	return ids
}

fn (t &Tokenizer) piece(id int) string {
	token := t.tokens[id]
	match t.types[id] {
		3, 5 { return '' } // Control and unused
		6 {
			value := strconv.parse_uint(token[3..5], 16, 8) or { return '�' }
			return [u8(value)].bytestr()
		}
		else { return token.replace(space_marker, ' ') }
	}
}
