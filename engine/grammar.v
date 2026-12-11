module engine

import math

struct GrammarToken {
	id    int
	piece string
	end   bool
}

struct GrammarNode {
	at   int
	tail int
}

struct GrammarPrefix {
	stacks []int
	utf    GrammarUtf8
}

// A Grammar constrains one generated sequence. Use a separate Grammar for
// each sequence and accept each sampled token once.
@[heap; noinit]
pub struct Grammar {
	program GrammarProgram
	vocab   []GrammarToken
	order   []int
mut:
	frontier GrammarPrefix
	nodes    []GrammarNode
	node_ids map[u64]int
	triggers GrammarTriggers
}

// new_grammar compiles GBNF against the model's vocabulary.
pub fn (mut model Model) new_grammar(source string, root string, options GrammarOptions) !&Grammar {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.closed {
		return error('model is closed')
	}
	program := parse_grammar(source, root, model.tokenizer)!
	mut vocab := []GrammarToken{cap: model.tokenizer.tokens.len}
	for id, label in model.tokenizer.tokens {
		piece := if model.tokenizer.types[id] in [2, 3, 4] {
			label
		} else {
			model.tokenizer.piece(id)
		}
		vocab << GrammarToken{ id: id, piece: piece, end: model.tokenizer.is_end(id) }
	}
	mut grammar := new_grammar(program, vocab)
	grammar.triggers = compile_grammar_triggers(options, vocab.len)!
	grammar.triggers.reset()
	return grammar
}

fn new_grammar(program GrammarProgram, vocab []GrammarToken) &Grammar {
	mut ordered := vocab.clone()
	ordered.sort_with_compare(fn (a &GrammarToken, b &GrammarToken) int {
		if a.piece == b.piece {
			return a.id - b.id
		}
		return if a.piece < b.piece { -1 } else { 1 }
	})
	mut grammar := &Grammar{ program: program, vocab: vocab, order: ordered.map(it.id) }
	grammar.reset()
	return grammar
}

// reset discards all accepted tokens.
pub fn (mut grammar Grammar) reset() {
	grammar.triggers.reset()
	grammar.nodes = [GrammarNode{}]
	grammar.node_ids.clear()
	mut stacks := []int{}
	for at in grammar.program.entries[grammar.program.root] {
		stacks << grammar.intern(at, 0)
	}
	grammar.frontier = GrammarPrefix{ stacks: grammar.expand(stacks) }
}

fn grammar_node_key(at int, tail int) u64 {
	return (u64(at) << 32) | u64(tail)
}

// Identical continuations share a node. Index zero is the completed stack.
fn (mut grammar Grammar) intern(at int, tail int) int {
	if grammar.program.code[at].kind == .end {
		return tail
	}
	key := grammar_node_key(at, tail)
	if id := grammar.node_ids[key] {
		return id
	}
	id := grammar.nodes.len
	grammar.nodes << GrammarNode{ at: at, tail: tail }
	grammar.node_ids[key] = id
	return id
}

fn (mut grammar Grammar) rollback(checkpoint int) {
	for node in grammar.nodes[checkpoint..] {
		grammar.node_ids.delete(grammar_node_key(node.at, node.tail))
	}
	grammar.nodes.trim(checkpoint)
}

// Advance nonterminals until each surviving stack expects a terminal.
fn (mut grammar Grammar) expand(seeds []int) []int {
	mut pending := seeds.clone()
	mut seen := map[int]bool{}
	mut terminal := []int{}
	for pending.len > 0 {
		id := pending.pop()
		if id in seen {
			continue
		}
		seen[id] = true
		if id == 0 {
			terminal << id
			continue
		}
		node := grammar.nodes[id]
		symbol := grammar.program.code[node.at]
		if symbol.kind == .rule {
			tail := grammar.intern(node.at + 1, node.tail)
			for at in grammar.program.entries[symbol.rule] {
				pending << grammar.intern(at, tail)
			}
		} else {
			terminal << id
		}
	}
	return terminal
}

fn (mut grammar Grammar) step(prefix GrammarPrefix, byte u8) GrammarPrefix {
	mut utf := prefix.utf
	if prefix.stacks.len == 0 || !utf.push(byte) {
		return GrammarPrefix{}
	}
	if utf.remaining > 0 {
		return GrammarPrefix{ stacks: prefix.stacks, utf: utf }
	}
	mut next := []int{}
	for id in prefix.stacks {
		if id > 0 {
			node := grammar.nodes[id]
			symbol := grammar.program.code[node.at]
			if symbol.kind == .character && symbol.matches(utf.value) {
				next << grammar.intern(node.at + 1, node.tail)
			}
		}
	}
	return GrammarPrefix{ stacks: grammar.expand(next), utf: utf }
}

fn (grammar &Grammar) viable(prefix GrammarPrefix) bool {
	if prefix.utf.remaining == 0 {
		return prefix.stacks.len > 0
	}
	for id in prefix.stacks {
		if id > 0 {
			symbol := grammar.program.code[grammar.nodes[id].at]
			if symbol.kind == .character && prefix.utf.can_match(symbol) {
				return true
			}
		}
	}
	return false
}

fn (grammar &Grammar) token_starts(id int) []int {
	mut starts := []int{}
	for index in grammar.frontier.stacks {
		if index > 0 {
			symbol := grammar.program.code[grammar.nodes[index].at]
			if symbol.kind == .token && symbol.matches(u32(id)) {
				starts << index
			}
		}
	}
	return starts
}

fn (grammar &Grammar) decode_piece(piece string) ?GrammarUtf8 {
	mut utf := grammar.frontier.utf
	for byte in piece {
		if !utf.push(byte) {
			return none
		}
	}
	return utf
}

// apply masks disallowed vocabulary entries with negative infinity and leaves
// accepted state unchanged.
pub fn (mut grammar Grammar) apply(mut logits []f32) ! {
	if logits.len != grammar.vocab.len {
		return error('GBNF requires ${grammar.vocab.len} vocabulary logits, got ${logits.len}')
	}
	if grammar.triggers.waiting {
		return
	}
	checkpoint := grammar.nodes.len
	defer { grammar.rollback(checkpoint) }
	mask := f32(math.inf(-1))
	can_end := 0 in grammar.frontier.stacks
	mut prefixes := [grammar.frontier]
	mut previous := ''
	for id in grammar.order {
		if logits[id] == mask {
			continue
		}
		token := grammar.vocab[id]
		if token.end {
			if !can_end {
				logits[id] = mask
			}
			continue
		}
		if token.piece == '' || token.piece[0] == 0 {
			logits[id] = mask
			continue
		}
		if grammar.program.opaque.len > 0 && grammar.token_starts(id).len > 0 {
			if _ := grammar.decode_piece(token.piece) {
				continue
			}
		}
		if grammar_ranges_contain(grammar.program.opaque, u32(id)) {
			logits[id] = mask
			continue
		}
		// Sibling vocabulary pieces reuse work on their common byte prefix.
		mut shared := 0
		limit := math.min(token.piece.len, prefixes.len - 1)
		for shared < limit && token.piece[shared] == previous[shared] {
			shared++
		}
		prefixes.trim(shared + 1)
		for offset in shared .. token.piece.len {
			if prefixes.last().stacks.len == 0 {
				break
			}
			prefixes << grammar.step(prefixes.last(), token.piece[offset])
		}
		if !grammar.viable(prefixes.last()) {
			logits[id] = mask
		}
		previous = token.piece
	}
}

// accept consumes a token. A rejected token leaves the grammar unchanged.
pub fn (mut grammar Grammar) accept(id int) ! {
	if id < 0 || id >= grammar.vocab.len {
		return error('GBNF token ${id} is outside the vocabulary')
	}
	token := grammar.vocab[id]
	if grammar.triggers.waiting {
		grammar.accept_trigger(token)!
		return
	}
	if token.end {
		if 0 in grammar.frontier.stacks {
			grammar.frontier = GrammarPrefix{ stacks: [0] }
			return
		}
		return error('GBNF rejected end token ${id}')
	}
	grammar.consume_piece(token.id, token.piece)!
}

fn (mut grammar Grammar) consume_piece(id int, piece string) ! {
	if piece == '' || piece[0] == 0 {
		return error('GBNF rejected empty token ${id}')
	}
	checkpoint := grammar.nodes.len
	mut prefix := GrammarPrefix{}
	if !grammar_ranges_contain(grammar.program.opaque, u32(id)) {
		prefix = grammar.frontier
		for byte in piece {
			prefix = grammar.step(prefix, byte)
			if prefix.stacks.len == 0 {
				break
			}
		}
	}
	mut accepted := []int{}
	if grammar.viable(prefix) {
		accepted << prefix.stacks
	}
	mut utf := prefix.utf
	starts := grammar.token_starts(id)
	if starts.len > 0 {
		if decoded := grammar.decode_piece(piece) {
			utf = decoded
			mut tails := []int{cap: starts.len}
			for start in starts {
				node := grammar.nodes[start]
				tails << grammar.intern(node.at + 1, node.tail)
			}
			accepted << grammar.expand(tails)
		}
	}
	if accepted.len == 0 {
		grammar.rollback(checkpoint)
		return error('GBNF rejected token ${id}')
	}
	grammar.frontier = GrammarPrefix{ stacks: grammar.expand(accepted), utf: utf }
}
