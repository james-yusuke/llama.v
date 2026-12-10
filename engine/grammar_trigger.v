module engine

import math

// Triggers defer grammar constraints until a generated token or literal text
// matches. The grammar consumes the matching token or text as part of replay.
@[params]
pub struct GrammarOptions {
pub mut:
	trigger_tokens []int
	trigger_words  []string
}

struct GrammarReplayPiece {
	id    int
	start int
	end   int
}

struct GrammarTriggers {
	tokens       map[int]bool
	words        []string
	longest_word int
mut:
	waiting bool
	text    string
	pieces  []GrammarReplayPiece
}

fn compile_grammar_triggers(options GrammarOptions, vocab_size int) !GrammarTriggers {
	mut tokens := map[int]bool{}
	for id in options.trigger_tokens {
		if id < 0 || id >= vocab_size {
			return error('GBNF trigger token ${id} is outside the vocabulary')
		}
		tokens[id] = true
	}
	mut longest := 0
	for word in options.trigger_words {
		if word == '' {
			return error('GBNF trigger text must not be empty')
		}
		longest = math.max(longest, word.len)
	}
	return GrammarTriggers{ tokens: tokens, words: options.trigger_words.clone(), longest_word: longest }
}

fn (mut triggers GrammarTriggers) clear() {
	triggers.text = ''
	triggers.pieces.clear()
}

fn (mut triggers GrammarTriggers) reset() {
	triggers.clear()
	triggers.waiting = triggers.tokens.len > 0 || triggers.words.len > 0
}

fn (mut grammar Grammar) accept_trigger(token GrammarToken) ! {
	// As in the reference, a token trigger takes precedence over text triggers.
	if token.id in grammar.triggers.tokens {
		grammar.consume_piece(token.id, token.piece)!
		grammar.triggers.waiting = false
		grammar.triggers.clear()
		return
	}
	if grammar.triggers.words.len == 0 || token.piece == '' {
		return
	}
	start := grammar.triggers.text.len
	grammar.triggers.text += token.piece
	grammar.triggers.pieces << GrammarReplayPiece{ id: token.id, start: start, end: grammar.triggers.text.len }
	for word in grammar.triggers.words {
		// A new literal match must overlap this token.
		offset := math.max(0, start - word.len + 1)
		if match_start := grammar.triggers.text.index_after(word, offset) {
			grammar.replay_trigger(match_start) or {
				grammar.triggers.text = grammar.triggers.text[..start]
				grammar.triggers.pieces.pop()
				return err
			}
			grammar.triggers.waiting = false
			grammar.triggers.clear()
			return
		}
	}
	grammar.triggers.keep_word_overlap()
}

// An unmatched prefix older than the longest trigger cannot participate in a
// later match. Keep token boundaries for the retained suffix so it can replay.
fn (mut triggers GrammarTriggers) keep_word_overlap() {
	drop := triggers.text.len - (triggers.longest_word - 1)
	if drop <= 0 {
		return
	}
	triggers.text = triggers.text[drop..].clone()
	mut remaining := []GrammarReplayPiece{}
	for piece in triggers.pieces {
		if piece.end > drop {
			remaining << GrammarReplayPiece{ id: piece.id, start: math.max(0, piece.start - drop), end: piece.end - drop }
		}
	}
	triggers.pieces = remaining
}

fn (mut grammar Grammar) replay_trigger(start int) ! {
	checkpoint := grammar.nodes.len
	original := grammar.frontier
	for piece in grammar.triggers.pieces {
		if piece.end <= start {
			continue
		}
		from := math.max(start, piece.start)
		grammar.consume_piece(piece.id, grammar.triggers.text[from..piece.end]) or {
			grammar.rollback(checkpoint)
			grammar.frontier = original
			return err
		}
	}
}
