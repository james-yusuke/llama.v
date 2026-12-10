module engine

import crypto.sha256
import json2
import math
import os
import strconv

struct GrammarReferenceFrame {
	allowed       []int
	next          int
	unconstrained bool
}

struct GrammarReferenceCase {
	name         string
	grammar      string
	root         string
	frames       []GrammarReferenceFrame
	trigger_kind string
	trigger      string
}

struct GrammarReference {
	reference string
	file      string
	sha256    string
	cases     []GrammarReferenceCase
}

struct JsonSchemaReferenceCase {
	name   string
	schema string
	replay string
	frames []GrammarReferenceFrame
}

struct JsonSchemaReference {
	reference string
	file      string
	sha256    string
	cases     []JsonSchemaReferenceCase
}

fn allowed_tokens(mut grammar Grammar, size int) ![]int {
	mut logits := []f32{len: size, init: f32(1)}
	grammar.apply(mut logits)!
	mut allowed := []int{}
	for id, logit in logits {
		if logit == 1 {
			allowed << id
		} else {
			assert math.is_inf(logit, -1)
		}
	}
	return allowed
}

fn test_grammar_candidate_masks_match_pinned_reference() ! {
	fixture := os.join_path(@VMODROOT, 'tests', 'reference', 'grammar.json')
	spec := json2.decode[GrammarReference](os.read_file(fixture)!)!
	assert spec.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	assert spec.cases.len == 6
	path := os.join_path(@VMODROOT, 'models', spec.file)
	bytes := os.read_bytes(path)!
	assert sha256.sum(bytes).hex() == spec.sha256
	mut model := open_model(path)!
	defer { model.close() or { panic(err) } }
	size := model.tokenizer.tokens.len
	for test in spec.cases {
		mut options := GrammarOptions{}
		match test.trigger_kind {
			'token' { options.trigger_tokens << int(strconv.parse_uint(test.trigger, 10, 31)!) }
			'word' { options.trigger_words << test.trigger }
			else {}
		}
		mut grammar := model.new_grammar(test.grammar, test.root, options)!
		for step, frame in test.frames {
			allowed := allowed_tokens(mut grammar, size)!
			if frame.unconstrained {
				assert allowed.len == size, '${test.name} mask ${step} activated early'
			} else if test.name == 'unicode' && step == 3 {
				// Upstream allows F5–FF as the start of a four-byte character.
				// These byte fallback IDs cannot start a valid UTF-8 scalar.
				invalid_leads := frame.allowed.filter(it >= 248 && it <= 258)
				assert invalid_leads == [248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258]
				assert allowed == frame.allowed.filter(it < 248 || it > 258)
			} else {
				assert allowed == frame.allowed, '${test.name} mask ${step} differs'
			}
			if frame.next >= 0 {
				grammar.accept(frame.next)!
			}
		}
		grammar.reset()
		initial := allowed_tokens(mut grammar, size)!
		if test.frames[0].unconstrained {
			assert initial.len == size
		} else {
			assert initial == test.frames[0].allowed
		}
	}
}

fn test_json_schema_candidate_masks_match_pinned_reference() ! {
	fixture := os.join_path(@VMODROOT, 'tests', 'reference', 'json-schema.json')
	spec := json2.decode[JsonSchemaReference](os.read_file(fixture)!)!
	assert spec.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	assert spec.cases.len == 9
	path := os.join_path(@VMODROOT, 'models', spec.file)
	assert sha256.sum(os.read_bytes(path)!).hex() == spec.sha256
	mut model := open_model(path)!
	defer { model.close() or { panic(err) } }
	size := model.tokenizer.tokens.len
	for test in spec.cases {
		mut grammar := model.new_json_schema_grammar(test.schema, GrammarOptions{})!
		mut replay := []string{}
		for step, frame in test.frames {
			allowed := allowed_tokens(mut grammar, size)!
			// See the GBNF fixture above for the upstream UTF-8 difference.
			expected := frame.allowed.filter(it < 248 || it > 258)
			assert allowed == expected, '${test.name} mask ${step} differs'
			can_end := allowed.any(model.is_end(it))
			if frame.next < 0 {
				assert can_end
			} else {
				assert !can_end, '${test.name} accepted EOG before completing the replay'
				replay << model.tokenizer.piece(frame.next)
				grammar.accept(frame.next)!
			}
		}
		assert replay.join('') == test.replay
	}
}

fn test_json_schema_rejects_unrepresentable_or_invalid_constraints() {
	for source in [
		'false',
		'null',
		'{"properties":[]}',
		'{"enum":[]}',
		'{"type":"string","minLength":1.0}',
		'{"type":"string","maxLength":2001}',
		'{"type":"integer","minimum":1,"maximum":0}',
		'{"items":{"type":"null"},"minItems":1,"maxItems":0}',
		'{"pattern":"^(ab$"}',
		r'{"$ref":"#/$defs/missing"}',
		r'{"$ref":"https://example.com/schema"}',
	] {
		if _ := json_schema_to_grammar(source) {
			assert false, 'accepted invalid schema ${source}'
		}
	}
}

fn test_json_schema_reference_cannot_recurse_before_consuming_input() ! {
	source := json_schema_to_grammar(r'{"$ref":"#/$defs/cycle","$defs":{"cycle":{"$ref":"#/$defs/cycle"}}}')!
	if _ := parse_grammar(source, 'root', none) {
		assert false, 'accepted a left-recursive JSON Schema'
	}
}

fn test_gbnf_rejects_invalid_grammars() {
	for source in ['root ::= missing', 'root ::= [z-a]', 'root ::= "a"{3,2}', 'root ::= "a"{2001}',
		'root ::= root "a" | "x"', 'root ::= opt root | "z"\nopt ::= ""', 'root ::= "\\uD800"',
		'root ::= "end" trailing\nnext ::= "b"', 'another ::= "x"', 'root ::= "x"\x00root ::= "y"',
		'root ::= <[7-4]>', 'root ::= ("a"?){2000}', 'root ::= "a"{100}{100}'] {
		if _ := parse_grammar(source, 'root', none) {
			assert false, 'accepted invalid grammar ${source}'
		}
	}
}

fn test_gbnf_rejected_token_keeps_utf8_and_parse_state() ! {
	program := parse_grammar('root ::= "😀" .', 'root', none)!
	pieces := [[u8(0xf0), 0x9f].bytestr(), [u8(0x98), 0x80].bytestr(), '!', '😀?',
		[u8(0x98), 0x81].bytestr(), [u8(0xf4), 0x90].bytestr(), '']
	mut vocab := []GrammarToken{}
	for id, piece in pieces {
		vocab << GrammarToken{ id: id, piece: piece, end: id == pieces.len - 1 }
	}
	mut grammar := new_grammar(program, vocab)
	mut allowed := allowed_tokens(mut grammar, pieces.len)!
	assert allowed == [0, 3]
	grammar.accept(0)!
	if _ := grammar.accept(4) {
		assert false, 'accepted the wrong partial character'
	}
	allowed = allowed_tokens(mut grammar, pieces.len)!
	assert allowed == [1]
	grammar.accept(1)!
	allowed = allowed_tokens(mut grammar, pieces.len)!
	assert allowed == [0, 2]
	grammar.accept(2)!
	allowed = allowed_tokens(mut grammar, pieces.len)!
	assert allowed == [6]
	grammar.accept(6)!
	grammar.reset()
	grammar.accept(3)!
	allowed = allowed_tokens(mut grammar, pieces.len)!
	assert allowed == [6]
}

fn test_lazy_gbnf_rolls_back_a_rejected_replay() ! {
	program := parse_grammar('root ::= "he!" [0-9]', 'root', none)!
	pieces := ['preface', ' the', '!x', '!', '5', '']
	mut vocab := []GrammarToken{}
	for id, piece in pieces {
		vocab << GrammarToken{ id: id, piece: piece, end: id == pieces.len - 1 }
	}
	mut grammar := new_grammar(program, vocab)
	grammar.triggers = compile_grammar_triggers(trigger_words: ['he!'], vocab.len)!
	grammar.reset()
	grammar.accept(0)!
	grammar.accept(1)!
	if _ := grammar.accept(2) {
		assert false, 'accepted an invalid suffix on the triggering token'
	}
	waiting_mask := allowed_tokens(mut grammar, pieces.len)!
	assert waiting_mask.len == pieces.len
	grammar.accept(3)!
	active_mask := allowed_tokens(mut grammar, pieces.len)!
	assert active_mask == [4]
	grammar.accept(4)!
	grammar.accept(5)!
}
