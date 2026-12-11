module engine

import encoding.utf8
import strconv

const grammar_repeat_limit = 2000
const grammar_nesting_limit = 256

enum GrammarKind {
	end
	rule
	character
	token
}

struct GrammarRange {
	first u32
	last  u32
}

struct GrammarSymbol {
	kind     GrammarKind
	rule     int
	ranges   []GrammarRange
	inverted bool
}

struct GrammarRule {
mut:
	defined      bool
	alternatives [][]GrammarSymbol
}

struct GrammarProgram {
	code    []GrammarSymbol
	entries [][]int
	root    int
	opaque  []GrammarRange
}

struct GrammarParser {
	source    string
	tokenizer ?Tokenizer
mut:
	at    int
	names map[string]int
	rules []GrammarRule
}

fn (p &GrammarParser) peek() u8 {
	if p.at < p.source.len {
		return p.source[p.at]
	}
	return 0
}

fn (p &GrammarParser) problem(message string) IError {
	return error('GBNF at byte ${p.at}: ${message}')
}

fn (mut p GrammarParser) space(newline bool) {
	for p.at < p.source.len {
		ch := p.peek()
		if ch == `#` {
			for p.at < p.source.len && p.peek() !in [`\r`, `\n`] {
				p.at++
			}
		} else if ch in [` `, `\t`] || (newline && ch in [`\r`, `\n`]) {
			p.at++
		} else {
			break
		}
	}
}

fn grammar_name_byte(c u8) bool {
	return (c >= `a` && c <= `z`) || (c >= `A` && c <= `Z`) || (c >= `0` && c <= `9`)
		|| c == `-`
}

fn (mut p GrammarParser) rule_name() !string {
	start := p.at
	for grammar_name_byte(p.peek()) {
		p.at++
	}
	if p.at == start {
		return p.problem('expected a rule name')
	}
	return p.source[start..p.at]
}

fn (mut p GrammarParser) rule_id(name string) int {
	if id := p.names[name] {
		return id
	}
	id := p.rules.len
	p.rules << GrammarRule{}
	p.names[name] = id
	return id
}

fn (mut p GrammarParser) append_rule(alternatives [][]GrammarSymbol) int {
	id := p.rules.len
	p.rules << GrammarRule{ defined: true, alternatives: alternatives }
	return id
}

fn (mut p GrammarParser) expect(ch u8) ! {
	if p.peek() != ch {
		return p.problem('expected ${ch.ascii_str()}')
	}
	p.at++
}

fn (mut p GrammarParser) number(bits int) !u64 {
	start := p.at
	for p.peek() >= `0` && p.peek() <= `9` {
		p.at++
	}
	if p.at == start {
		return p.problem('expected an integer')
	}
	return strconv.parse_uint(p.source[start..p.at], 10, bits) or {
		return p.problem('integer is out of range')
	}
}

fn valid_grammar_scalar(value u32) bool {
	return value <= 0x10ffff && (value < 0xd800 || value > 0xdfff)
}

fn (mut p GrammarParser) character() !u32 {
	if p.at >= p.source.len {
		return p.problem('expected a character')
	}
	if p.peek() != `\\` {
		value, width := utf8.decode_rune_at(p.source, p.at)
		if width == 1 && p.peek() >= 0x80 {
			return p.problem('invalid UTF-8')
		}
		p.at += width
		return u32(value)
	}
	p.at++
	escaped := p.peek()
	p.at++
	match escaped {
		`n` { return u32(10) }
		`r` { return u32(13) }
		`t` { return u32(9) }
		`\\`, `"`, `[`, `]`, `-` { return u32(escaped) }
		`x`, `u`, `U` {
			width := if escaped == `x` {
				2
			} else if escaped == `u` {
				4
			} else {
				8
			}
			if p.source.len - p.at < width {
				return p.problem('incomplete hexadecimal escape')
			}
			for byte in p.source[p.at..p.at + width].bytes() {
				if !(byte >= `0` && byte <= `9`) && !(byte >= `a` && byte <= `f`)
					&& !(byte >= `A` && byte <= `F`) {
					return p.problem('invalid hexadecimal escape')
				}
			}
			value := u32(strconv.parse_uint(p.source[p.at..p.at + width], 16, 32)!)
			if !valid_grammar_scalar(value) {
				return p.problem('invalid Unicode scalar')
			}
			p.at += width
			return value
		}
		else { return p.problem('invalid character escape') }
	}
}

fn (mut p GrammarParser) token_ranges() ![]GrammarRange {
	start := p.at
	p.expect(`<`)!
	if p.peek() != `[` {
		for p.at < p.source.len && p.peek() != `>` {
			p.at++
		}
		p.expect(`>`)!
		tokenizer := p.tokenizer or { return p.problem('named token requires a model vocabulary') }
		raw := p.source[start..p.at]
		for id, label in tokenizer.tokens {
			if label == raw && tokenizer.types[id] in [2, 3, 4] {
				return [GrammarRange{ first: u32(id), last: u32(id) }]
			}
		}
		ids := tokenizer.encode_with_bos(raw, 2, false) or {
			return p.problem('named token ${raw} must encode to one token')
		}
		if ids.len != 1 {
			return p.problem('named token ${raw} must encode to one token')
		}
		return [GrammarRange{ first: u32(ids[0]), last: u32(ids[0]) }]
	}
	p.at++
	mut ranges := []GrammarRange{}
	for {
		first := u32(p.number(32)!)
		mut last := first
		if p.peek() == `-` {
			p.at++
			last = u32(p.number(32)!)
		}
		if last < first {
			return p.problem('inverted token range bounds')
		}
		ranges << GrammarRange{ first: first, last: last }
		if p.peek() != `,` {
			break
		}
		p.at++
	}
	p.expect(`]`)!
	p.expect(`>`)!
	return ranges
}

fn (mut p GrammarParser) atom(depth int) ![]GrammarSymbol {
	match p.peek() {
		`"` {
			p.at++
			mut literal := []GrammarSymbol{}
			for p.at < p.source.len && p.peek() != `"` {
				value := p.character()!
				literal << GrammarSymbol{ kind: .character, ranges: [GrammarRange{ first: value, last: value }] }
			}
			p.expect(`"`)!
			return literal
		}
		`[` {
			p.at++
			negated := p.peek() == `^`
			p.at += int(negated)
			mut ranges := []GrammarRange{}
			for p.at < p.source.len && p.peek() != `]` {
				first := p.character()!
				mut last := first
				if p.peek() == `-` && p.at + 1 < p.source.len && p.source[p.at + 1] != `]` {
					p.at++
					last = p.character()!
				}
				if last < first {
					return p.problem('inverted character range bounds')
				}
				ranges << GrammarRange{ first: first, last: last }
			}
			p.expect(`]`)!
			if ranges.len == 0 {
				return p.problem('empty character range')
			}
			return [GrammarSymbol{ kind: .character, ranges: merge_grammar_ranges(ranges), inverted: negated }]
		}
		`.` {
			p.at++
			return [GrammarSymbol{ kind: .character, inverted: true }]
		}
		`(` {
			if depth >= grammar_nesting_limit {
				return p.problem('grammar nesting limit exceeded')
			}
			p.at++
			rules := p.alternatives(true, depth + 1)!
			p.expect(`)`)!
			return [GrammarSymbol{ kind: .rule, rule: p.append_rule(rules) }]
		}
		`<`, `!` {
			negated := p.peek() == `!`
			p.at += int(negated)
			ranges := p.token_ranges()!
			return [GrammarSymbol{ kind: .token, ranges: merge_grammar_ranges(ranges), inverted: negated }]
		}
		else {
			name := p.rule_name()!
			return [GrammarSymbol{ kind: .rule, rule: p.rule_id(name) }]
		}
	}
}

fn (mut p GrammarParser) repeat_bounds(nested bool) !(int, int) {
	quantifier := p.peek()
	p.at++
	match quantifier {
		`*` { return 0, -1 }
		`+` { return 1, -1 }
		`?` { return 0, 1 }
		`{` {
			p.space(nested)
			minimum := p.number(64)!
			p.space(nested)
			mut maximum := minimum
			if p.peek() == `,` {
				p.at++
				p.space(nested)
				maximum = if p.peek() == `}` { max_u64 } else { p.number(64)! }
				p.space(nested)
			}
			p.expect(`}`)!
			if minimum > grammar_repeat_limit || minimum > maximum {
				return p.problem('invalid repetition bounds')
			}
			return int(minimum), if maximum > grammar_repeat_limit { -1 } else { int(maximum) }
		}
		else { return p.problem('invalid quantifier') }
	}
}

fn (mut p GrammarParser) repeat(symbols []GrammarSymbol, minimum int, maximum int) ![]GrammarSymbol {
	if symbols.len == 0 {
		return p.problem('repetition requires a preceding symbol')
	}
	symbol := if symbols.len == 1 {
		symbols[0]
	} else {
		GrammarSymbol{ kind: .rule, rule: p.append_rule([symbols]) }
	}
	mut result := []GrammarSymbol{len: minimum, init: symbol}
	if maximum == -1 {
		id := p.rules.len
		p.append_rule([[symbol, GrammarSymbol{ kind: .rule, rule: id }], []GrammarSymbol{}])
		result << GrammarSymbol{ kind: .rule, rule: id }
	} else if maximum > minimum {
		mut tail := p.append_rule([[symbol], []GrammarSymbol{}])
		for _ in 1 .. maximum - minimum {
			tail = p.append_rule([[symbol, GrammarSymbol{ kind: .rule, rule: tail }],
				[]GrammarSymbol{}])
		}
		result << GrammarSymbol{ kind: .rule, rule: tail }
	}
	return result
}

fn (mut p GrammarParser) alternatives(nested bool, depth int) ![][]GrammarSymbol {
	mut alternatives := [][]GrammarSymbol{}
	p.space(nested)
	for {
		mut sequence := []GrammarSymbol{}
		for p.at < p.source.len && p.peek() !in [`|`, `)`, `\r`, `\n`] {
			rules_before := p.rules.len
			mut symbols := p.atom(depth)!
			mut complexity := if p.rules.len > rules_before {
				p.rules.len - rules_before
			} else {
				1
			}
			p.space(nested)
			for p.peek() in [`*`, `+`, `?`, `{`] {
				minimum, maximum := p.repeat_bounds(nested)!
				times := if maximum > 0 {
					maximum
				} else if minimum > 0 {
					minimum
				} else {
					1
				}
				if complexity > grammar_repeat_limit / times {
					return p.problem('combined repetition limit exceeded')
				}
				complexity *= times
				symbols = p.repeat(symbols, minimum, maximum)!
				p.space(nested)
			}
			sequence << symbols
		}
		alternatives << sequence
		if p.peek() != `|` {
			return alternatives
		}
		p.at++
		p.space(true)
	}
	return alternatives
}

fn parse_grammar(source string, root string, tokenizer ?Tokenizer) !GrammarProgram {
	if source.contains('\x00') {
		return error('GBNF contains a NUL byte')
	}
	mut parser := GrammarParser{ source: source, tokenizer: tokenizer }
	parser.space(true)
	for parser.at < source.len {
		name := parser.rule_name()!
		id := parser.rule_id(name)
		parser.space(false)
		if !source[parser.at..].starts_with('::=') {
			return parser.problem('expected ::=')
		}
		parser.at += 3
		parser.space(true)
		alternatives := parser.alternatives(false, 0)!
		if parser.at < source.len && parser.peek() !in [`\r`, `\n`] {
			return parser.problem('expected end of rule')
		}
		parser.rules[id] = GrammarRule{ defined: true, alternatives: alternatives }
		parser.space(true)
	}
	root_id := parser.names[root] or { return error('GBNF root rule ${root} is undefined') }
	for name, id in parser.names {
		if !parser.rules[id].defined {
			return error('GBNF rule ${name} is undefined')
		}
	}
	check_grammar_recursion(parser.rules)!
	mut code := []GrammarSymbol{}
	mut entries := [][]int{}
	mut opaque := []GrammarRange{}
	for rule in parser.rules {
		mut alternatives := []int{cap: rule.alternatives.len}
		for sequence in rule.alternatives {
			alternatives << code.len
			for symbol in sequence {
				if symbol.kind == .token {
					opaque << symbol.ranges
				}
			}
			code << sequence
			code << GrammarSymbol{ kind: .end }
		}
		entries << alternatives
	}
	return GrammarProgram{ root: root_id, code: code, entries: entries, opaque: merge_grammar_ranges(opaque) }
}
