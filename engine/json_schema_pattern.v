module engine

import strconv

const schema_unsupported_pattern = 1

fn compile_schema_pattern(pattern string) !string {
	body := schema_pattern_body(pattern) or {
		if err.code() != schema_unsupported_pattern {
			return err
		}
		eprintln('llama-v: JSON Schema pattern was skipped (${err.msg()})')
		return 'json-string'
	}
	return '"\\"" (${body}) "\\""'
}

fn schema_pattern_body(pattern string) !string {
	if pattern.len < 2 || !pattern.starts_with('^') || !pattern.ends_with('$') {
		return error_with_code('pattern is not anchored with ^ and $', schema_unsupported_pattern)
	}
	mut parser := GrammarParser{ source: pattern[1..pattern.len - 1] }
	body := schema_pattern_alternatives(mut parser, 0)!
	if parser.at != parser.source.len {
		return error('JSON Schema pattern has unbalanced parentheses')
	}
	return body
}

fn schema_pattern_alternatives(mut p GrammarParser, depth int) !string {
	schema_depth(depth)!
	mut choices := []string{}
	mut sequence := []string{}
	for p.at < p.source.len && p.peek() != `)` {
		if p.peek() == `|` {
			p.at++
			choices << sequence.join(' ')
			sequence.clear()
			continue
		}
		atom := schema_pattern_atom(mut p, depth)!
		match p.peek() {
			`*`, `+`, `?` {
				sequence << atom + p.peek().ascii_str()
				p.at++
			}
			`{` { sequence << schema_pattern_repetition(mut p, atom)! }
			else { sequence << atom }
		}
	}
	choices << sequence.join(' ')
	return choices.join(' | ')
}

fn schema_pattern_atom(mut p GrammarParser, depth int) !string {
	match p.peek() {
		`.` {
			p.at++
			return r'[^\x0A\x0D]'
		}
		`(` {
			p.at++
			if p.peek() == `?` {
				if !p.source[p.at..].starts_with('?:') {
					return error_with_code('unsupported pattern group syntax', schema_unsupported_pattern)
				}
				p.at += 2
			}
			group := schema_pattern_alternatives(mut p, depth + 1)!
			if p.peek() != `)` {
				return error('JSON Schema pattern has unbalanced parentheses')
			}
			p.at++
			return '(${group})'
		}
		`[` { return schema_pattern_class(mut p) }
		`*`, `+`, `?`, `{` {
			return error('JSON Schema pattern has nothing to repeat')
		}
		`^`, `$`, `]`, `}` {
			return error_with_code('unsupported character in pattern', schema_unsupported_pattern)
		}
		else {
			value := schema_pattern_character(mut p, false)!
			return '"\\U${value:08x}"'
		}
	}
}

fn schema_pattern_class(mut p GrammarParser) !string {
	start := p.at
	p.at++
	for p.at < p.source.len && p.peek() != `]` {
		schema_pattern_character(mut p, true)!
	}
	if p.at == p.source.len {
		return error('JSON Schema pattern has an unterminated character class')
	}
	p.at++
	return p.source[start..p.at]
}

fn schema_pattern_character(mut p GrammarParser, in_class bool) !u32 {
	if p.peek() == `\\` {
		if p.at + 1 >= p.source.len {
			return error('JSON Schema pattern ends with a backslash')
		}
		escaped := p.source[p.at + 1]
		if !in_class && escaped in '^$.[]()|{}*+?'.bytes() {
			p.at += 2
			return u32(escaped)
		}
		if escaped !in r'trn\"[]-xuU'.bytes() {
			return error_with_code('unsupported escape in pattern', schema_unsupported_pattern)
		}
	}
	return p.character()
}

fn schema_pattern_repetition(mut p GrammarParser, atom string) !string {
	p.at++
	start := p.at
	for p.at < p.source.len && p.peek() != `}` {
		p.at++
	}
	if p.at == p.source.len {
		return error_with_code('unterminated pattern repetition', schema_unsupported_pattern)
	}
	counts := p.source[start..p.at].split(',')
	p.at++
	if counts.len > 2 {
		return error_with_code('invalid pattern repetition', schema_unsupported_pattern)
	}
	minimum := schema_pattern_count(counts[0], 0)!
	maximum := if counts.len == 1 { minimum } else { schema_pattern_count(counts[1], -1)! }
	if maximum >= 0 && maximum < minimum {
		return error('JSON Schema pattern has an empty repetition range')
	}
	return schema_repeat(atom, minimum, maximum)
}

fn schema_pattern_count(text string, fallback int) !int {
	if text == '' {
		return fallback
	}
	count := strconv.parse_uint(text, 10, 31) or {
		return error_with_code('invalid pattern repetition count', schema_unsupported_pattern)
	}
	if count > grammar_repeat_limit {
		return error('JSON Schema pattern exceeds the grammar repetition limit')
	}
	return int(count)
}
