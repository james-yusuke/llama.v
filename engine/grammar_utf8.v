module engine

import math

struct GrammarUtf8 {
mut:
	value     u32
	minimum   u32
	remaining int
}

// Push one byte, retaining incomplete code points at the token boundary.
fn (mut utf GrammarUtf8) push(byte u8) bool {
	if utf.remaining > 0 {
		if byte & 0xc0 != 0x80 {
			return false
		}
		utf.value = (utf.value << 6) | u32(byte & 0x3f)
		utf.remaining--
		return utf.remaining > 0 || (utf.value >= utf.minimum && valid_grammar_scalar(utf.value))
	}
	match byte {
		0...0x7f { utf.value = byte }
		0xc2...0xdf {
			utf.value = byte & 0x1f
			utf.minimum = 0x80
			utf.remaining = 1
		}
		0xe0...0xef {
			utf.value = byte & 0x0f
			utf.minimum = 0x800
			utf.remaining = 2
		}
		0xf0...0xf4 {
			utf.value = byte & 0x07
			utf.minimum = 0x10000
			utf.remaining = 3
		}
		else { return false }
	}
	return true
}

fn (utf GrammarUtf8) can_match(symbol GrammarSymbol) bool {
	shift := 6 * utf.remaining
	lower := math.max(utf.minimum, utf.value << shift)
	upper := math.min((utf.value << shift) | ((u32(1) << shift) - 1), u32(0x10ffff))
	return symbol.matches_interval(lower, math.min(upper, u32(0xd7ff)))
		|| symbol.matches_interval(math.max(lower, u32(0xe000)), upper)
}
