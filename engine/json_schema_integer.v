module engine

import math
import strconv

const schema_i64_min = i64(-9223372036854775807) - 1
const schema_i64_max = i64(9223372036854775807)
const schema_integer_limit = u64(9999999999999999)

struct SchemaIntegerBounds {
mut:
	minimum ?i64
	maximum ?i64
}

fn schema_integer_bound(value JsonSchemaValue, key string, lower bool, exclusive bool) !i64 {
	if value !is JsonSchemaNumber {
		return error('JSON Schema ${key} must be a number')
	}
	mut bound := i64(0)
	if value.text.contains_any('.eE') {
		number := strconv.atof64(value.text)!
		rounded := if lower != exclusive { math.ceil(number) } else { math.floor(number) }
		if rounded < f64(schema_i64_min) || rounded >= f64(schema_i64_max) {
			return error('JSON Schema ${key} is outside the signed 64-bit range')
		}
		bound = i64(rounded)
	} else {
		bound = strconv.parse_int(value.text, 10, 64) or {
			return error('JSON Schema ${key} is outside the signed 64-bit range')
		}
	}
	if exclusive {
		if (lower && bound == schema_i64_max) || (!lower && bound == schema_i64_min) {
			return error('JSON Schema integer has an empty range')
		}
		return if lower { bound + 1 } else { bound - 1 }
	}
	return bound
}

fn schema_integer_bounds(fields map[string]JsonSchemaValue) !SchemaIntegerBounds {
	mut bounds := SchemaIntegerBounds{}
	if minimum := fields['minimum'] {
		bounds.minimum = schema_integer_bound(minimum, 'minimum', true, false)!
	} else if minimum := fields['exclusiveMinimum'] {
		bounds.minimum = schema_integer_bound(minimum, 'exclusiveMinimum', true, true)!
	}
	if maximum := fields['maximum'] {
		bounds.maximum = schema_integer_bound(maximum, 'maximum', false, false)!
	} else if maximum := fields['exclusiveMaximum'] {
		bounds.maximum = schema_integer_bound(maximum, 'exclusiveMaximum', false, true)!
	}
	return bounds
}

fn schema_numeric_intersection(leaves []JsonSchemaValue) !string {
	mut bounds := SchemaIntegerBounds{}
	mut integer := false
	for leaf in leaves {
		if leaf !is map[string]JsonSchemaValue {
			return ''
		}
		fields := leaf as map[string]JsonSchemaValue
		if 'const' in fields {
			return ''
		}
		kind := schema_type(fields)!
		if kind == 'integer' {
			integer = true
			part := schema_integer_bounds(fields)!
			if min := part.minimum {
				if min >= (bounds.minimum or { schema_i64_min }) {
					bounds.minimum = min
				}
			}
			if max := part.maximum {
				if max <= (bounds.maximum or { schema_i64_max }) {
					bounds.maximum = max
				}
			}
		} else if kind != 'number' {
			return ''
		}
	}
	return if integer { json_schema_integer(bounds)! } else { 'json-number' }
}

fn schema_magnitude(number i64) u64 {
	return if number < 0 { u64(-(number + 1)) + 1 } else { u64(number) }
}

fn json_schema_integer(bounds SchemaIntegerBounds) !string {
	if bounds.minimum == none && bounds.maximum == none {
		return 'json-integer'
	}
	low := bounds.minimum or { -i64(schema_integer_limit) }
	high := bounds.maximum or { i64(schema_integer_limit) }
	if high < low {
		return error('JSON Schema integer has an empty range')
	}
	mut branches := []string{cap: 2}
	if low < 0 {
		last := if high < 0 {
			schema_magnitude(high)
		} else if bounds.minimum == none {
			u64(1)
		} else {
			u64(0)
		}
		branches << '"-" (${schema_decimal_range(last, schema_magnitude(low))})'
	}
	if high >= 0 {
		first := if low > 0 { u64(low) } else { u64(0) }
		branches << schema_decimal_range(first, u64(high))
	}
	return '(${branches.join(' | ')})'
}

// Enumerate decimal widths, so no branch introduces a leading zero.
fn schema_decimal_range(low u64, high u64) string {
	first := low.str()
	last := high.str()
	mut parts := []string{}
	for width in first.len .. last.len + 1 {
		left := if width == first.len { first } else { '1' + '0'.repeat(width - 1) }
		right := if width == last.len { last } else { '9'.repeat(width) }
		parts << schema_fixed_width_range(left, right)
	}
	return parts.join(' | ')
}

fn schema_digit_range(a u8, b u8) string {
	return if a == b { '[${a.ascii_str()}]' } else { '[${a.ascii_str()}-${b.ascii_str()}]' }
}

fn schema_fixed_width_range(low string, high string) string {
	mut same := 0
	for same < low.len && low[same] == high[same] {
		same++
	}
	if same == low.len {
		return '"${low}"'
	}
	if same > 0 {
		return '"${low[..same]}" (${schema_fixed_width_range(low[same..], high[same..])})'
	}
	if low.len == 1 {
		return schema_digit_range(low[0], high[0])
	}
	width := low.len - 1
	zeros := '0'.repeat(width)
	nines := '9'.repeat(width)
	left := low[1..]
	right := high[1..]
	mut middle_lo := low[0]
	mut middle_hi := high[0]
	mut parts := []string{cap: 3}
	if left != zeros {
		parts << '${schema_digit_range(low[0], low[0])} (${schema_fixed_width_range(left, nines)})'
		middle_lo++
	}
	if right != nines {
		middle_hi--
	}
	if middle_lo <= middle_hi {
		parts << '${schema_digit_range(middle_lo, middle_hi)} [0-9]{${width}}'
	}
	if right != nines {
		parts << '${schema_digit_range(high[0], high[0])} (${schema_fixed_width_range(zeros, right)})'
	}
	return parts.join(' | ')
}
