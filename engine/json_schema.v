module engine

import json2
import math
import strconv

const json_schema_size_limit = 1024 * 1024
const json_schema_depth_limit = 128
const json_schema_rule_limit = 4096

const json_schema_builtins = r'json-space ::= "" | " " | "\n"{1,2} [ \t]{0,20}
json-value ::= json-object | json-array | json-string | json-number | json-boolean | json-null
json-object ::= "{" json-space (json-string ":" json-space json-value ("," json-space json-string ":" json-space json-value)*)? json-space "}"
json-array ::= "[" json-space (json-value ("," json-space json-value)*)? json-space "]"
json-string ::= "\"" json-char* "\""
json-char ::= [^"\\\x7F\x00-\x1F] | [\\] (["\\bfnrt] | "u" [0-9a-fA-F]{4})
json-integer ::= "-"? json-integral
json-number ::= json-integer ("." [0-9]{1,16})? ([eE] [-+]? json-integral)?
json-integral ::= [0] | [1-9] [0-9]{0,15}
json-boolean ::= "true" | "false"
json-null ::= "null"
json-date ::= [0-9]{4} "-" ("0" [1-9] | "1" [0-2]) "-" ("0" [1-9] | [1-2] [0-9] | "3" [0-1])
json-time ::= json-hour ":" [0-5] [0-9] ":" [0-5] [0-9] ("." [0-9]{3})? ("Z" | [-+] json-hour ":" [0-5] [0-9])
json-hour ::= [01] [0-9] | "2" [0-3]
json-uuid ::= "\"" [0-9a-fA-F]{8} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{12} "\""
'

// Retain the JSON number spelling and avoid rounding 64-bit integer bounds
// when decoding the dynamic schema document.
type JsonSchemaValue = []JsonSchemaValue
	| JsonSchemaNumber
	| bool
	| json2.Null
	| map[string]JsonSchemaValue
	| string

struct JsonSchemaNumber {
mut:
	text string
}

fn (mut number JsonSchemaNumber) from_json_number(raw string) ! {
	number.text = raw
}

struct JsonSchemaCompiler {
	document JsonSchemaValue
mut:
	rules map[string]string
	refs  map[string]string
	size  int
}

// json_schema_to_grammar converts a JSON Schema to GBNF with start rule root.
// It follows the pinned upstream converter's ordered JSON representation.
pub fn json_schema_to_grammar(source string) !string {
	if source.len > json_schema_size_limit {
		return error('JSON Schema exceeds the 1 MiB input limit')
	}
	document := json2.decode[JsonSchemaValue](source, strict: true) or {
		return error('invalid JSON Schema: ${err}')
	}
	mut compiler := JsonSchemaCompiler{ document: document }
	body := compiler.compile(document, 0)!
	mut lines := ['root ::= ${body}', json_schema_builtins]
	for name, rule in compiler.rules {
		lines << '${name} ::= ${rule}'
	}
	if body.len + compiler.size > json_schema_size_limit {
		return error('JSON Schema exceeds the generated grammar size limit')
	}
	return lines.join('\n')
}

// new_json_schema_grammar compiles a JSON Schema against the model's vocabulary.
pub fn (mut model Model) new_json_schema_grammar(source string, options GrammarOptions) !&Grammar {
	return model.new_grammar(json_schema_to_grammar(source)!, 'root', options)
}

fn (mut c JsonSchemaCompiler) reserve_rule() !string {
	if c.rules.len >= json_schema_rule_limit {
		return error('JSON Schema exceeds the generated grammar rule limit')
	}
	name := 'schema-${c.rules.len}'
	c.rules[name] = ''
	return name
}

fn (mut c JsonSchemaCompiler) set_rule(name string, body string) ! {
	c.size += body.len
	if c.size > json_schema_size_limit {
		return error('JSON Schema exceeds the generated grammar size limit')
	}
	c.rules[name] = body
}

fn (mut c JsonSchemaCompiler) add_rule(body string) !string {
	name := c.reserve_rule()!
	c.set_rule(name, body)!
	return name
}

fn schema_depth(depth int) ! {
	if depth >= json_schema_depth_limit {
		return error('JSON Schema nesting exceeds ${json_schema_depth_limit} levels')
	}
}

fn schema_literal(value JsonSchemaValue) !string {
	return json2.encode(schema_json(value)!)
}

fn schema_json(value JsonSchemaValue) !string {
	match value {
		string { return json2.encode(value) }
		bool { return if value { 'true' } else { 'false' } }
		json2.Null { return 'null' }
		JsonSchemaNumber {
			raw := value.text
			if !raw.contains_any('.eE') {
				if raw == '-0' {
					return '0'
				}
				if _ := strconv.parse_int(raw, 10, 64) {
					return raw
				}
				if _ := strconv.parse_uint(raw, 10, 64) {
					return raw
				}
			}
			number := strconv.atof64(raw)!
			if math.is_inf(number, 0) {
				return error('JSON Schema number exceeds the finite floating-point range')
			}
			text := json2.encode(number)
			if !text.contains_any('.eE') {
				return if raw.starts_with('-') && number == 0 { '-0.0' } else { '${text}.0' }
			}
			return text
		}
		[]JsonSchemaValue {
			mut parts := []string{cap: value.len}
			for item in value {
				parts << schema_json(item)!
			}
			return '[${parts.join(',')}]'
		}
		map[string]JsonSchemaValue {
			mut parts := []string{cap: value.len}
			for key, item in value {
				parts << '${json2.encode(key)}:${schema_json(item)!}'
			}
			return '{${parts.join(',')}}'
		}
	}
}

fn schema_string(value JsonSchemaValue, key string) !string {
	if value is string {
		return value
	}
	return error('JSON Schema ${key} must be a string')
}

fn schema_list(value JsonSchemaValue, key string) ![]JsonSchemaValue {
	if value is []JsonSchemaValue && value.len > 0 {
		return value
	}
	return error('JSON Schema ${key} must be a nonempty array')
}

fn schema_type(fields map[string]JsonSchemaValue) !string {
	if value := fields['type'] {
		if value !is json2.Null {
			return schema_string(value, 'type')
		}
	}
	return ''
}

fn schema_has_properties(fields map[string]JsonSchemaValue) bool {
	if 'properties' in fields {
		return true
	}
	if additional := fields['additionalProperties'] {
		return !(additional is bool && additional)
	}
	return false
}

fn (c &JsonSchemaCompiler) ref_target(ref string) !JsonSchemaValue {
	if !ref.starts_with('#/') {
		return error(r'JSON Schema only supports local $ref paths starting with #/')
	}
	mut target := c.document
	for key in ref[2..].split('/') {
		match target {
			map[string]JsonSchemaValue {
				target = target[key] or { return error('unresolved JSON Schema reference ${ref}') }
			}
			[]JsonSchemaValue {
				idx := strconv.parse_uint(key, 10, 31) or {
					return error('invalid array index in JSON Schema reference ${ref}')
				}
				target = target[int(idx)] or { return error('unresolved JSON Schema reference ${ref}') }
			}
			else { return error('unresolved JSON Schema reference ${ref}') }
		}
	}
	return target
}

fn (mut c JsonSchemaCompiler) compile_ref(ref string, depth int) !string {
	if name := c.refs[ref] {
		return name
	}
	target := c.ref_target(ref)!
	name := c.reserve_rule()!
	c.refs[ref] = name
	body := c.compile(target, depth + 1)!
	c.set_rule(name, body)!
	return name
}

fn (mut c JsonSchemaCompiler) compile(value JsonSchemaValue, depth int) !string {
	schema_depth(depth)!
	if value is bool {
		if value {
			return 'json-value'
		}
		return error('JSON Schema false has no matching grammar')
	}
	fields := if value is map[string]JsonSchemaValue {
		value
	} else {
		return error('JSON Schema must be an object or boolean')
	}
	if ref := fields[r'$ref'] {
		return c.compile_ref(schema_string(ref, r'$ref')!, depth)
	}
	for key in ['oneOf', 'anyOf'] {
		if branches := fields[key] {
			mut choices := []string{}
			for child in schema_list(branches, key)! {
				choices << c.compile(child, depth + 1)!
			}
			return '(${choices.join(' | ')})'
		}
	}
	if names := fields['type'] {
		if names is []JsonSchemaValue {
			mut choices := []string{}
			mut child := map[string]JsonSchemaValue{}
			for key, field in fields {
				child[key] = field
			}
			for name in schema_list(names, 'type')! {
				child['type'] = JsonSchemaValue(schema_string(name, 'type')!)
				choices << c.compile(child, depth + 1)!
			}
			return '(${choices.join(' | ')})'
		}
	}
	if literal := fields['const'] {
		return schema_literal(literal)
	}
	if values := fields['enum'] {
		mut choices := []string{}
		for literal in schema_list(values, 'enum')! {
			choices << schema_literal(literal)!
		}
		return '(${choices.join(' | ')})'
	}
	kind := schema_type(fields)!
	has_properties := schema_has_properties(fields)
	if all := fields['allOf'] {
		if (kind in ['', 'object'] && !has_properties) || kind == 'string' {
			return c.compile_allof(schema_list(all, 'allOf')!, depth)!
		}
	}
	match kind {
		'object' { return c.compile_object(fields, depth) }
		'array' { return c.compile_array(fields, depth) }
		'string' { return compile_schema_string(fields) }
		'integer' { return json_schema_integer(schema_integer_bounds(fields)!) }
		'number', 'boolean', 'null' { return 'json-${kind}' }
		'' {
			if has_properties {
				return c.compile_object(fields, depth)
			}
			if 'items' in fields || 'prefixItems' in fields {
				return c.compile_array(fields, depth)
			}
			if 'pattern' in fields || 'minLength' in fields || 'maxLength' in fields
				|| schema_format(fields)! != '' {
				return compile_schema_string(fields)
			}
			return 'json-value'
		}
		else { return error('unrecognized JSON Schema type ${kind}') }
	}
}

fn schema_count(fields map[string]JsonSchemaValue, key string, fallback int) !int {
	value := fields[key] or { return fallback }
	if value is JsonSchemaNumber {
		count := strconv.parse_uint(value.text, 10, 31) or {
			return error('JSON Schema ${key} must be a nonnegative integer')
		}
		if count <= grammar_repeat_limit {
			return int(count)
		}
		return error('JSON Schema ${key} exceeds the grammar repetition limit')
	}
	return error('JSON Schema ${key} must be a nonnegative integer')
}

fn schema_repeat(rule string, minimum int, maximum int) string {
	if maximum == 0 {
		return ''
	}
	if minimum == 0 && maximum == 1 {
		return '${rule}?'
	}
	if maximum < 0 {
		if minimum == 0 {
			return '${rule}*'
		}
		if minimum == 1 {
			return '${rule}+'
		}
		return '${rule}{${minimum},}'
	}
	return '${rule}{${minimum},${maximum}}'
}

fn (mut c JsonSchemaCompiler) compile_array(fields map[string]JsonSchemaValue, depth int) !string {
	items := fields['items'] or { fields['prefixItems'] or { JsonSchemaValue(true) } }
	if items is []JsonSchemaValue {
		mut parts := []string{cap: items.len}
		for item in items {
			parts << c.compile(item, depth + 1)!
		}
		return '"[" json-space ${parts.join(' "," json-space ')} json-space "]"'
	}
	body := c.compile(items, depth + 1)!
	rule := c.add_rule(body)!
	minimum := schema_count(fields, 'minItems', 0)!
	maximum := schema_count(fields, 'maxItems', -1)!
	if maximum >= 0 && maximum < minimum {
		return error('JSON Schema array has an empty length range')
	}
	if maximum == 0 {
		return '"[" json-space json-space "]"'
	}
	rest := schema_repeat('("," json-space ${rule})', if minimum == 0 { 0 } else { minimum - 1 },
		if maximum < 0 { -1 } else { maximum - 1 })
	sequence := '${rule} ${rest}'
	if minimum == 0 {
		return '"[" json-space (${sequence})? json-space "]"'
	}
	return '"[" json-space ${sequence} json-space "]"'
}

fn schema_format(fields map[string]JsonSchemaValue) !string {
	value := fields['format'] or { return '' }
	format := schema_string(value, 'format')!
	return match format {
		'date' { 'json-date' }
		'time' { 'json-time' }
		'date-time' { 'json-date "T" json-time' }
		'uuid', 'uuid1', 'uuid2', 'uuid3', 'uuid4', 'uuid5' { 'json-uuid' }
		else { '' }
	}
}

fn compile_schema_string(fields map[string]JsonSchemaValue) !string {
	minimum := schema_count(fields, 'minLength', 0)!
	maximum := schema_count(fields, 'maxLength', -1)!
	format := schema_format(fields)!
	if value := fields['pattern'] {
		pattern := schema_string(value, 'pattern')!
		if pattern != '' {
			return compile_schema_pattern(pattern)
		}
	}
	if format == 'json-uuid' {
		return format
	}
	if format != '' {
		return '"\\"" ${format} "\\""'
	}
	if maximum >= 0 && maximum < minimum {
		return error('JSON Schema string has an empty length range')
	}
	return '"\\"" ${schema_repeat('json-char', minimum, maximum)} "\\""'
}
