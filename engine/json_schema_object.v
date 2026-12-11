module engine

struct JsonSchemaProperty {
	name     string
	value    JsonSchemaValue
	required bool
}

fn schema_properties(fields map[string]JsonSchemaValue, force_required bool) ![]JsonSchemaProperty {
	value := fields['properties'] or { return []JsonSchemaProperty{} }
	if value !is map[string]JsonSchemaValue {
		return error('JSON Schema properties must be an object')
	}
	mut required := map[string]bool{}
	if names := fields['required'] {
		if names is []JsonSchemaValue {
			for name in names {
				if name is string {
					required[name] = true
				}
			}
		}
	}
	mut properties := []JsonSchemaProperty{cap: value.len}
	for name, child in value {
		properties << JsonSchemaProperty{
			name:     name
			value:    child
			required: force_required || name in required
		}
	}
	return properties
}

fn (mut c JsonSchemaCompiler) compile_object(fields map[string]JsonSchemaValue, depth int) !string {
	properties := schema_properties(fields, false)!
	additional := fields['additionalProperties'] or { JsonSchemaValue('properties' !in fields) }
	return c.object_rule(properties, additional, depth)
}

fn (mut c JsonSchemaCompiler) object_rule(properties []JsonSchemaProperty, additional JsonSchemaValue, depth int) !string {
	mut required := []string{}
	mut optional := []string{}
	mut names := []string{cap: properties.len}
	for property in properties {
		key := schema_literal(JsonSchemaValue(property.name))!
		value := c.compile(property.value, depth + 1)!
		rule := c.add_rule('${key} json-space ":" json-space ${value}')!
		if property.required {
			required << rule
		} else {
			optional << rule
		}
		names << property.name
	}
	mut extra := ''
	if !(additional is bool && !additional) {
		value := c.compile(additional, depth + 1)!
		key := if names.len == 0 {
			'json-string'
		} else {
			c.add_rule(schema_extra_keys(names)!)!
		}
		extra = c.add_rule('${key} ":" json-space ${value}')!
	}
	if required.len == 0 && optional.len == 0 && extra == '' {
		return '"{" json-space "}"'
	}
	mut tail := if extra == '' { '' } else { '("," json-space ${extra})*' }
	if required.len > 0 {
		mut ordered := [required.join(' "," json-space ')]
		for rule in optional {
			ordered << '("," json-space ${rule})?'
		}
		ordered << tail
		return '"{" json-space ${ordered.join(' ')} json-space "}"'
	}
	// A first item has no comma. Every following optional item can be
	// skipped while preserving the order of the declared properties.
	mut first := if extra == '' { '' } else { c.add_rule('${extra} ${tail}')! }
	for index := optional.len - 1; index >= 0; index-- {
		rule := optional[index]
		first = if first == '' {
			rule
		} else {
			c.add_rule('${rule} ${tail} | ${first}')!
		}
		if index > 0 {
			tail = c.add_rule('("," json-space ${rule})? ${tail}')!
		}
	}
	return '"{" json-space ${first}? json-space "}"'
}

fn schema_extra_keys(names []string) !string {
	branches := schema_key_branches(names.map(it.runes()), 0)!
	optional := if '' in names { '' } else { '?' }
	return '["] (${branches})${optional} ["]'
}

// Mirror the pinned extra-key rule. Once a key diverges from every named
// property, its remaining characters are unconstrained JSON characters.
fn schema_key_branches(names [][]rune, depth int) !string {
	schema_depth(depth)!
	mut children := map[rune][][]rune{}
	for name in names {
		if name.len > 0 {
			children[name[0]] << name[1..]
		}
	}
	mut choices := []string{cap: children.len + 1}
	mut excluded := '"'
	for first, suffixes in children {
		character := schema_class_character(first)
		excluded += character
		if suffixes.any(it.len > 0) {
			branches := schema_key_branches(suffixes, depth + 1)!
			choices << '[${character}] (${branches})'
		} else {
			choices << '[${character}] json-char+'
		}
	}
	if children.len > 0 {
		choices << '[^${excluded}] json-char*'
	}
	return choices.join(' | ')
}

fn schema_class_character(value rune) string {
	if value < 32 || value == 127 || u32(value) in [u32(92), 91, 93, 45, 94] {
		return '\\x${value:02x}'
	}
	return value.str()
}

struct JsonSchemaIntersection {
mut:
	properties []JsonSchemaProperty
	enums      map[string]int
	leaves     []JsonSchemaValue
}

fn (c &JsonSchemaCompiler) collect_allof(value JsonSchemaValue, mut intersection JsonSchemaIntersection, required bool, depth int) ! {
	schema_depth(depth)!
	if value is bool && value {
		return
	}
	if value is map[string]JsonSchemaValue {
		if ref := value[r'$ref'] {
			c.collect_allof(c.ref_target(schema_string(ref, r'$ref')!)!, mut intersection,
				required, depth + 1)!
			return
		}
		kind := schema_type(value)!
		if 'const' !in value && ('oneOf' in value || 'anyOf' in value) {
			if required {
				alternatives := value['oneOf'] or { value['anyOf'] or { return } }
				for child in schema_list(alternatives, 'oneOf or anyOf')! {
					c.collect_allof(child, mut intersection, false, depth + 1)!
				}
			}
			return
		}
		if 'const' !in value {
			if values := value['enum'] {
				for literal in schema_list(values, 'enum')! {
					key := schema_literal(literal)!
					intersection.enums[key]++
				}
				return
			}
			has_properties := schema_has_properties(value)
			if (kind == 'object' && 'allOf' !in value) || (kind in ['', 'object'] && has_properties) {
				intersection.properties << schema_properties(value, required)!
				return
			}
			if kind == '' && 'allOf' !in value && 'items' !in value && 'prefixItems' !in value
				&& 'pattern' !in value && 'minLength' !in value && 'maxLength' !in value
				&& schema_format(value)! == '' {
				return
			}
		}
	} else if value !is bool {
		return error('JSON Schema allOf elements must be objects or booleans')
	} else {
		return error('JSON Schema false has no matching grammar')
	}
	if required {
		intersection.leaves << value
	}
}

fn (mut c JsonSchemaCompiler) compile_allof(children []JsonSchemaValue, depth int) !string {
	mut intersection := JsonSchemaIntersection{}
	for child in children {
		c.collect_allof(child, mut intersection, true, depth + 1)!
	}
	mut common := []string{}
	for literal, count in intersection.enums {
		if count == children.len {
			common << literal
		}
	}
	if common.len > 0 {
		return '(${common.join(' | ')})'
	}
	if intersection.properties.len == 0 {
		if intersection.leaves.len == 1 {
			return c.compile(intersection.leaves[0], depth + 1)
		}
		if intersection.leaves.len > 1 {
			number := schema_numeric_intersection(intersection.leaves)!
			if number != '' {
				return number
			}
		}
	}
	return c.object_rule(intersection.properties, JsonSchemaValue(false), depth)
}
