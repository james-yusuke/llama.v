module engine

import math

// An adapter belongs to the Model that loaded it and may be shared by contexts.
@[heap; noinit]
pub struct LoraAdapter {
	owner  &Model
	alpha  f32
	digest []u8
mut:
	weights  map[string]LoraWeights
	mappings []ModelMapping
}

pub struct LoraSelection {
pub:
	adapter &LoraAdapter = unsafe { nil }
	scale   f32          = 1
}

struct LoraWeights {
	a    []&WeightMatrix
	b    []&WeightMatrix
	rank int
}

// load_lora maps an adapter GGUF and validates its tensors against this model.
// It counts against the same mapped, decoded and GPU weight budgets as the
// base weights. Closing the model releases its adapters.
pub fn (mut model Model) load_lora(path string) !&LoraAdapter {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.closed {
		return error('model is closed')
	}
	g, mut mappings := read_model_files(path, model.lora_budget.max_model_bytes)!
	mut loaded := false
	defer {
		if !loaded {
			close_mappings(mut mappings)
		}
	}
	if g.value[string]('general.type')! != 'adapter' || g.value[string]('adapter.type')! != 'lora' {
		return error('expected a LoRA adapter GGUF')
	}
	if g.value[string]('general.architecture')! != model.arch {
		return error('LoRA architecture does not match ${model.arch}')
	}
	if 'adapter.alora.invocation_tokens' in g.meta {
		return error('activated LoRA invocation tokens are not supported')
	}
	alpha := g.optional[f32]('adapter.lora.alpha', 0)!
	if math.is_nan(alpha) || math.is_inf(alpha, 0) {
		return error('LoRA alpha must be finite')
	}
	mut budget := g.check_weight_budget(model.lora_budget)!
	weights := model.read_lora_weights(&g)!
	digest := digest_mappings(mappings)!
	for mapping in mappings {
		budget.max_model_bytes -= mapping.size
	}
	adapter := &LoraAdapter{
		owner:    model
		alpha:    alpha
		digest:   digest
		weights:  weights
		mappings: mappings
	}
	model.lora_budget = budget
	model.lora_adapters << adapter
	loaded = true
	return adapter
}

fn (model &Model) read_lora_weights(g &Gguf) !map[string]LoraWeights {
	mut targets := map[string]bool{}
	for name, _ in g.tensors {
		if name.ends_with('.lora_a') || name.ends_with('.lora_b') {
			targets[name[..name.len - '.lora_a'.len]] = true
		} else if !name.ends_with('_norm.weight') {
			return error('unexpected LoRA tensor ${name}')
		}
	}
	mut weights := map[string]LoraWeights{}
	for name, _ in targets {
		shape := model.shapes[name] or { return error('LoRA target ${name} is absent from the base model') }
		if shape.len < 2 {
			return error('LoRA target ${name} is not a projection matrix')
		}
		a_name, b_name := name + '.lora_a', name + '.lora_b'
		info := g.tensors[a_name] or { return error('missing LoRA tensor ${a_name}') }
		if b_name !in g.tensors {
			return error('missing LoRA tensor ${b_name}')
		}
		if info.shape.len != shape.len {
			return error('LoRA tensor ${a_name} has the wrong dimension count')
		}
		if name == 'token_embd.weight' {
			rank := info.shape[0]
			a := g.matrix(a_name, shape[1], rank)!
			b := g.matrix(b_name, shape[0], rank)!
			weights[name] = LoraWeights{ a: [a], b: [b], rank: rank }
		} else if shape.len == 3 {
			rank := info.shape[1]
			a := g.expert_matrices(a_name, rank, shape[0], shape[2])!
			b := g.expert_matrices(b_name, shape[1], rank, shape[2])!
			weights[name] = LoraWeights{ a: a, b: b, rank: rank }
		} else {
			rank := info.shape[1]
			a := g.matrix(a_name, rank, shape[0])!
			b := g.matrix(b_name, shape[1], rank)!
			weights[name] = LoraWeights{ a: [a], b: [b], rank: rank }
		}
	}
	return weights
}

fn (model &Model) resolve_loras(selection []LoraSelection) ![]LoraSelection {
	mut active := []LoraSelection{cap: selection.len}
	mut seen := map[u64]bool{}
	for item in selection {
		if isnil(item.adapter) || voidptr(item.adapter.owner) != voidptr(model) {
			return error('LoRA adapter was not loaded by this model')
		}
		if math.is_nan(item.scale) || math.is_inf(item.scale, 0)
			|| math.is_inf(item.scale * item.adapter.alpha, 0) {
			return error('LoRA scale must be finite')
		}
		key := u64(voidptr(item.adapter))
		if item.scale != 0 && key !in seen {
			active << item
			seen[key] = true
		}
	}
	return active
}

fn (selection LoraSelection) weight_scale(rank int) f32 {
	alpha := selection.adapter.alpha
	return if alpha == 0 { selection.scale } else { selection.scale * alpha / f32(rank) }
}
