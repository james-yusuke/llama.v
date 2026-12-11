module engine

import math

pub enum EmbeddingPooling {
	model_default
	none
	mean
	cls
	last
}

@[params]
pub struct EmbeddingOptions {
pub mut:
	pooling        EmbeddingPooling
	normalization  int = -1
	loras          []LoraSelection
	control_vector &ControlVector = unsafe { nil }
}

pub fn parse_embedding_pooling(name string) !EmbeddingPooling {
	return match name {
		'none' { .none }
		'mean' { .mean }
		'cls' { .cls }
		'last' { .last }
		else { error('unsupported embedding pooling ${name}. Expected none, mean, cls, or last') }
	}
}

fn (model &Model) embedding_pooling(requested EmbeddingPooling) !EmbeddingPooling {
	if requested != .model_default {
		return requested
	}
	return match model.config.pooling {
		0 { .none }
		1 { .mean }
		2 { .cls }
		3 { .last }
		else { error('unsupported model embedding pooling type ${model.config.pooling}') }
	}
}

// embed evaluates one independent sequence with the selected backend. It
// returns one row per token for none or one row for a sequence pooling mode.
// Activated adapters follow their invocation sequences in the input.
// Normalization -1 preserves raw values, 0 scales by max absolute value to
// the int16 range, and positive values select the p-norm.
pub fn (mut model Model) embed(tokens []int, options EmbeddingOptions) ![][]f32 {
	if tokens.len == 0 {
		return error('provide at least one embedding token')
	}
	if options.normalization < -1 {
		return error('embedding normalization must be -1 or greater')
	}
	for id in tokens {
		if id < 0 || id >= model.tokenizer.tokens.len {
			return error('token ID ${id} is outside the model vocabulary')
		}
	}
	pooling := model.embedding_pooling(options.pooling)!
	if tokens.len > model.config.context {
		return error('embedding tokens exceed the model context')
	}
	if model.config.bidirectional {
		return model.embed_bidirectional(tokens, [], pooling, options)
	}
	// CLS pooling uses the first causal token, independent of later context.
	positions := if pooling == .cls { 1 } else { tokens.len }
	mut context := model.new_context(positions,
		loras:          options.loras
		control_vector: options.control_vector
	)!
	defer { context.close() }
	activations := lora_activations(context.backend.loras, tokens)
	mut rows := [][]f32{}
	mut sum := []f64{len: if pooling == .mean { model.config.dim } else { 0 }}
	for position in 0 .. positions {
		context.backend.activate_loras(activations, position)
		output := pooling != .last || position == positions - 1
		mut row := model.forward_embedding(tokens[position], position, positions, output,
			mut context.cache, mut context.backend)!
		if pooling == .mean {
			for i, value in row {
				sum[i] += value
			}
		} else if output {
			normalize_embedding(mut row, options.normalization)
			rows << row
		}
	}
	if pooling == .mean {
		mut row := []f32{len: sum.len, init: f32(sum[index] / positions)}
		normalize_embedding(mut row, options.normalization)
		rows << row
	}
	return rows
}

// embed_image_prompt evaluates all image and text positions together before pooling.
pub fn (mut model Model) embed_image_prompt(prompt ImagePrompt, options EmbeddingOptions) ![][]f32 {
	return model.embed_media_prompt(prompt.data, options)
}

// embed_audio_prompt evaluates all audio and text positions together before pooling.
pub fn (mut model Model) embed_audio_prompt(prompt AudioPrompt, options EmbeddingOptions) ![][]f32 {
	return model.embed_media_prompt(prompt.data, options)
}

// embed_media_prompt evaluates all text, image and audio positions together before pooling.
pub fn (mut model Model) embed_media_prompt(data MediaPrompt, options EmbeddingOptions) ![][]f32 {
	if model.arch != 'gemma-embedding2' {
		return error('multimodal embeddings require an EmbeddingGemma 2 model')
	}
	if data.vocabulary != &model.tokenizer || data.positions.len == 0
		|| data.positions.len > model.config.context {
		return error('media prompt belongs to another model or exceeds its context capacity')
	}
	if options.normalization < -1 {
		return error('embedding normalization must be -1 or greater')
	}
	pooling := model.embedding_pooling(options.pooling)!
	mut projected := [][]f32{}
	for chunk in data.chunks {
		projected << chunk.embedding.rows
	}
	return model.embed_bidirectional(data.positions, projected, pooling, options)
}

fn normalize_embedding(mut row []f32, exponent int) {
	if exponent == -1 {
		return
	}
	mut denominator := f64(0)
	match exponent {
		0 {
			for value in row {
				denominator = math.max(denominator, f64(math.abs(value)))
			}
			denominator /= 32760
		}
		2 {
			for value in row {
				denominator += value * value
			}
			denominator = math.sqrt(denominator)
		}
		else {
			for value in row {
				denominator += math.pow(f64(math.abs(value)), f64(exponent))
			}
			denominator = math.pow(denominator, 1.0 / f64(exponent))
		}
	}
	scale := if denominator > 0 { f32(1.0 / denominator) } else { f32(0) }
	for i in 0 .. row.len {
		row[i] *= scale
	}
}
