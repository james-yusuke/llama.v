module engine

import math

pub const image_marker = '<__media__>'

struct ImagePromptChunk {
	tokens []int
	image  ?ImageEmbedding
}

// ImagePrompt contains tokenized text and projected image rows in prompt order.
@[noinit]
pub struct ImagePrompt {
	chunks      []ImagePromptChunk
	positions   []int
	text_tokens []int
	vocabulary  &Tokenizer
}

pub fn (prompt &ImagePrompt) token_count() int {
	return prompt.positions.len
}

// tokens returns the text token IDs. Projected image rows have no token ID.
pub fn (prompt &ImagePrompt) tokens() []int {
	return prompt.text_tokens.clone()
}

// prepare_image_prompt replaces each <__media__> placeholder with an image
// bounded by Gemma 3's start/end image tokens.
pub fn (mut model Model) prepare_image_prompt(prompt string, images []ImageEmbedding, limit int) !ImagePrompt {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.closed || model.arch != 'gemma3' {
		return error('image prompts require an open Gemma 3 text model')
	}
	if images.len == 0 || limit <= 0 || images.len > limit {
		return error('provide image embeddings and a positive image prompt capacity')
	}
	fragments := prompt.split(image_marker)
	if fragments.len != images.len + 1 {
		return error('image prompt requires one <__media__> marker per image')
	}
	begin_image := model.tokenizer.image_delimiter('<start_of_image>')!
	end_image := model.tokenizer.image_delimiter('<end_of_image>')!
	mut chunks := []ImagePromptChunk{}
	mut positions := []int{}
	mut text_tokens := []int{}
	for i, fragment in fragments {
		mut tokens := if i == 0 { []int{} } else { [end_image] }
		tokens << model.tokenizer.encode_with_bos(fragment, limit - positions.len - tokens.len, i == 0)!
		if i < images.len {
			tokens << begin_image
		}
		if tokens.len > limit - positions.len {
			return error('image prompt exceeds the ${limit}-token context')
		}
		if tokens.len > 0 {
			chunks << ImagePromptChunk{ tokens: tokens }
			positions << tokens
			text_tokens << tokens
		}
		if i < images.len {
			image := images[i]
			model.validate_image(image, limit - positions.len)!
			chunks << ImagePromptChunk{ image: image }
			positions << []int{len: image.rows.len, init: -1}
		}
	}
	return ImagePrompt{ chunks: chunks, positions: positions, text_tokens: text_tokens, vocabulary: &model.tokenizer }
}

fn (tokenizer &Tokenizer) image_delimiter(label string) !int {
	for id in tokenizer.spm_special {
		if tokenizer.tokens[id] == label {
			return id
		}
	}
	return error('Gemma 3 tokenizer has no ${label} image delimiter')
}

fn (m &Model) validate_image(image ImageEmbedding, capacity int) ! {
	if image.rows.len == 0 || image.rows.len > capacity {
		return error('image rows are empty or exceed remaining context positions')
	}
	for row in image.rows {
		if row.len != m.config.dim || row.any(math.is_nan(it) || math.is_inf(it, 0)) {
			return error('image embedding has an invalid width or nonfinite value')
		}
	}
}

// decode_image_prompt starts a fresh sequence with the prepared image prompt.
pub fn (mut context Context) decode_image_prompt(prompt ImagePrompt, selection []LoraSelection) ![]f32 {
	if context.closed || context.failed || context.position != 0 {
		return error('image prompt decoding requires an open context at position zero')
	}
	if prompt.vocabulary != &context.model.tokenizer || prompt.token_count() > context.capacity {
		return error('image prompt belongs to another model or exceeds context capacity')
	}
	loras := context.model.resolve_loras(selection)!
	activations := lora_activations(loras, prompt.positions)
	mut logits := []f32{}
	for i, chunk in prompt.chunks {
		if image := chunk.image {
			context.backend.activate_loras(activations, context.position)
			logits = context.decode_image_rows(image, i + 1 == prompt.chunks.len)!
		} else {
			output := context.decode_tokens(chunk.tokens, [], activations)!
			logits = output[0].logits
		}
	}
	return logits
}

// decode_image appends one image to an open Gemma 3 sequence. The caller
// supplies surrounding text tokens when using the model's image delimiters.
pub fn (mut context Context) decode_image(image ImageEmbedding) ![]f32 {
	if context.closed || context.failed || context.model.arch != 'gemma3' {
		return error('image decoding requires an open Gemma 3 context')
	}
	context.model.validate_image(image, context.capacity - context.position)!
	return context.decode_image_rows(image, true)
}

fn (mut context Context) decode_image_rows(image ImageEmbedding, need_logits bool) ![]f32 {
	logits := context.model.forward_image(image.rows, context.position, context.capacity, need_logits,
		mut context.cache, mut context.backend) or {
		context.failed = true
		return err
	}
	context.position += image.rows.len
	context.last_logits = logits.clone()
	return logits
}

fn (m &Model) forward_image(rows [][]f32, begin int, capacity int, need_logits bool, mut cache KvCache, mut backend ProjectorHandle) ![]f32 {
	c := m.config
	norm_options := RmsNormOptions{ round_variance: true }
	mut hidden := rows.map(it.clone())
	end := begin + hidden.len
	for layer_index, layer in m.layers {
		// This layer must see the entire image block before evaluating any
		// query. Its previously decoded text also remains visible.
		layer_start := layer_index * capacity * c.kv_size
		mut queries := [][]f32{cap: hidden.len}
		for i, row in hidden {
			position := begin + i
			cosine, sine := if layer.window > 0 {
				ggml_rope_angles(c.rope_width, c.gemma3.local_rope_base, 1, position, [])
			} else {
				ggml_rope_angles(c.rope_width, c.rope_base, c.rope_factor, position, [])
			}
			normalized := rms_norm(row, layer.attn_norm, c.epsilon, norm_options)
			query, _ := layer.attention.cache_query(normalized, c, layer_start + position * c.kv_size,
				cosine, sine, mut cache, mut backend)!
			queries << query
		}
		for i, query in queries {
			projected := layer.attention.project_cached(query, [], c, begin + i, end, layer_start,
				layer.window, cache, mut backend)!
			layer.finish(mut hidden[i], projected, c, layer_index, norm_options, mut backend)!
		}
	}
	if !need_logits {
		return []f32{}
	}
	embedding := rms_norm(hidden.last(), m.norm, c.epsilon, norm_options)
	return m.project_logits(embedding, mut backend)
}
