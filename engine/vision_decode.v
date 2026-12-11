module engine

// ImagePrompt contains tokenized text and projected image rows in prompt order.
@[noinit]
pub struct ImagePrompt {
	data MediaPrompt
}

pub fn (prompt &ImagePrompt) token_count() int {
	return prompt.data.positions.len
}

// tokens returns only the text token IDs. Image rows occupy additional positions.
pub fn (prompt &ImagePrompt) tokens() []int {
	return prompt.data.text_tokens.clone()
}

// prepare_image_prompt replaces each <__media__> marker with an image and its Gemma 3 delimiters.
pub fn (mut model Model) prepare_image_prompt(prompt string, images []ImageEmbedding, limit int) !ImagePrompt {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.closed || model.arch != 'gemma3' {
		return error('image prompts require an open Gemma 3 text model')
	}
	return ImagePrompt{
		data: model.prepare_media_prompt(prompt, images.map(it.rows), limit, .image,
			'<start_of_image>', '<end_of_image>')!
	}
}

// decode_image_prompt starts a fresh sequence with the prepared image prompt.
pub fn (mut context Context) decode_image_prompt(prompt ImagePrompt, selection []LoraSelection) ![]f32 {
	return context.decode_media_prompt(prompt.data, selection)
}

// decode_image appends one image to an open Gemma 3 sequence. The caller
// supplies surrounding text tokens when using the model's image delimiters.
pub fn (mut context Context) decode_image(image ImageEmbedding) ![]f32 {
	if context.closed || context.failed || context.model.arch != 'gemma3' {
		return error('image decoding requires an open Gemma 3 context')
	}
	context.model.validate_media_rows(image.rows, context.capacity - context.position, .image)!
	return context.decode_image_rows(image.rows, true)
}

fn (mut context Context) decode_image_rows(rows [][]f32, need_logits bool) ![]f32 {
	logits := context.model.forward_image(rows, context.position, context.capacity, need_logits,
		mut context.cache, mut context.backend) or {
		context.failed = true
		return err
	}
	context.position += rows.len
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
