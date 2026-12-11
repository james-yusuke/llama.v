module engine

// AudioPrompt contains text tokens and projected audio in prompt order.
@[noinit]
pub struct AudioPrompt {
	data MediaPrompt
}

pub fn (prompt &AudioPrompt) token_count() int {
	return prompt.data.token_count()
}

// tokens returns only the text token IDs. Audio rows occupy additional positions.
pub fn (prompt &AudioPrompt) tokens() []int {
	return prompt.data.tokens()
}

// prepare_audio_prompt replaces each <__media__> marker with audio and the model's delimiters.
pub fn (mut model Model) prepare_audio_prompt(prompt string, inputs []AudioEmbedding, limit int) !AudioPrompt {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.closed || (model.arch !in ['qwen3vl', 'gemma-embedding2'] && !model.causal_gemma4_media()) {
		return error('audio prompts require an open audio-capable model')
	}
	return AudioPrompt{
		data: model.tokenize_media_prompt(prompt, inputs.map(MediaInput(it)), limit)!
	}
}

// decode_audio_prompt starts a fresh sequence with the prepared audio and text.
pub fn (mut context Context) decode_audio_prompt(prompt AudioPrompt, selection []LoraSelection) ![]f32 {
	return context.decode_media_prompt(prompt.data, selection)
}

// decode_audio appends one clip to an open audio-capable sequence. The caller supplies audio delimiters.
pub fn (mut context Context) decode_audio(audio AudioEmbedding) ![]f32 {
	if context.closed || context.failed
		|| (context.model.arch != 'qwen3vl' && !context.model.causal_gemma4_media()) {
		return error('audio decoding requires an open audio-capable context')
	}
	context.model.validate_media_rows(MediaEmbedding{ rows: audio.rows, kind: .audio },
		context.capacity - context.position)!
	return context.decode_causal_media_rows(audio.rows, true, none)
}

fn (mut context Context) decode_causal_media_rows(rows [][]f32, need_logits bool, activations ?[]LoraActivation) ![]f32 {
	mut output := []f32{}
	for i, row in rows {
		position := context.position
		if schedule := activations {
			context.backend.activate_loras(schedule, position)
		}
		final := need_logits && i + 1 == rows.len
		mut hidden := row.clone()
		embedding := context.forward_causal_media_row(mut hidden, position, final) or {
			context.failed = true
			return err
		}
		if final {
			output = context.model.project_logits(embedding, mut context.backend) or {
				context.failed = true
				return err
			}
		}
		context.position++
	}
	context.last_logits = output.clone()
	return output
}

fn (mut context Context) forward_causal_media_row(mut hidden []f32, position int, final bool) ![]f32 {
	if context.model.causal_gemma4_media() {
		// The projected row is already scaled. Gemma 4 uses token zero for its layer embeddings.
		return context.model.forward_gemma4(mut hidden, 0, position, context.capacity, final,
			mut context.cache, mut context.backend)
	}
	return context.model.forward_hidden(mut hidden, position, context.capacity, final,
		mut context.cache, mut context.backend,
		rope: mrope_text_position(position - context.rope_offset)
	)
}
