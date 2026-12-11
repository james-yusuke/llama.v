module engine

// AudioPrompt contains text tokens and projected audio in prompt order.
@[noinit]
pub struct AudioPrompt {
	data MediaPrompt
}

pub fn (prompt &AudioPrompt) token_count() int {
	return prompt.data.positions.len
}

// tokens returns only the text token IDs. Audio rows occupy additional positions.
pub fn (prompt &AudioPrompt) tokens() []int {
	return prompt.data.text_tokens.clone()
}

// prepare_audio_prompt replaces each <__media__> marker with audio and the model's delimiters.
pub fn (mut model Model) prepare_audio_prompt(prompt string, inputs []AudioEmbedding, limit int) !AudioPrompt {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.closed || model.arch !in ['qwen3vl', 'gemma-embedding2'] {
		return error('audio prompts require an open audio-capable model')
	}
	begin, end := if model.arch == 'gemma-embedding2' {
		'<|audio>', '<audio|>'
	} else {
		'<|audio_start|>', '<|audio_end|>'
	}
	return AudioPrompt{
		data: model.prepare_media_prompt(prompt, inputs.map(MediaEmbedding{ rows: it.rows }), limit, .audio,
			begin, end)!
	}
}

// decode_audio_prompt starts a fresh sequence with the prepared audio and text.
pub fn (mut context Context) decode_audio_prompt(prompt AudioPrompt, selection []LoraSelection) ![]f32 {
	return context.decode_media_prompt(prompt.data, selection)
}

// decode_audio appends one clip to an open Qwen3-ASR sequence. The caller supplies audio delimiters.
pub fn (mut context Context) decode_audio(audio AudioEmbedding) ![]f32 {
	if context.closed || context.failed || context.model.arch != 'qwen3vl' {
		return error('audio decoding requires an open Qwen3-ASR context')
	}
	context.model.validate_media_rows(MediaEmbedding{ rows: audio.rows },
		context.capacity - context.position, .audio)!
	return context.decode_audio_rows(audio.rows, true, none)
}

fn (mut context Context) decode_audio_rows(rows [][]f32, need_logits bool, activations ?[]LoraActivation) ![]f32 {
	mut output := []f32{}
	for i, row in rows {
		position := context.position
		if schedule := activations {
			context.backend.activate_loras(schedule, position)
		}
		final := need_logits && i + 1 == rows.len
		mut hidden := row.clone()
		// All four M-RoPE axes advance together for Qwen3-ASR audio.
		rotary_position := position - context.rope_offset
		embedding := context.model.forward_hidden(mut hidden, position, context.capacity, final,
			mut context.cache, mut context.backend,
			rope: MropePosition{
				axes: [rotary_position, rotary_position, rotary_position, rotary_position]!
			}
		) or {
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
