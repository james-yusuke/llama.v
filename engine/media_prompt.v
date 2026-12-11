module engine

import math

pub const media_marker = '<__media__>'
pub const image_marker = media_marker

enum MediaKind {
	image
	audio
}

struct MediaPromptChunk {
	embedding MediaEmbedding
mut:
	tokens []int
}

struct ImageGrid {
	width  int
	height int
}

struct MediaEmbedding {
	rows [][]f32
	grid ImageGrid
	kind MediaKind
}

fn (embedding MediaEmbedding) rope_offset() int {
	if embedding.grid.width == 0 {
		return 0
	}
	return embedding.rows.len - math.max(embedding.grid.width, embedding.grid.height)
}

// MediaInput is one projected image, audio clip or video.
pub type MediaInput = AudioEmbedding | ImageEmbedding | VideoEmbedding

pub fn (input MediaInput) row_count() int {
	return match input {
		ImageEmbedding { input.row_count() }
		AudioEmbedding { input.row_count() }
		VideoEmbedding { input.row_count() }
	}
}

// MediaPrompt contains text and projected media in prompt order.
@[noinit]
pub struct MediaPrompt {
mut:
	chunks      []MediaPromptChunk
	positions   []int
	text_tokens []int
	vocabulary  &Tokenizer
	rope_offset int
}

// tokens returns only the text token IDs. Projected media occupy additional positions.
pub fn (prompt &MediaPrompt) tokens() []int {
	return prompt.text_tokens.clone()
}

pub fn (prompt &MediaPrompt) token_count() int {
	return prompt.positions.len
}

// position_count returns the next rotary coordinate after the prompt.
pub fn (prompt &MediaPrompt) position_count() int {
	return prompt.positions.len - prompt.rope_offset
}

// prepare_media_prompt replaces each <__media__> marker with the next input and its delimiters.
pub fn (mut model Model) prepare_media_prompt(prompt string, inputs []MediaInput, limit int) !MediaPrompt {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.closed || (model.arch != 'gemma-embedding2' && !model.causal_gemma4_media()) {
		return error('mixed media prompts require an open EmbeddingGemma 2 or causal Gemma 4 model')
	}
	return model.tokenize_media_prompt(prompt, inputs, math.min(limit, model.config.context))
}

struct MediaDelimiters {
	begin int
	end   int
}

fn media_labels(arch string, kind MediaKind) (string, string) {
	if kind == .audio {
		if arch in ['gemma-embedding2', 'gemma4'] {
			return '<|audio>', '<audio|>'
		}
		return '<|audio_start|>', '<|audio_end|>'
	}
	if arch == 'qwen3vl' {
		return '<|vision_start|>', '<|vision_end|>'
	}
	if arch in ['gemma-embedding2', 'gemma4'] {
		return '<|image>', '<image|>'
	}
	return '<start_of_image>', '<end_of_image>'
}

fn (model &Model) media_delimiters(kind MediaKind) !MediaDelimiters {
	begin, end := media_labels(model.arch, kind)
	return MediaDelimiters{
		begin: model.tokenizer.media_delimiter(begin)!
		end:   model.tokenizer.media_delimiter(end)!
	}
}

fn (model &Model) tokenize_media_prompt(prompt string, inputs []MediaInput, limit int) !MediaPrompt {
	if inputs.len == 0 || limit <= 0 || inputs.len > limit {
		return error('provide media embeddings and a positive prompt capacity')
	}
	fragments := prompt.split(media_marker)
	if fragments.len != inputs.len + 1 {
		return error('prompt requires one <__media__> marker per media input')
	}
	mut result := MediaPrompt{ vocabulary: &model.tokenizer }
	if model.tokenizer.add_bos {
		result.append_prompt_tokens([model.tokenizer.bos], limit)!
	}
	mut delimiters := map[MediaKind]MediaDelimiters{}
	for i, fragment in fragments {
		model.append_prompt_text(mut result, fragment, limit)!
		if i == inputs.len {
			break
		}
		input := inputs[i]
		kind := if input is AudioEmbedding { MediaKind.audio } else { MediaKind.image }
		labels := delimiters[kind] or {
			pair := model.media_delimiters(kind)!
			delimiters[kind] = pair
			pair
		}
		match input {
			ImageEmbedding {
				model.append_prompt_embedding(mut result, MediaEmbedding{ rows: input.rows, grid: input.grid, kind: .image },
					labels, limit)!
			}
			AudioEmbedding {
				model.append_prompt_embedding(mut result, MediaEmbedding{ rows: input.rows, kind: .audio },
					labels, limit)!
			}
			VideoEmbedding {
				model.append_prompt_video(mut result, input, labels, limit)!
			}
		}
	}
	if model.tokenizer.add_eos {
		result.append_prompt_tokens([model.tokenizer.eos], limit)!
	}
	return result
}

fn (mut prompt MediaPrompt) append_prompt_tokens(tokens []int, limit int) ! {
	if tokens.len > limit - prompt.positions.len {
		return error('media prompt exceeds the ${limit}-token context')
	}
	if tokens.len == 0 {
		return
	}
	last := prompt.chunks.len - 1
	if last >= 0 && prompt.chunks[last].tokens.len > 0 {
		prompt.chunks[last].tokens << tokens
	} else {
		prompt.chunks << MediaPromptChunk{ tokens: tokens }
	}
	prompt.positions << tokens
	prompt.text_tokens << tokens
}

fn (model &Model) append_prompt_text(mut prompt MediaPrompt, text string, limit int) ! {
	tokens := model.tokenizer.encode_with_bos(text, limit - prompt.positions.len, false)!
	prompt.append_prompt_tokens(tokens, limit)!
}

fn (model &Model) append_prompt_embedding(mut prompt MediaPrompt, embedding MediaEmbedding, labels MediaDelimiters, limit int) ! {
	prompt.append_prompt_tokens([labels.begin], limit)!
	model.validate_media_rows(embedding, limit - prompt.positions.len)!
	prompt.chunks << MediaPromptChunk{ embedding: embedding }
	prompt.positions << []int{len: embedding.rows.len, init: -1}
	prompt.rope_offset += embedding.rope_offset()
	prompt.append_prompt_tokens([labels.end], limit)!
}

fn (tokenizer &Tokenizer) media_delimiter(label string) !int {
	ids := if bpe := tokenizer.bpe {
		bpe.special[label[0]] or { []int{} }
	} else {
		tokenizer.spm_special
	}
	for id in ids {
		if tokenizer.tokens[id] == label {
			return id
		}
	}
	return error('tokenizer has no ${label} delimiter')
}

fn (m &Model) validate_media_rows(embedding MediaEmbedding, capacity int) ! {
	kind := embedding.kind
	if embedding.rows.len == 0 || embedding.rows.len > capacity {
		return error('${kind} rows are empty or exceed remaining context positions')
	}
	grid := embedding.grid
	mut width := m.config.dim
	if kind == .image && m.arch == 'qwen3vl' {
		if grid.width <= 0 || grid.height <= 0 || i64(grid.width) * grid.height != embedding.rows.len {
			return error('Qwen3VL image requires a grid matching the projected rows')
		}
		width *= 1 + m.config.qwen3vl.deepstack_layers
	} else if grid.width != 0 || grid.height != 0 {
		return error('${kind} grid belongs to a different decoder architecture')
	}
	for row in embedding.rows {
		if row.len != width || row.any(math.is_nan(it) || math.is_inf(it, 0)) {
			return error('${kind} embedding has an invalid width or nonfinite value')
		}
	}
}

// decode_media_prompt starts a fresh sequence from prepared text and projected media.
pub fn (mut context Context) decode_media_prompt(prompt MediaPrompt, selection []LoraSelection) ![]f32 {
	if context.closed || context.failed || context.position != 0 {
		return error('media prompt decoding requires an open context at position zero')
	}
	if prompt.vocabulary != &context.model.tokenizer || prompt.positions.len > context.capacity {
		return error('media prompt belongs to another model or exceeds context capacity')
	}
	loras := context.model.resolve_loras(selection)!
	activations := lora_activations(loras, prompt.positions)
	mut logits := []f32{}
	for i, chunk in prompt.chunks {
		if chunk.tokens.len > 0 {
			output := context.decode_tokens(chunk.tokens, [], activations)!
			logits = output[0].logits
		} else if chunk.embedding.kind == .image && !context.model.causal_gemma4_media() {
			context.backend.activate_loras(activations, context.position)
			logits = context.decode_image_rows(chunk.embedding, i + 1 == prompt.chunks.len)!
		} else {
			logits = context.decode_causal_media_rows(chunk.embedding.rows, i + 1 == prompt.chunks.len,
				activations)!
		}
	}
	return logits
}
