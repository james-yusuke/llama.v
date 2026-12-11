module engine

import math

pub const media_marker = '<__media__>'
pub const image_marker = media_marker

enum MediaKind {
	image
	audio
}

struct MediaPromptChunk {
	tokens    []int
	embedding MediaEmbedding
}

struct ImageGrid {
	width  int
	height int
}

struct MediaEmbedding {
	rows [][]f32
	grid ImageGrid
}

fn (embedding MediaEmbedding) rope_offset() int {
	if embedding.grid.width == 0 {
		return 0
	}
	return embedding.rows.len - math.max(embedding.grid.width, embedding.grid.height)
}

struct MediaPrompt {
	kind        MediaKind
	chunks      []MediaPromptChunk
	positions   []int
	text_tokens []int
	vocabulary  &Tokenizer
	rope_offset int
}

fn (model &Model) prepare_media_prompt(prompt string, inputs []MediaEmbedding, limit int, kind MediaKind, begin_label string, end_label string) !MediaPrompt {
	if inputs.len == 0 || limit <= 0 || inputs.len > limit {
		return error('provide ${kind} embeddings and a positive prompt capacity')
	}
	fragments := prompt.split(media_marker)
	if fragments.len != inputs.len + 1 {
		return error('prompt requires one <__media__> marker per ${kind} input')
	}
	begin := model.tokenizer.media_delimiter(begin_label)!
	end := model.tokenizer.media_delimiter(end_label)!
	mut chunks := []MediaPromptChunk{}
	mut positions := []int{}
	mut text_tokens := []int{}
	mut rope_offset := 0
	for i, fragment in fragments {
		mut tokens := if i == 0 { []int{} } else { [end] }
		tokens << model.tokenizer.encode_with_bos(fragment, limit - positions.len - tokens.len, i == 0)!
		if i < inputs.len {
			tokens << begin
		} else if model.tokenizer.add_eos {
			tokens << model.tokenizer.eos
		}
		if tokens.len > limit - positions.len {
			return error('${kind} prompt exceeds the ${limit}-token context')
		}
		if tokens.len > 0 {
			chunks << MediaPromptChunk{ tokens: tokens }
			positions << tokens
			text_tokens << tokens
		}
		if i < inputs.len {
			embedding := inputs[i]
			model.validate_media_rows(embedding, limit - positions.len, kind)!
			chunks << MediaPromptChunk{ embedding: embedding }
			positions << []int{len: embedding.rows.len, init: -1}
			rope_offset += embedding.rope_offset()
		}
	}
	return MediaPrompt{ kind: kind, chunks: chunks, positions: positions, text_tokens: text_tokens, vocabulary: &model.tokenizer, rope_offset: rope_offset }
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

fn (m &Model) validate_media_rows(embedding MediaEmbedding, capacity int, kind MediaKind) ! {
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

fn (mut context Context) decode_media_prompt(prompt MediaPrompt, selection []LoraSelection) ![]f32 {
	if context.closed || context.failed || context.position != 0 {
		return error('${prompt.kind} prompt decoding requires an open context at position zero')
	}
	if prompt.vocabulary != &context.model.tokenizer || prompt.positions.len > context.capacity {
		return error('${prompt.kind} prompt belongs to another model or exceeds context capacity')
	}
	loras := context.model.resolve_loras(selection)!
	activations := lora_activations(loras, prompt.positions)
	mut logits := []f32{}
	for i, chunk in prompt.chunks {
		if chunk.tokens.len > 0 {
			output := context.decode_tokens(chunk.tokens, [], activations)!
			logits = output[0].logits
		} else if prompt.kind == .image {
			context.backend.activate_loras(activations, context.position)
			logits = context.decode_image_rows(chunk.embedding, i + 1 == prompt.chunks.len)!
		} else {
			logits = context.decode_audio_rows(chunk.embedding.rows, i + 1 == prompt.chunks.len,
				activations)!
		}
	}
	return logits
}
