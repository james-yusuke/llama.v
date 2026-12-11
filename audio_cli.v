module main

import engine
import os

const encoded_audio_limit = 64 * 1024 * 1024

fn audio_prompt_text(text string, count int) string {
	if text.contains(engine.media_marker) || text.starts_with('<|im_start|>') {
		return text
	}
	markers := engine.media_marker.repeat(count)
	return '<|im_start|>system\n${text}<|im_end|>\n<|im_start|>user\n${markers}<|im_end|>\n<|im_start|>assistant\n'
}

fn load_cli_audio(path string) ![]f32 {
	if os.file_size(path) > encoded_audio_limit {
		return error('encoded audio exceeds the 64 MiB input budget')
	}
	bytes := os.read_bytes(path)!
	if bytes.len > encoded_audio_limit {
		return error('encoded audio exceeds the 64 MiB input budget')
	}
	return engine.decode_audio(bytes, max_samples: encoded_audio_limit / sizeof(i16))
}

fn prepare_cli_audio_prompt(mut model engine.Model, text string, mmproj string, paths []string, context int) !engine.AudioPrompt {
	if text.count(engine.media_marker) != paths.len {
		return error('audio prompt requires one <__media__> marker per file')
	}
	audio := project_cli_audio(mut model, mmproj, paths, context)!
	return model.prepare_audio_prompt(text, audio, context)
}

fn project_cli_audio(mut model engine.Model, mmproj string, paths []string, max_rows int) ![]engine.AudioEmbedding {
	if paths.len == 0 {
		return []engine.AudioEmbedding{}
	}
	mut projector := model.open_audio_projector(mmproj)!
	defer { projector.close() }
	mut inputs := []engine.AudioEmbedding{cap: paths.len}
	mut remaining := max_rows
	for path in paths {
		pcm := load_cli_audio(path) or { return error('audio ${path}: ${err}') }
		audio := projector.encode(pcm, remaining)!
		remaining -= audio.row_count()
		inputs << audio
	}
	return inputs
}
