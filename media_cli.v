module main

import engine

enum MediaFileKind {
	image
	audio
	video
}

struct MediaFile {
	kind MediaFileKind
	path string
}

fn prompt_with_media_markers(text string, count int) string {
	return if text.contains(engine.media_marker) {
		text
	} else {
		engine.media_marker.repeat(count) + text
	}
}

fn gemma4_media_prompt_text(text string, count int) string {
	if text.starts_with('<|turn>') || text.starts_with('<bos>') {
		return text
	}
	content := prompt_with_media_markers(text, count)
	return '<|turn>user\n${content}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>'
}

fn (opts &Options) validate_media_model(arch string) ! {
	if opts.embedding || arch == 'gemma4' {
		return
	}
	if opts.audio_stream {
		return error('--audio-stream requires Gemma 4 generation or EmbeddingGemma 2 embeddings')
	}
	if opts.media.any(it.kind == .video) {
		return error('--video requires Gemma 4 generation or EmbeddingGemma 2 embeddings')
	}
	if opts.media.any(it.kind == .image) && opts.media.any(it.kind == .audio) {
		return error('combined images and audio require Gemma 4 generation or EmbeddingGemma 2 embeddings')
	}
}

fn prepare_cli_embedding_prompt(mut model engine.Model, text string, mmproj string, files []MediaFile, context int, video_options CliVideoOptions, audio_options CliAudioOptions) !engine.MediaPrompt {
	if model.architecture() != 'gemma-embedding2' {
		return error('multimodal embeddings require an EmbeddingGemma 2 model')
	}
	prompt := prompt_with_media_markers(text, files.len)
	return prepare_cli_media_prompt(mut model, prompt, mmproj, files, context, video_options,
		audio_options)
}

fn prepare_cli_media_prompt(mut model engine.Model, prompt string, mmproj string, files []MediaFile, context int, video_options CliVideoOptions, audio_options CliAudioOptions) !engine.MediaPrompt {
	if prompt.count(engine.media_marker) != files.len {
		return error('media prompt requires one <__media__> marker per --image, --audio or --video input')
	}
	inputs := project_cli_media(mut model, mmproj, files, context, video_options, audio_options)!
	return model.prepare_media_prompt(prompt, inputs, context)
}

fn project_cli_media(mut model engine.Model, mmproj string, files []MediaFile, context int, video_options CliVideoOptions, audio_options CliAudioOptions) ![]engine.MediaInput {
	audio_paths := files.filter(it.kind == .audio).map(it.path)
	// Release each projector before loading the next so their weight budgets do not overlap.
	visual := project_cli_visual_media(mut model, mmproj, files.filter(it.kind != .audio),
		context, video_options)!
	mut remaining := context
	for input in visual {
		remaining -= input.row_count()
	}
	audio := project_cli_audio(mut model, mmproj, audio_paths, remaining, audio_options)!

	mut inputs := []engine.MediaInput{cap: files.len}
	mut visual_index := 0
	mut audio_index := 0
	for file in files {
		if file.kind == .audio {
			inputs << engine.MediaInput(audio[audio_index])
			audio_index++
		} else {
			inputs << visual[visual_index]
			visual_index++
		}
	}
	return inputs
}

fn project_cli_visual_media(mut model engine.Model, mmproj string, files []MediaFile, context int, options CliVideoOptions) ![]engine.MediaInput {
	if files.len == 0 {
		return []engine.MediaInput{}
	}
	mut projector := model.open_image_projector(mmproj)!
	defer { projector.close() }
	mut inputs := []engine.MediaInput{cap: files.len}
	mut remaining := context
	for file in files {
		input := if file.kind == .video {
			engine.MediaInput(project_cli_video(mut projector, file.path, remaining, options)!)
		} else {
			engine.MediaInput(project_cli_image(mut projector, file.path, remaining)!)
		}
		remaining -= input.row_count()
		inputs << input
	}
	return inputs
}
