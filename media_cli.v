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

fn prepare_cli_embedding_prompt(mut model engine.Model, text string, mmproj string, files []MediaFile, context int, video_options CliVideoOptions, audio_options CliAudioOptions) !engine.MediaPrompt {
	if model.architecture() != 'gemma-embedding2' {
		return error('multimodal embeddings require an EmbeddingGemma 2 model')
	}
	prompt := prompt_with_media_markers(text, files.len)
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
