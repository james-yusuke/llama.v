module main

import engine

enum MediaFileKind {
	image
	audio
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

fn prepare_cli_embedding_prompt(mut model engine.Model, text string, mmproj string, files []MediaFile, context int) !engine.MediaPrompt {
	if model.architecture() != 'gemma-embedding2' {
		return error('multimodal embeddings require an EmbeddingGemma 2 model')
	}
	prompt := prompt_with_media_markers(text, files.len)
	if prompt.count(engine.media_marker) != files.len {
		return error('media prompt requires one <__media__> marker per --image or --audio input')
	}
	inputs := project_cli_media(mut model, mmproj, files, context)!
	return model.prepare_media_prompt(prompt, inputs, context)
}

fn project_cli_media(mut model engine.Model, mmproj string, files []MediaFile, context int) ![]engine.MediaInput {
	image_paths := files.filter(it.kind == .image).map(it.path)
	audio_paths := files.filter(it.kind == .audio).map(it.path)
	// Release each projector before loading the next so their weight budgets do not overlap.
	images := project_cli_images(mut model, mmproj, image_paths, context)!
	mut remaining := context
	for image in images {
		remaining -= image.row_count()
	}
	audio := project_cli_audio(mut model, mmproj, audio_paths, remaining)!

	mut inputs := []engine.MediaInput{cap: files.len}
	mut image_index := 0
	mut audio_index := 0
	for file in files {
		match file.kind {
			.image {
				inputs << engine.MediaInput(images[image_index])
				image_index++
			}
			.audio {
				inputs << engine.MediaInput(audio[audio_index])
				audio_index++
			}
		}
	}
	return inputs
}
