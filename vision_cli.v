module main

import engine
import os
import stbi

fn load_cli_image(path string) !engine.RgbImage {
	if os.file_size(path) > 64 * 1024 * 1024 {
		return error('encoded image exceeds the 64 MiB input budget')
	}
	bytes := os.read_bytes(path)!
	if bytes.len > 64 * 1024 * 1024 {
		return error('encoded image exceeds the 64 MiB input budget')
	}
	info := stbi.info_from_memory(bytes.data, bytes.len)!
	if info.width <= 0 || info.height <= 0 || u64(info.width) * u64(info.height) > 32 * 1024 * 1024 {
		return error('image exceeds the RGB pixel budget')
	}
	image := stbi.load_from_memory(bytes.data, bytes.len, desired_channels: 3)!
	defer { image.free() }
	pixels := unsafe { image.data.vbytes(image.width * image.height * 3) }.clone()
	return engine.RgbImage{ width: image.width, height: image.height, pixels: pixels }
}

fn prepare_cli_image_prompt(mut model engine.Model, text string, mmproj string, paths []string, context int) !engine.ImagePrompt {
	prompt := prompt_with_media_markers(text, paths.len)
	if prompt.count(engine.image_marker) != paths.len {
		return error('image prompt requires one <__media__> marker per image')
	}
	images := project_cli_images(mut model, mmproj, paths, context)!
	return model.prepare_image_prompt(prompt, images, context)
}

fn project_cli_images(mut model engine.Model, mmproj string, paths []string, max_rows int) ![]engine.ImageEmbedding {
	if paths.len == 0 {
		return []engine.ImageEmbedding{}
	}
	mut projector := model.open_image_projector(mmproj)!
	defer { projector.close() }
	mut images := []engine.ImageEmbedding{cap: paths.len}
	mut remaining := max_rows
	for path in paths {
		projected := project_cli_image(mut projector, path, remaining)!
		remaining -= projected.row_count()
		images << projected
	}
	return images
}

fn project_cli_image(mut projector engine.VisionProjector, path string, remaining int) !engine.ImageEmbedding {
	if remaining < 1 {
		return error('images exceed remaining context positions')
	}
	image := load_cli_image(path) or { return error('image ${path}: ${err}') }
	projected := projector.encode(image)!
	if projected.row_count() > remaining {
		return error('images exceed remaining context positions')
	}
	return projected
}
