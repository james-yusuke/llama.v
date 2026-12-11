module engine

fn test_gemma3_image_resize_preserves_aspect_ratio_and_uses_black_padding() ! {
	image := RgbImage{ width: 2, height: 1, pixels: [u8(255), 0, 0, 0, 0, 255] }
	resized := resize_gemma3_image(image, 4)!
	row := [u8(255), 0, 0, 191, 0, 64, 64, 0, 191, 0, 0, 255]
	assert resized[..12] == []u8{len: 12}
	assert resized[12..24] == row
	assert resized[24..36] == row
	assert resized[36..] == []u8{len: 12}
}

fn test_gemma3_image_resize_rejects_an_incomplete_rgb_buffer() {
	image := RgbImage{ width: 1, height: 1, pixels: [u8(0), 1] }
	if _ := resize_gemma3_image(image, 2) {
		assert false, 'accepted an incomplete RGB pixel'
	}
}

fn test_qwen3vl_image_resize_respects_patch_alignment_and_pixel_bounds() {
	assert qwen3vl_image_size(32, 32, 32, 8192, 4194304) == ImageGrid{ width: 96, height: 96 }
	assert qwen3vl_image_size(192, 128, 32, 8192, 4194304) == ImageGrid{ width: 192, height: 128 }
	assert qwen3vl_image_size(144, 80, 32, 8192, 4194304) == ImageGrid{ width: 128, height: 64 }
	assert qwen3vl_image_size(8192, 4096, 32, 8192, 4194304) == ImageGrid{ width: 2880, height: 1440 }
}

fn test_gemma4_vision_size_aligns_patches_to_the_pooling_grid() {
	assert gemma4_vision_image_size(32, 32, 48) == ImageGrid{ width: 432, height: 432 }
	assert gemma4_vision_image_size(53, 31, 48) == ImageGrid{ width: 528, height: 336 }
	assert gemma4_vision_image_size(503, 431, 48) == ImageGrid{ width: 480, height: 432 }
	assert gemma4_vision_image_size(8192, 4096, 48) == ImageGrid{ width: 2256, height: 1104 }
}
