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
