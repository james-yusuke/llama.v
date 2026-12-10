module engine

import math

const max_image_pixels = u64(32) * 1024 * 1024
const image_resize_precision = 22

// RgbImage stores interleaved RGB pixels, ordered left to right and top to bottom.
pub struct RgbImage {
pub:
	width  int
	height int
	pixels []u8
}

fn image_pixel_count(width int, height int) !int {
	if width < 1 || height < 1 || u64(width) > max_image_pixels / u64(height) {
		return error('image dimensions are empty or exceed the RGB pixel budget')
	}
	return width * height
}

struct ImageResampleWeights {
	first   int
	weights []int
}

fn image_bilinear_weights(input int, output int) []ImageResampleWeights {
	mut result := []ImageResampleWeights{cap: output}
	scale := f64(input) / output
	support := math.max(1.0, scale)
	for i in 0 .. output {
		center := (i + 0.5) * scale
		begin := math.max(0, int(center - support + 0.5))
		end := math.min(input, int(center + support + 0.5))
		mut weights := []f64{cap: end - begin}
		mut total := f64(0)
		for p in begin .. end {
			weight := math.max(0.0, 1.0 - math.abs((p - center + 0.5) / support))
			weights << weight
			total += weight
		}
		result << ImageResampleWeights{
			first:   begin
			weights: weights.map(int(it / total * (1 << image_resize_precision) + 0.5))
		}
	}
	return result
}

// Gemma 3 uses the pinned aspect-preserving, black-padded bilinear resize.
fn resize_gemma3_image(image RgbImage, side int) ![]u8 {
	pixels := image_pixel_count(image.width, image.height)!
	if image.pixels.len != 3 * pixels {
		return error('RGB buffer length does not match the image dimensions')
	}
	if image.width == side && image.height == side {
		return image.pixels
	}
	scale := math.min(f32(side) / f32(image.width), f32(side) / f32(image.height))
	width := math.min(side, int(math.ceil(f32(image.width) * scale)))
	height := math.min(side, int(math.ceil(f32(image.height) * scale)))
	x_weights := image_bilinear_weights(image.width, width)
	y_weights := image_bilinear_weights(image.height, height)
	x_offset := (side - width) / 2
	y_offset := (side - height) / 2
	mut output := []u8{len: 3 * side * side}
	// Apply each horizontal filter only to source rows needed by its vertical
	// neighbor. This also keeps the intermediate allocation bounded for very
	// tall input images that are enlarged horizontally.
	for y, yw in y_weights {
		mut sums := []int{len: 3 * width, init: 1 << (image_resize_precision - 1)}
		for source_row, y_weight in yw.weights {
			row_start := (yw.first + source_row) * image.width * 3
			for x, xw in x_weights {
				for channel in 0 .. 3 {
					mut horizontal := 1 << (image_resize_precision - 1)
					for source_col, weight in xw.weights {
						pixel := row_start + (xw.first + source_col) * 3 + channel
						horizontal += int(image.pixels[pixel]) * weight
					}
					sums[3 * x + channel] += math.min(255, horizontal >> image_resize_precision) * y_weight
				}
			}
		}
		start := ((y + y_offset) * side + x_offset) * 3
		for x, sum in sums {
			output[start + x] = u8(math.min(255, sum >> image_resize_precision))
		}
	}
	return output
}
