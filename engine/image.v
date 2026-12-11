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

fn image_resample_weights(input int, output int, radius int) []ImageResampleWeights {
	mut result := []ImageResampleWeights{cap: output}
	scale := f64(input) / output
	filter_scale := math.max(1.0, scale)
	support := f64(radius) * filter_scale
	for i in 0 .. output {
		center := (i + 0.5) * scale
		begin := math.max(0, int(center - support + 0.5))
		end := math.min(input, int(center + support + 0.5))
		mut weights := []f64{cap: end - begin}
		mut total := f64(0)
		for p in begin .. end {
			distance := math.abs((p - center + 0.5) / filter_scale)
			weight := if radius == 1 {
				math.max(0.0, 1.0 - distance)
			} else {
				image_bicubic_weight(distance)
			}
			weights << weight
			total += weight
		}
		result << ImageResampleWeights{
			first:   begin
			weights: weights.map(int(math.round(it / total * (1 << image_resize_precision))))
		}
	}
	return result
}

fn image_bicubic_weight(distance f64) f64 {
	if distance < 1 {
		return ((1.5 * distance - 2.5) * distance) * distance + 1
	}
	if distance < 2 {
		return (((distance - 5) * distance + 8) * distance - 4) * -0.5
	}
	return 0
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
	return resample_image(image, ImageGrid{ width: width, height: height },
		ImageGrid{ width: side, height: side }, 1)
}

fn resample_image(image RgbImage, resized ImageGrid, canvas ImageGrid, radius int) []u8 {
	if image.width == canvas.width && image.height == canvas.height
		&& resized == canvas {
		return image.pixels
	}
	x_weights := image_resample_weights(image.width, resized.width, radius)
	y_weights := image_resample_weights(image.height, resized.height, radius)
	x_offset := (canvas.width - resized.width) / 2
	y_offset := (canvas.height - resized.height) / 2
	mut output := []u8{len: 3 * canvas.width * canvas.height}
	// Apply each horizontal filter only to source rows needed by its vertical
	// neighbor. This also keeps the intermediate allocation bounded for very
	// tall input images that are enlarged horizontally.
	for y, yw in y_weights {
		mut sums := []int{len: 3 * resized.width, init: 1 << (image_resize_precision - 1)}
		for source_row, y_weight in yw.weights {
			row_start := (yw.first + source_row) * image.width * 3
			for x, xw in x_weights {
				for channel in 0 .. 3 {
					mut horizontal := 1 << (image_resize_precision - 1)
					for source_col, weight in xw.weights {
						pixel := row_start + (xw.first + source_col) * 3 + channel
						horizontal += int(image.pixels[pixel]) * weight
					}
					sums[3 * x + channel] += math.min(255, math.max(0, horizontal >> image_resize_precision)) * y_weight
				}
			}
		}
		start := ((y + y_offset) * canvas.width + x_offset) * 3
		for x, sum in sums {
			output[start + x] = u8(math.min(255, math.max(0, sum >> image_resize_precision)))
		}
	}
	return output
}
