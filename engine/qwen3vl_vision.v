module engine

import math

struct Qwen3VLVision {
	config     VisionConfig
	patches    []&WeightMatrix
	patch_bias []f32
	positions  &WeightMatrix
	layers     []EncoderLayer
	deepstack  map[int]DeepStackProjection
	post_norm  EncoderNorm
	output     GeluFfn
	min_pixels int
	max_pixels int
}

struct DeepStackProjection {
	norm EncoderNorm
	ffn  GeluFfn
}

fn read_qwen3vl_vision_config(g &Gguf) !VisionConfig {
	if g.value[string]('general.architecture')! != 'clip'
		|| !g.optional[bool]('clip.has_vision_encoder', false)!
		|| g.optional[bool]('clip.has_audio_encoder', false)!
		|| !g.optional[bool]('clip.use_gelu', false)!
		|| g.optional[bool]('clip.use_silu', false)! {
		return error('expected a Qwen3VL vision projector GGUF')
	}
	patch := g.value[u32]('clip.vision.patch_size')!
	dim := g.value[u32]('clip.vision.embedding_length')!
	heads := g.value[u32]('clip.vision.attention.head_count')!
	ffn := g.value[u32]('clip.vision.feed_forward_length')!
	layers := g.value[u32]('clip.vision.block_count')!
	output := g.value[u32]('clip.vision.projection_dim')!
	epsilon := g.value[f32]('clip.vision.attention.layer_norm_epsilon')!
	if g.optional[u32]('clip.vision.spatial_merge_size', 2)! != 2
		|| patch == 0 || patch > 64 || dim == 0 || dim > 8192 || heads == 0
		|| dim % heads != 0 || (dim / heads) % 4 != 0 || ffn == 0 || ffn > 32768
		|| layers == 0 || layers > 128 || output == 0 || output > 8192 || epsilon <= 0
		|| math.is_nan(epsilon) || math.is_inf(epsilon, 0) {
		return error('invalid Qwen3VL vision projector dimensions')
	}
	info := g.tensors['v.position_embd.weight'] or { return error('missing Qwen3VL position table') }
	if info.shape.len != 2 || info.shape[0] != int(dim) || info.kind != .fp32 {
		return error('invalid Qwen3VL position table')
	}
	grid := int(math.sqrt(info.shape[1]))
	if grid == 0 || grid > 4096 || grid * grid != info.shape[1] {
		return error('Qwen3VL learned position table must contain a square grid')
	}
	means, deviation := read_image_normalization(g)!
	return VisionConfig{
		patch:      int(patch)
		grid:       grid
		merge:      2
		dim:        int(dim)
		heads:      int(heads)
		ffn:        int(ffn)
		layers:     int(layers)
		output:     int(output)
		epsilon:    epsilon
		image_mean: means
		image_std:  deviation
	}
}

fn load_qwen3vl_vision(g &Gguf) !Qwen3VLVision {
	c := read_qwen3vl_vision_config(g)!
	patch_area := (c.patch * c.merge) * (c.patch * c.merge)
	min_pixels := g.optional[u32]('clip.vision.image_min_pixels', u32(8 * patch_area))!
	max_pixels := g.optional[u32]('clip.vision.image_max_pixels', u32(4096 * patch_area))!
	if min_pixels == 0 || max_pixels < min_pixels || max_pixels > max_image_pixels {
		return error('invalid Qwen3VL image pixel bounds')
	}
	flags := g.optional[[]bool]('clip.vision.is_deepstack_layers', [])!
	if flags.len != 0 && flags.len != c.layers {
		return error('invalid Qwen3VL DeepStack layer count')
	}
	mut patches := []&WeightMatrix{cap: 2}
	for name in ['v.patch_embd.weight', 'v.patch_embd.weight.1'] {
		info := g.tensor_info(name, [c.patch, c.patch, 3, c.dim])!
		if info.kind.is_quantized() {
			return error('Qwen3VL patch convolution requires floating-point weights')
		}
		patches << load_matrix(info, 0, info.size, c.dim, c.patch * c.patch * 3)!
	}
	patch_bias := g.vector('v.patch_embd.bias', c.dim)!
	positions := g.matrix('v.position_embd.weight', c.grid * c.grid, c.dim)!
	post_norm := load_encoder_norm(g, 'v.post_ln', c.dim)!
	merged := 4 * c.dim
	output := load_qwen3vl_merger(g, 'mm.0', 'mm.2', merged, c.output)!
	mut layers := []EncoderLayer{cap: c.layers}
	mut deepstack := map[int]DeepStackProjection{}
	for i in 0 .. c.layers {
		layers << load_encoder_layer(g, 'v.blk.${i}.', c.dim, c.ffn, fused_qkv: true)!
		if i < flags.len && flags[i] {
			name := 'v.deepstack.${i}'
			deepstack[i] = DeepStackProjection{
				norm: load_encoder_norm(g, name + '.norm', merged)!
				ffn:  load_qwen3vl_merger(g, name + '.fc1', name + '.fc2', merged, c.output)!
			}
		}
	}
	if g.tensors.len != 10 + 12 * c.layers + 6 * deepstack.len {
		return error('unsupported tensors in the Qwen3VL vision projector')
	}
	return Qwen3VLVision{
		config:     c
		patches:    patches
		patch_bias: patch_bias
		positions:  positions
		layers:     layers
		deepstack:  deepstack
		post_norm:  post_norm
		output:     output
		min_pixels: int(min_pixels)
		max_pixels: int(max_pixels)
	}
}

fn load_qwen3vl_merger(g &Gguf, up string, down string, merged int, output int) !GeluFfn {
	return GeluFfn{
		up:        g.matrix(up + '.weight', merged, merged)!
		up_bias:   g.vector(up + '.bias', merged)!
		down:      g.matrix(down + '.weight', output, merged)!
		down_bias: g.vector(down + '.bias', output)!
	}
}

fn qwen3vl_image_size(width int, height int, factor int, min_pixels int, max_pixels int) ImageGrid {
	area := f64(width) * height
	mut w := math.round_to_even(f64(width) / factor)
	mut h := math.round_to_even(f64(height) / factor)
	aligned_area := w * h * factor * factor
	if aligned_area > max_pixels {
		scale := math.sqrt(area / f64(max_pixels))
		w = math.floor(f64(width) / scale / factor)
		h = math.floor(f64(height) / scale / factor)
	} else if aligned_area < min_pixels {
		scale := math.sqrt(f64(min_pixels) / area)
		w = math.ceil(f64(width) * scale / factor)
		h = math.ceil(f64(height) * scale / factor)
	}
	return ImageGrid{ width: math.max(1, int(w)) * factor, height: math.max(1, int(h)) * factor }
}

fn (projector &Qwen3VLVision) encode(image RgbImage, mut backend ProjectorHandle) !ImageEmbedding {
	pixels := image_pixel_count(image.width, image.height)!
	if image.pixels.len != 3 * pixels {
		return error('RGB buffer length does not match the image dimensions')
	}
	c := projector.config
	size := qwen3vl_image_size(image.width, image.height, c.patch * 2, projector.min_pixels,
		projector.max_pixels)
	if image_pixel_count(size.width, size.height)! > projector.max_pixels {
		return error('resized image exceeds the Qwen3VL projector pixel budget')
	}
	rgb := resample_image(image, size, size, 2)
	grid := ImageGrid{ width: size.width / (2 * c.patch), height: size.height / (2 * c.patch) }
	mut hidden := [][]f32{cap: 4 * grid.width * grid.height}
	mut rotary := []EncoderRotary{cap: hidden.cap}
	for block_y in 0 .. grid.height {
		for block_x in 0 .. grid.width {
			for dy in 0 .. 2 {
				for dx in 0 .. 2 {
					x, y := block_x * 2 + dx, block_y * 2 + dy
					mut row := projector.embed_patch(rgb, size.width, x, y, mut backend)!
					add_bias(mut row, projector.position_at(x, y, grid.width * 2, grid.height * 2))
					hidden << row
					rotary << qwen3vl_patch_rotary(c.dim / c.heads, x, y)
				}
			}
		}
	}
	mut residuals := [][]f32{len: grid.width * grid.height}
	for i, layer in projector.layers {
		layer.encode(mut hidden, c.dim, c.heads, c.epsilon, rotary, mut backend)!
		if projection := projector.deepstack[i] {
			for j in 0 .. residuals.len {
				features := projector.merge_patches(hidden, j)
				residuals[j] << projection.ffn.project(projection.norm.apply(features, c.epsilon),
					mut backend)!
			}
		}
	}
	for i, row in hidden {
		hidden[i] = projector.post_norm.apply(row, c.epsilon)
	}
	mut rows := [][]f32{cap: residuals.len}
	for j, residual in residuals {
		mut output := projector.output.project(projector.merge_patches(hidden, j), mut backend)!
		output << residual
		rows << output
	}
	return ImageEmbedding{ rows: rows, grid: grid }
}

fn (projector &Qwen3VLVision) embed_patch(rgb []u8, width int, x int, y int, mut backend ProjectorHandle) ![]f32 {
	// Still images supply the same RGB patch to both temporal kernels.
	first, second := projector.patches[0], projector.patches[1]
	input := vision_patch(rgb, projector.config, width, x, y, first.kind != .bf16)
	other_input := if (second.kind == .bf16) == (first.kind == .bf16) {
		input
	} else {
		vision_patch(rgb, projector.config, width, x, y, second.kind != .bf16)
	}
	mut row := backend.project(first, input)!
	add_bias(mut row, backend.project(second, other_input)!)
	add_bias(mut row, projector.patch_bias)
	return row
}

fn (projector &Qwen3VLVision) merge_patches(rows [][]f32, cell int) []f32 {
	mut merged := []f32{cap: 4 * projector.config.dim}
	for i in 0 .. 4 {
		merged << rows[cell * 4 + i]
	}
	return merged
}

fn (projector &Qwen3VLVision) position_at(x int, y int, width int, height int) []f32 {
	side := projector.config.grid
	if side == 1 || (width == side && height == side) {
		return projector.positions.row(if side == 1 { 0 } else { y * side + x })
	}
	sx := f32(x) / (f32(width - 1) / f32(side - 1))
	sy := f32(y) / (f32(height - 1) / f32(side - 1))
	x0, y0 := int(sx), int(sy)
	x1, y1 := math.min(x0 + 1, side - 1), math.min(y0 + 1, side - 1)
	dx, dy := sx - f32(x0), sy - f32(y0)
	a := projector.positions.row(y0 * side + x0)
	b := projector.positions.row(y0 * side + x1)
	c := projector.positions.row(y1 * side + x0)
	d := projector.positions.row(y1 * side + x1)
	mut position := []f32{len: a.len}
	for i in 0 .. position.len {
		position[i] = a[i] * (1 - dx) * (1 - dy) + b[i] * dx * (1 - dy) + c[i] * (1 - dx) * dy +
			d[i] * dx * dy
	}
	return position
}

fn qwen3vl_patch_rotary(head int, x int, y int) EncoderRotary {
	half := head / 2
	quarter := head / 4
	mut cosine := []f32{len: half}
	mut sine := []f32{len: half}
	step := math.powf(10000, -2.0 / f32(half))
	// The pinned vision RoPE resets the frequency sequence on each spatial axis.
	mut angles := [f32(y), f32(x)]!
	for i in 0 .. quarter {
		cosine[i] = math.cosf(angles[0])
		sine[i] = math.sinf(angles[0])
		cosine[quarter + i] = math.cosf(angles[1])
		sine[quarter + i] = math.sinf(angles[1])
		angles[0] *= step
		angles[1] *= step
	}
	return EncoderRotary{ cosine: cosine, sine: sine }
}
