module engine

import math
import vsl.float.float32

struct Gemma4Vision {
	config      VisionConfig
	patch       &WeightMatrix
	x_positions &WeightMatrix
	y_positions &WeightMatrix
	layers      []Gemma4VisionLayer
	std_bias    []f32
	std_scale   []f32
	output      Gemma4VisionProjection
}

struct Gemma4VisionLayer {
	attn_norm []f32
	q         Gemma4VisionProjection
	k         Gemma4VisionProjection
	v         Gemma4VisionProjection
	q_norm    []f32
	k_norm    []f32
	out       Gemma4VisionProjection
	attn_post []f32
	ffn_norm  []f32
	gate      Gemma4VisionProjection
	up        Gemma4VisionProjection
	down      Gemma4VisionProjection
	ffn_post  []f32
	out_scale []f32
}

struct Gemma4VisionProjection {
	weight     &WeightMatrix
	bias       []f32
	input_min  f32
	input_max  f32
	output_min f32
	output_max f32
}

fn optional_vision_scalar(g &Gguf, name string, fallback f32) !f32 {
	return if name in g.tensors { g.vector(name, 1)![0] } else { fallback }
}

fn load_gemma4_vision_projection(g &Gguf, name string, rows int, columns int, mut loaded []string) !Gemma4VisionProjection {
	for suffix in ['weight', 'bias', 'input_min', 'input_max', 'output_min', 'output_max'] {
		key := '${name}.${suffix}'
		if key in g.tensors {
			loaded << key
		}
	}
	limits := Gemma4VisionProjection{
		weight:     g.matrix(name + '.weight', rows, columns)!
		bias:       if name + '.bias' in g.tensors {
			g.vector(name + '.bias', rows)!
		} else {
			[]f32{}
		}
		input_min:  optional_vision_scalar(g, name + '.input_min', f32(math.inf(-1)))!
		input_max:  optional_vision_scalar(g, name + '.input_max', f32(math.inf(1)))!
		output_min: optional_vision_scalar(g, name + '.output_min', f32(math.inf(-1)))!
		output_max: optional_vision_scalar(g, name + '.output_max', f32(math.inf(1)))!
	}
	if !(limits.input_min <= limits.input_max && limits.output_min <= limits.output_max) {
		return error('invalid Gemma 4 vision clipping limits for ${name}')
	}
	return limits
}

fn (projection Gemma4VisionProjection) project(row []f32, mut backend ProjectorHandle) ![]f32 {
	input := if math.is_inf(projection.input_min, -1) && math.is_inf(projection.input_max, 1) {
		row
	} else {
		row.map(math.min(projection.input_max, math.max(projection.input_min, it)))
	}
	mut output := backend.project(projection.weight, input)!
	if !math.is_inf(projection.output_min, -1) || !math.is_inf(projection.output_max, 1) {
		for i, value in output {
			output[i] = math.min(projection.output_max, math.max(projection.output_min, value))
		}
	}
	add_bias(mut output, projection.bias)
	return output
}

fn read_gemma4_vision_config(g &Gguf) !VisionConfig {
	if g.value[string]('general.architecture')! != 'clip'
		|| !g.optional[bool]('clip.has_vision_encoder', false)! {
		return error('expected a Gemma 4 vision projector GGUF')
	}
	patch := g.value[u32]('clip.vision.patch_size')!
	dim := g.value[u32]('clip.vision.embedding_length')!
	heads := g.value[u32]('clip.vision.attention.head_count')!
	ffn := g.value[u32]('clip.vision.feed_forward_length')!
	layers := g.value[u32]('clip.vision.block_count')!
	output := g.value[u32]('clip.vision.projection_dim')!
	merge := g.optional[u32]('clip.vision.projector.scale_factor', 3)!
	epsilon := g.value[f32]('clip.vision.attention.layer_norm_epsilon')!
	if patch == 0 || patch > 256 || merge == 0 || u64(patch) * merge > 256
		|| heads == 0 || dim == 0 || dim > 8192 || dim % heads != 0 || dim / heads % 4 != 0
		|| g.optional[u32]('clip.vision.attention.head_count_kv', heads)! != heads
		|| ffn == 0 || ffn > 32768 || layers == 0 || layers > 128 || output == 0 || output > 8192
		|| epsilon <= 0 || math.is_nan(epsilon) || math.is_inf(epsilon, 0) {
		return error('invalid or unsupported Gemma 4 vision projector dimensions')
	}
	means, stdev := read_image_normalization(g)!
	return VisionConfig{
		patch:      int(patch)
		merge:      int(merge)
		dim:        int(dim)
		heads:      int(heads)
		ffn:        int(ffn)
		layers:     int(layers)
		output:     int(output)
		epsilon:    epsilon
		image_mean: means
		image_std:  stdev
	}
}

fn load_gemma4_vision(g &Gguf) !Gemma4Vision {
	c := read_gemma4_vision_config(g)!
	patch := g.tensor_info('v.patch_embd.weight', [c.patch, c.patch, 3, c.dim])!
	if patch.kind !in [.fp32, .fp16, .bf16] {
		return error('Gemma 4 vision patch convolution requires floating-point weights')
	}
	patch_matrix := load_matrix(patch, 0, patch.size, c.dim, c.patch * c.patch * 3)!
	position_name := 'v.position_embd.weight'
	table := g.tensors[position_name] or { return error('missing tensor ${position_name}') }
	if table.shape.len != 3 || table.shape[0] != c.dim || table.shape[2] != 2 {
		return error('invalid Gemma 4 vision position tables')
	}
	rows := table.shape[1]
	x_positions := load_matrix(table, 0, table.size / 2, rows, c.dim)!
	y_positions := load_matrix(table, table.size / 2, table.size / 2, rows, c.dim)!
	mut loaded := ['v.patch_embd.weight', position_name]
	mut layers := []Gemma4VisionLayer{cap: c.layers}
	for index in 0 .. c.layers {
		prefix := 'v.blk.${index}.'
		for suffix in ['ln1.weight', 'ln2.weight', 'attn_q_norm.weight', 'attn_k_norm.weight',
			'attn_post_norm.weight', 'ffn_post_norm.weight', 'out_scale.weight'] {
			if prefix + suffix in g.tensors {
				loaded << prefix + suffix
			}
		}
		head_width := c.dim / c.heads
		out_scale := if prefix + 'out_scale.weight' in g.tensors {
			g.vector(prefix + 'out_scale.weight', 1)!
		} else {
			[]f32{}
		}
		layers << Gemma4VisionLayer{
			attn_norm: g.vector(prefix + 'ln1.weight', c.dim)!
			q:         load_gemma4_vision_projection(g, prefix + 'attn_q', c.dim, c.dim, mut loaded)!
			k:         load_gemma4_vision_projection(g, prefix + 'attn_k', c.dim, c.dim, mut loaded)!
			v:         load_gemma4_vision_projection(g, prefix + 'attn_v', c.dim, c.dim, mut loaded)!
			q_norm:    g.vector(prefix + 'attn_q_norm.weight', head_width)!
			k_norm:    g.vector(prefix + 'attn_k_norm.weight', head_width)!
			out:       load_gemma4_vision_projection(g, prefix + 'attn_out', c.dim, c.dim, mut loaded)!
			attn_post: g.vector(prefix + 'attn_post_norm.weight', c.dim)!
			ffn_norm:  g.vector(prefix + 'ln2.weight', c.dim)!
			gate:      load_gemma4_vision_projection(g, prefix + 'ffn_gate', c.ffn, c.dim, mut loaded)!
			up:        load_gemma4_vision_projection(g, prefix + 'ffn_up', c.ffn, c.dim, mut loaded)!
			down:      load_gemma4_vision_projection(g, prefix + 'ffn_down', c.dim, c.ffn, mut loaded)!
			ffn_post:  g.vector(prefix + 'ffn_post_norm.weight', c.dim)!
			out_scale: out_scale
		}
	}
	output := load_gemma4_vision_projection(g, 'mm.input_projection', c.output, c.dim, mut loaded)!
	mut std_bias := []f32{}
	mut std_scale := []f32{}
	if 'v.std_bias' in g.tensors && 'v.std_scale' in g.tensors {
		std_bias = g.vector('v.std_bias', c.dim)!
		std_scale = g.vector('v.std_scale', c.dim)!
		loaded << ['v.std_bias', 'v.std_scale']
	}
	if g.tensors.len != loaded.len {
		return error('unsupported tensors in the Gemma 4 vision projector')
	}
	return Gemma4Vision{
		config:      c
		patch:       patch_matrix
		x_positions: x_positions
		y_positions: y_positions
		layers:      layers
		std_bias:    std_bias
		std_scale:   std_scale
		output:      output
	}
}

fn gemma4_vision_image_size(width int, height int, factor int) ImageGrid {
	area := f32(width) * f32(height)
	min_pixels := f32(70 * factor * factor)
	max_pixels := f32(1120 * factor * factor)
	mut w := math.max(1, int(math.round(f32(width) / f32(factor))))
	mut h := math.max(1, int(math.round(f32(height) / f32(factor))))
	aligned_area := f32(w) * f32(h) * f32(factor * factor)
	if aligned_area > max_pixels {
		beta := math.sqrtf(area / max_pixels)
		w = math.max(1, int(math.floor(f32(width) / beta / f32(factor))))
		h = math.max(1, int(math.floor(f32(height) / beta / f32(factor))))
	} else if aligned_area < min_pixels {
		beta := math.sqrtf(min_pixels / area)
		w = int(math.ceil(f32(width) * beta / f32(factor)))
		h = int(math.ceil(f32(height) * beta / f32(factor)))
	}
	return ImageGrid{ width: w * factor, height: h * factor }
}

fn (projector &Gemma4Vision) encode(image RgbImage, mut backend ProjectorHandle) !ImageEmbedding {
	input_pixels := image_pixel_count(image.width, image.height)!
	if image.pixels.len != 3 * input_pixels {
		return error('RGB buffer length does not match the image dimensions')
	}
	c := projector.config
	size := gemma4_vision_image_size(image.width, image.height, c.patch * c.merge)
	image_pixel_count(size.width, size.height)!
	grid := ImageGrid{ width: size.width / c.patch, height: size.height / c.patch }
	if grid.width > projector.x_positions.rows || grid.height > projector.y_positions.rows {
		return error('Gemma 4 vision patches exceed the position tables')
	}
	pixels := resample_image(image, size, size, 2)
	mut hidden := [][]f32{cap: grid.width * grid.height}
	for y in 0 .. grid.height {
		for x in 0 .. grid.width {
			mut patch := vision_patch(pixels, c, size.width, x, y, false)
			for i, pixel in patch {
				scaled := 2 * pixel - 1
				// GGML stores the convolution patches in F16. BF16 kernels pack BF16
				// activations for the inner product after extracting F32 patches.
				patch[i] = if projector.patch.kind == .bf16 {
					bfloat16_activation(scaled)
				} else {
					half_to_float(float_to_half(scaled))
				}
			}
			mut row := backend.project(projector.patch, patch)!
			add_bias(mut row, projector.x_positions.row(x))
			add_bias(mut row, projector.y_positions.row(y))
			hidden << row
		}
	}
	shape := Config{
		q_size:    c.dim
		kv_size:   c.dim
		head_size: c.dim / c.heads
		heads:     c.heads
		kv_heads:  c.heads
		epsilon:   c.epsilon
		gemma:     GemmaConfig{ query_scale: 1 }
	}
	x_angles := gemma4_vision_angles(grid.width, shape.head_size / 2)
	y_angles := gemma4_vision_angles(grid.height, shape.head_size / 2)
	for layer in projector.layers {
		layer.encode(mut hidden, grid.width, shape, x_angles, y_angles, mut backend)!
	}
	return ImageEmbedding{ rows: projector.pool(hidden, grid, mut backend)! }
}

fn gemma4_vision_angles(size int, width int) []EncoderRotary {
	mut angles := []EncoderRotary{cap: size}
	for position in 0 .. size {
		cosine, sine := ggml_rope_angles(width, 100, 1, position)
		angles << EncoderRotary{ cosine: cosine, sine: sine }
	}
	return angles
}

fn rotate_gemma4_vision(mut row []f32, head_size int, x EncoderRotary, y EncoderRotary) {
	for start := 0; start < row.len; start += head_size {
		middle := start + head_size / 2
		mut left := unsafe { row[start..middle] }
		mut right := unsafe { row[middle..start + head_size] }
		rotate(mut left, head_size / 2, .split_half, x.cosine, x.sine)
		rotate(mut right, head_size / 2, .split_half, y.cosine, y.sine)
	}
}

fn (layer &Gemma4VisionLayer) encode(mut rows [][]f32, width int, shape Config, x_angles []EncoderRotary, y_angles []EncoderRotary, mut backend ProjectorHandle) ! {
	mut keys := []f32{cap: rows.len * shape.kv_size}
	mut values := []f32{cap: rows.len * shape.kv_size}
	mut queries := [][]f32{cap: rows.len}
	eps := shape.epsilon
	for i, row in rows {
		input := rms_norm(row, layer.attn_norm, eps, round_variance: true)
		mut q := layer.q.project(input, mut backend)!
		mut k := layer.k.project(input, mut backend)!
		mut v := layer.v.project(input, mut backend)!
		rms_norm_heads(mut q, layer.q_norm, eps, round_variance: true)
		rms_norm_heads(mut k, layer.k_norm, eps, round_variance: true)
		rotate_gemma4_vision(mut q, shape.head_size, x_angles[i % width], y_angles[i / width])
		rotate_gemma4_vision(mut k, shape.head_size, x_angles[i % width], y_angles[i / width])
		normalize_attention_values(mut v, shape)
		queries << q
		keys << k
		values << v
	}
	for i, query in queries {
		attended := attention(query, keys, values, shape, rows.len - 1)
		projected := layer.out.project(attended, mut backend)!
		attn_output := rms_norm(projected, layer.attn_post, eps, round_variance: true)
		float32.axpy_unitary(1, attn_output, mut rows[i])
		input := rms_norm(rows[i], layer.ffn_norm, eps, round_variance: true)
		mut gate := layer.gate.project(input, mut backend)!
		up := layer.up.project(input, mut backend)!
		for j, value in gate {
			gate[j] = gelu_with_half_rounding(value) * up[j]
		}
		down := layer.down.project(gate, mut backend)!
		ffn_output := rms_norm(down, layer.ffn_post, eps, round_variance: true)
		float32.axpy_unitary(1, ffn_output, mut rows[i])
		if layer.out_scale.len != 0 {
			float32.scal_unitary(layer.out_scale[0], mut rows[i])
		}
	}
}

fn (projector &Gemma4Vision) pool(hidden [][]f32, grid ImageGrid, mut backend ProjectorHandle) ![][]f32 {
	c := projector.config
	mut embeddings := [][]f32{cap: grid.width / c.merge * (grid.height / c.merge)}
	for y in 0 .. grid.height / c.merge {
		for x in 0 .. grid.width / c.merge {
			mut pooled := []f32{len: c.dim}
			for dy in 0 .. c.merge {
				for dx in 0 .. c.merge {
					row := hidden[(y * c.merge + dy) * grid.width + x * c.merge + dx]
					float32.axpy_unitary(1, row, mut pooled)
				}
			}
			float32.scal_unitary(1.0 / f32(c.merge * c.merge), mut pooled)
			float32.scal_unitary(math.sqrtf(f32(c.dim)), mut pooled)
			if projector.std_bias.len != 0 {
				for i, value in pooled {
					pooled[i] = (value - projector.std_bias[i]) * projector.std_scale[i]
				}
			}
			float32.scal_unitary(ggml_rms_scale(pooled, c.epsilon), mut pooled)
			embeddings << projector.output.project(pooled, mut backend)!
		}
	}
	return embeddings
}
