module engine

import math
import vtl
import vsl.float.float32

struct VisionConfig {
	side       int
	patch      int
	grid       int
	merge      int
	dim        int
	heads      int
	ffn        int
	layers     int
	output     int
	epsilon    f32
	image_mean []f32
	image_std  []f32
}

type ImageEncoder = Gemma3Vision | Gemma4Vision | Qwen3VLVision

// VisionProjector owns the weights and projection backend for an mmproj GGUF.
@[heap; noinit]
pub struct VisionProjector {
	encoder ImageEncoder
mut:
	mappings []ModelMapping
	backend  ProjectorHandle
	closed   bool
}

struct Gemma3Vision {
	config            VisionConfig
	patch             &WeightMatrix
	patch_bias        []f32
	positions         &WeightMatrix
	layers            []EncoderLayer
	post_norm         EncoderNorm
	soft_norm         []f32
	output            &WeightMatrix
	round_patch_input bool
}

// ImageEmbedding holds projected rows for a vision-capable decoder.
@[noinit]
pub struct ImageEmbedding {
	rows [][]f32
	grid ImageGrid
}

// rows returns a copy of the projected image rows, before text decoding.
pub fn (image &ImageEmbedding) rows() [][]f32 {
	return image.rows.map(it.clone())
}

pub fn (image &ImageEmbedding) row_count() int {
	return image.rows.len
}

fn read_vision_config(g &Gguf) !VisionConfig {
	if g.value[string]('general.architecture')! != 'clip'
		|| g.value[string]('clip.projector_type')! != 'gemma3'
		|| !g.optional[bool]('clip.has_vision_encoder', false)!
		|| g.optional[bool]('clip.has_audio_encoder', false)!
		|| !g.optional[bool]('clip.use_gelu', false)!
		|| g.optional[bool]('clip.use_silu', false)! {
		return error('expected a Gemma 3 SigLIP vision projector GGUF')
	}
	side := g.value[u32]('clip.vision.image_size')!
	patch := g.value[u32]('clip.vision.patch_size')!
	heads := g.value[u32]('clip.vision.attention.head_count')!
	dim := g.value[u32]('clip.vision.embedding_length')!
	ffn := g.value[u32]('clip.vision.feed_forward_length')!
	layers := g.value[u32]('clip.vision.block_count')!
	output := g.value[u32]('clip.vision.projection_dim')!
	merge := g.optional[u32]('clip.vision.projector.scale_factor', 4)!
	epsilon := g.value[f32]('clip.vision.attention.layer_norm_epsilon')!
	if side == 0 || side > 4096 || patch == 0 || side % patch != 0 || merge == 0
		|| side / patch % merge != 0 || heads == 0 || dim == 0 || dim > 8192 || dim % heads != 0
		|| ffn == 0 || ffn > 32768 || output == 0 || output > 8192 || layers == 0 || layers > 128
		|| epsilon <= 0 || math.is_nan(epsilon) || math.is_inf(epsilon, 0) {
		return error('invalid Gemma 3 vision projector dimensions')
	}
	grid := int(side / patch)
	if grid > 128 {
		return error('Gemma 3 vision projector patch grid exceeds the supported size')
	}
	means, stdev := read_image_normalization(g)!
	return VisionConfig{
		side:       int(side)
		patch:      int(patch)
		grid:       grid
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

fn read_image_normalization(g &Gguf) !([]f32, []f32) {
	means := g.value[[]f32]('clip.vision.image_mean')!
	stdev := g.value[[]f32]('clip.vision.image_std')!
	if means.len != 3 || stdev.len != 3 {
		return error('invalid vision image normalization')
	}
	for i, mean in means {
		if math.is_nan(mean) || math.is_inf(mean, 0) || stdev[i] <= 0 || math.is_nan(stdev[i])
			|| math.is_inf(stdev[i], 0) {
			return error('invalid vision image normalization')
		}
	}
	return means, stdev
}

// open_vision_projector loads a supported vision mmproj GGUF. Encoder and decoder
// weights are separately owned and use the selected projection backend.
pub fn open_vision_projector(path string, options ModelOptions) !&VisionProjector {
	g, mut mappings := read_model_files(path, options.max_model_bytes)!
	mut projector := load_vision_projector(&g, options) or {
		close_mappings(mut mappings)
		return err
	}
	projector.mappings = mappings
	return &projector
}

// open_image_projector uses the open model's remaining weight budgets.
pub fn (mut model Model) open_image_projector(path string) !&VisionProjector {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.closed
		|| (model.arch !in ['gemma3', 'qwen3vl', 'gemma-embedding2'] && !model.causal_gemma4_media()) {
		return error('image prompts require an open image-capable model')
	}
	mut projector := open_vision_projector(path, model.lora_budget)!
	encoder := projector.encoder
	matches := match encoder {
		Gemma3Vision { model.arch == 'gemma3' && encoder.config.output == model.config.dim }
		Gemma4Vision {
			(model.arch == 'gemma-embedding2' || model.causal_gemma4_media())
				&& encoder.config.output == model.config.dim
		}
		Qwen3VLVision {
			model.arch == 'qwen3vl' && encoder.config.output == model.config.dim
				&& encoder.deepstack.len == model.config.qwen3vl.deepstack_layers
		}
	}
	if !matches {
		projector.close()
		return error('mmproj architecture, output width or DeepStack count does not match the model')
	}
	return projector
}

fn load_vision_projector(g &Gguf, options ModelOptions) !VisionProjector {
	projector_type := if 'clip.vision.projector_type' in g.meta {
		g.value[string]('clip.vision.projector_type')!
	} else {
		g.value[string]('clip.projector_type')!
	}
	encoder := if projector_type == 'gemma4v' {
		mut vision_tensors := map[string]TensorInfo{}
		for name, tensor in g.tensors {
			if !name.starts_with('a.') && !name.starts_with('mm.a.') {
				vision_tensors[name] = tensor
			}
		}
		vision := Gguf{ ...g, tensors: vision_tensors }
		vision.check_weight_budget(options)!
		ImageEncoder(load_gemma4_vision(&vision)!)
	} else {
		g.check_weight_budget(options)!
		if projector_type == 'qwen3vl_merger' {
			ImageEncoder(load_qwen3vl_vision(g)!)
		} else {
			ImageEncoder(load_gemma3_vision(g)!)
		}
	}
	return VisionProjector{
		encoder: encoder
		backend: ProjectorHandle{ q8_activation_mode: .rounded, projector: new_projector(options.backend)! }
	}
}

fn load_gemma3_vision(g &Gguf) !Gemma3Vision {
	c := read_vision_config(g)!
	patch := g.tensor_info('v.patch_embd.weight', [c.patch, c.patch, 3, c.dim])!
	if patch.kind.is_quantized() {
		return error('Gemma 3 vision patch convolution requires floating-point weights')
	}
	patch_matrix := load_matrix(patch, 0, patch.size, c.dim, c.patch * c.patch * 3)!
	patch_bias := g.vector('v.patch_embd.bias', c.dim)!
	positions := g.matrix('v.position_embd.weight', c.grid * c.grid, c.dim)!
	post_norm := load_encoder_norm(g, 'v.post_ln', c.dim)!
	soft_norm := g.vector('mm.soft_emb_norm.weight', c.dim)!
	output := load_vision_output(g, c)!
	mut layers := []EncoderLayer{cap: c.layers}
	for i in 0 .. c.layers {
		layers << load_encoder_layer(g, 'v.blk.${i}.', c.dim, c.ffn)!
	}
	if g.tensors.len != 7 + 16 * c.layers {
		return error('unsupported tensors in the Gemma 3 vision projector')
	}
	return Gemma3Vision{
		config:            c
		patch:             patch_matrix
		patch_bias:        patch_bias
		positions:         positions
		layers:            layers
		post_norm:         post_norm
		soft_norm:         soft_norm
		output:            output
		round_patch_input: patch.kind != .bf16
	}
}

fn load_vision_output(g &Gguf, c VisionConfig) !&WeightMatrix {
	name := 'mm.input_projection.weight'
	info := g.tensor_info(name, [c.output, c.dim])!
	if info.kind.is_quantized() {
		return error('Gemma 3 vision output projection must be floating-point')
	}
	data := info.bytes(0, info.size)!
	stride := c.output * info.kind.block_bytes()
	mut row := []f32{len: c.output}
	mut weights := vtl.zeros[f32]([c.output, c.dim])
	// The GGUF stores [output, vision_width] in GGML dimension order.
	for i in 0 .. c.dim {
		decode_weights(data[i * stride..(i + 1) * stride], info.kind, mut row)
		for j, value in row {
			weights.data.data[j * c.dim + i] = value
		}
	}
	return &WeightMatrix{ name: name, rows: c.output, cols: c.dim, kind: info.kind, dense: weights }
}

pub fn (mut projector VisionProjector) close() {
	if projector.closed {
		return
	}
	projector.backend.close()
	close_mappings(mut projector.mappings)
	projector.closed = true
}

// encode converts one RGB image to the projected sequence used by the decoder.
pub fn (mut projector VisionProjector) encode(image RgbImage) !ImageEmbedding {
	if projector.closed {
		return error('vision projector is closed')
	}
	encoder := projector.encoder
	return match encoder {
		Gemma3Vision { encoder.encode(image, mut projector.backend) }
		Gemma4Vision { encoder.encode(image, mut projector.backend) }
		Qwen3VLVision { encoder.encode(image, mut projector.backend) }
	}
}

// video_frame_token_count returns the number of projected rows for a Gemma 4 video frame.
pub fn (projector &VisionProjector) video_frame_token_count(width int, height int) !int {
	if projector.closed {
		return error('vision projector is closed')
	}
	image_pixel_count(width, height)!
	encoder := projector.encoder
	if encoder is Gemma4Vision {
		_, grid := encoder.frame_grid(width, height)!
		return (grid.width / encoder.config.merge) * (grid.height / encoder.config.merge)
	}
	return error('video frame projection requires a Gemma 4 vision projector')
}

fn (projector &Gemma3Vision) encode(image RgbImage, mut backend ProjectorHandle) !ImageEmbedding {
	c := projector.config
	pixels := resize_gemma3_image(image, c.side)!
	mut hidden := [][]f32{cap: c.grid * c.grid}
	for y in 0 .. c.grid {
		for x in 0 .. c.grid {
			input := vision_patch(pixels, c, c.side, x, y, projector.round_patch_input)
			mut row := backend.project(projector.patch, input)!
			add_bias(mut row, projector.patch_bias)
			add_bias(mut row, projector.positions.row(y * c.grid + x))
			hidden << row
		}
	}
	for layer in projector.layers {
		layer.encode(mut hidden, c.dim, c.heads, c.epsilon, [], mut backend)!
	}
	for i, values in hidden {
		hidden[i] = projector.post_norm.apply(values, c.epsilon)
	}
	mut embeddings := [][]f32{}
	step := c.grid / c.merge
	for y in 0 .. step {
		for x in 0 .. step {
			mut pooled := []f32{len: c.dim}
			for dy in 0 .. c.merge {
				for dx in 0 .. c.merge {
					row := hidden[(y * c.merge + dy) * c.grid + x * c.merge + dx]
					float32.axpy_unitary(1, row, mut pooled)
				}
			}
			float32.scal_unitary(1.0 / f32(c.merge * c.merge), mut pooled)
			mut normed := rms_norm(pooled, projector.soft_norm, c.epsilon, round_variance: true)
			if projector.output.kind == .fp16 {
				for i, value in normed {
					normed[i] = half_to_float(float_to_half(value))
				}
			}
			embeddings << backend.project(projector.output, normed)!
		}
	}
	return ImageEmbedding{ rows: embeddings }
}

fn vision_patch(pixels []u8, c VisionConfig, width int, x int, y int, round_to_half bool) []f32 {
	mut patch := []f32{cap: c.patch * c.patch * 3}
	for channel in 0 .. 3 {
		for dy in 0 .. c.patch {
			for dx in 0 .. c.patch {
				pixel := ((y * c.patch + dy) * width + x * c.patch + dx) * 3 + channel
				value := (f32(pixels[pixel]) / 255 - c.image_mean[channel]) / c.image_std[channel]
				patch << if round_to_half { half_to_float(float_to_half(value)) } else { value }
			}
		}
	}
	return patch
}
