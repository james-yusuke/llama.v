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

struct VisionNorm {
	weight []f32
	bias   []f32
}

struct VisionLayer {
	attn_norm VisionNorm
	ffn_norm  VisionNorm
	attention AttentionWeights
	ffn       GeluFfn
}

// VisionProjector owns the weights and projection backend for an mmproj GGUF.
@[heap; noinit]
pub struct VisionProjector {
	config            VisionConfig
	patch             &WeightMatrix
	patch_bias        []f32
	positions         &WeightMatrix
	layers            []VisionLayer
	post_norm         VisionNorm
	soft_norm         []f32
	output            &WeightMatrix
	round_patch_input bool
mut:
	mappings []ModelMapping
	backend  ProjectorHandle
	closed   bool
}

// ImageEmbedding is a sequence of projected rows for the Gemma 3 text decoder.
@[noinit]
pub struct ImageEmbedding {
	rows [][]f32
}

// rows returns a copy of the projected image rows, before text decoding.
pub fn (image &ImageEmbedding) rows() [][]f32 {
	return image.rows.map(it.clone())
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
	means := g.value[[]f32]('clip.vision.image_mean')!
	stdev := g.value[[]f32]('clip.vision.image_std')!
	for i, mean in means {
		if math.is_nan(mean) || math.is_inf(mean, 0) || stdev[i] <= 0 || math.is_nan(stdev[i])
			|| math.is_inf(stdev[i], 0) {
			return error('invalid Gemma 3 vision image normalization')
		}
	}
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

fn load_vision_norm(g &Gguf, name string, width int) !VisionNorm {
	return VisionNorm{
		weight: g.vector(name + '.weight', width)!
		bias:   g.vector(name + '.bias', width)!
	}
}

fn (norm VisionNorm) apply(values []f32, epsilon f32) []f32 {
	return normalize(values, norm.weight, norm.bias, epsilon)
}

fn load_vision_layer(g &Gguf, c VisionConfig, index int) !VisionLayer {
	prefix := 'v.blk.${index}.'
	return VisionLayer{
		attn_norm: load_vision_norm(g, prefix + 'ln1', c.dim)!
		ffn_norm:  load_vision_norm(g, prefix + 'ln2', c.dim)!
		attention: AttentionWeights{
			wq:     g.matrix(prefix + 'attn_q.weight', c.dim, c.dim)!
			wk:     g.matrix(prefix + 'attn_k.weight', c.dim, c.dim)!
			wv:     g.matrix(prefix + 'attn_v.weight', c.dim, c.dim)!
			wo:     g.matrix(prefix + 'attn_out.weight', c.dim, c.dim)!
			q_bias: g.vector(prefix + 'attn_q.bias', c.dim)!
			k_bias: g.vector(prefix + 'attn_k.bias', c.dim)!
			v_bias: g.vector(prefix + 'attn_v.bias', c.dim)!
			o_bias: g.vector(prefix + 'attn_out.bias', c.dim)!
		}
		ffn:       GeluFfn{
			up:        g.matrix(prefix + 'ffn_up.weight', c.ffn, c.dim)!
			up_bias:   g.vector(prefix + 'ffn_up.bias', c.ffn)!
			down:      g.matrix(prefix + 'ffn_down.weight', c.dim, c.ffn)!
			down_bias: g.vector(prefix + 'ffn_down.bias', c.dim)!
		}
	}
}

// open_vision_projector loads a Gemma 3 mmproj GGUF. Encoder and decoder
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
	if model.closed || model.arch != 'gemma3' {
		return error('image prompts require an open Gemma 3 text model')
	}
	mut projector := open_vision_projector(path, model.lora_budget)!
	if projector.config.output != model.config.dim {
		projector.close()
		return error('mmproj output width does not match the text model')
	}
	return projector
}

fn load_vision_projector(g &Gguf, options ModelOptions) !VisionProjector {
	g.check_weight_budget(options)!
	c := read_vision_config(g)!
	patch := g.tensor_info('v.patch_embd.weight', [c.patch, c.patch, 3, c.dim])!
	if patch.kind.is_quantized() {
		return error('Gemma 3 vision patch convolution requires floating-point weights')
	}
	patch_matrix := load_matrix(patch, 0, patch.size, c.dim, c.patch * c.patch * 3)!
	patch_bias := g.vector('v.patch_embd.bias', c.dim)!
	positions := g.matrix('v.position_embd.weight', c.grid * c.grid, c.dim)!
	post_norm := load_vision_norm(g, 'v.post_ln', c.dim)!
	soft_norm := g.vector('mm.soft_emb_norm.weight', c.dim)!
	output := load_vision_output(g, c)!
	mut layers := []VisionLayer{cap: c.layers}
	for i in 0 .. c.layers {
		layers << load_vision_layer(g, c, i)!
	}
	if g.tensors.len != 7 + 16 * c.layers {
		return error('unsupported tensors in the Gemma 3 vision projector')
	}
	return VisionProjector{
		config:            c
		patch:             patch_matrix
		patch_bias:        patch_bias
		positions:         positions
		layers:            layers
		post_norm:         post_norm
		soft_norm:         soft_norm
		output:            output
		round_patch_input: patch.kind != .bf16
		backend:           ProjectorHandle{ round_q8_0_inputs: true, projector: new_projector(options.backend)! }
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
	c := projector.config
	pixels := resize_gemma3_image(image, c.side)!
	mut hidden := [][]f32{cap: c.grid * c.grid}
	for y in 0 .. c.grid {
		for x in 0 .. c.grid {
			input := vision_patch(pixels, c, x, y, projector.round_patch_input)
			mut row := projector.backend.project(projector.patch, input)!
			add_bias(mut row, projector.patch_bias)
			add_bias(mut row, projector.positions.row(y * c.grid + x))
			hidden << row
		}
	}
	for layer in projector.layers {
		layer.encode(mut hidden, c, mut projector.backend)!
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
			embeddings << projector.backend.project(projector.output, normed)!
		}
	}
	return ImageEmbedding{ rows: embeddings }
}

fn vision_patch(pixels []u8, c VisionConfig, x int, y int, round_to_half bool) []f32 {
	mut patch := []f32{cap: c.patch * c.patch * 3}
	for channel in 0 .. 3 {
		for dy in 0 .. c.patch {
			for dx in 0 .. c.patch {
				pixel := ((y * c.patch + dy) * c.side + x * c.patch + dx) * 3 + channel
				value := (f32(pixels[pixel]) / 255 - c.image_mean[channel]) / c.image_std[channel]
				patch << if round_to_half { half_to_float(float_to_half(value)) } else { value }
			}
		}
	}
	return patch
}

fn (layer &VisionLayer) encode(mut rows [][]f32, c VisionConfig, mut backend ProjectorHandle) ! {
	mut keys := []f32{cap: rows.len * c.dim}
	mut values := []f32{cap: rows.len * c.dim}
	mut queries := [][]f32{cap: rows.len}
	config := Config{
		q_size:    c.dim
		kv_size:   c.dim
		head_size: c.dim / c.heads
		heads:     c.heads
		kv_heads:  c.heads
	}
	for row in rows {
		normalized := layer.attn_norm.apply(row, c.epsilon)
		q, k, v := layer.attention.project_qkv(normalized, config, mut backend)!
		queries << q
		keys << k
		values << v
	}
	for i, query in queries {
		attended := attention(query, keys, values, config, rows.len - 1)
		mut output := backend.project(layer.attention.wo, attended)!
		add_bias(mut output, layer.attention.o_bias)
		float32.axpy_unitary(1.0, output, mut rows[i])
		normalized := layer.ffn_norm.apply(rows[i], c.epsilon)
		ffn := layer.ffn.project(normalized, mut backend)!
		float32.axpy_unitary(1.0, ffn, mut rows[i])
	}
}
