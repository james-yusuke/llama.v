module engine

import math
import vsl.blas

const qwen_audio_chunk_frames = 100
const qwen_audio_conv_channels = 480
const qwen_audio_conv_bins = 16
const qwen_audio_chunk_rows = 13

struct QwenAudioConfig {
	dim     int
	heads   int
	ffn     int
	layers  int
	output  int
	epsilon f32
}

struct AudioConv {
	weights &WeightMatrix
	bias    []f32
}

struct AudioGrid {
	width    int
	height   int
	channels int
	data     []f32
}

// AudioEmbedding holds the projected rows for one audio clip.
@[noinit]
pub struct AudioEmbedding {
	rows [][]f32
}

pub fn (audio &AudioEmbedding) rows() [][]f32 {
	return audio.rows.map(it.clone())
}

pub fn (audio &AudioEmbedding) row_count() int {
	return audio.rows.len
}

// AudioProjector owns the Qwen3-ASR audio encoder and its projection backend.
@[heap; noinit]
pub struct AudioProjector {
	config          QwenAudioConfig
	filters         QwenAudioMelFilters
	convolutions    []AudioConv
	conv_projection &WeightMatrix
	positions       &WeightMatrix
	layers          []EncoderLayer
	post_norm       EncoderNorm
	output          GeluFfn
mut:
	mappings []ModelMapping
	backend  ProjectorHandle
	closed   bool
}

fn read_qwen_audio_config(g &Gguf) !QwenAudioConfig {
	if g.value[string]('general.architecture')! != 'clip'
		|| g.value[string]('clip.audio.projector_type')! != 'qwen3a'
		|| !g.value[bool]('clip.has_audio_encoder')!
		|| g.optional[bool]('clip.has_vision_encoder', false)! {
		return error('expected a Qwen3-ASR audio projector GGUF')
	}
	dim := g.value[u32]('clip.audio.embedding_length')!
	heads := g.value[u32]('clip.audio.attention.head_count')!
	ffn := g.value[u32]('clip.audio.feed_forward_length')!
	layers := g.value[u32]('clip.audio.block_count')!
	output := g.value[u32]('clip.audio.projection_dim')!
	epsilon := g.value[f32]('clip.audio.attention.layer_norm_epsilon')!
	if g.value[u32]('clip.audio.num_mel_bins')! != qwen_audio_mel_bins || dim == 0 || dim > 8192
		|| heads == 0 || dim % heads != 0 || ffn == 0 || ffn > 32768 || layers == 0 || layers > 128
		|| output == 0 || output > 8192 || epsilon <= 0 || math.is_nan(epsilon) || math.is_inf(epsilon, 0) {
		return error('invalid Qwen3-ASR audio projector dimensions')
	}
	return QwenAudioConfig{ dim: int(dim), heads: int(heads), ffn: int(ffn), layers: int(layers), output: int(output), epsilon: epsilon }
}

// open_audio_projector loads the Qwen3-ASR mmproj GGUF with the specified backend.
pub fn open_audio_projector(path string, options ModelOptions) !&AudioProjector {
	g, mut mappings := read_model_files(path, options.max_model_bytes)!
	mut projector := load_qwen_audio_projector(&g, options) or {
		close_mappings(mut mappings)
		return err
	}
	projector.mappings = mappings
	return &projector
}

// open_audio_projector uses the open text model's backend and remaining weight budgets.
pub fn (mut model Model) open_audio_projector(path string) !&AudioProjector {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.closed || model.arch != 'qwen3vl' {
		return error('Qwen3-ASR audio requires an open qwen3vl decoder')
	}
	mut projector := open_audio_projector(path, model.lora_budget)!
	if projector.config.output != model.config.dim {
		projector.close()
		return error('mmproj output width does not match the text model')
	}
	return projector
}

fn load_qwen_audio_projector(g &Gguf, options ModelOptions) !AudioProjector {
	g.check_weight_budget(options)!
	c := read_qwen_audio_config(g)!
	if g.tensors.len != 14 + 16 * c.layers {
		return error('unsupported tensors in the Qwen3-ASR audio projector')
	}
	mut conv := []AudioConv{cap: 3}
	for index in 1 .. 4 {
		in_channels := if index == 1 { 1 } else { qwen_audio_conv_channels }
		conv << load_qwen_audio_conv(g, index, in_channels)!
	}
	projection := g.matrix('a.conv_out.weight', c.dim, qwen_audio_conv_bins * qwen_audio_conv_channels)!
	pos := g.tensors['a.position_embd.weight'] or { return error('missing audio positional embeddings') }
	if pos.shape.len != 2 || pos.shape[0] != c.dim || pos.shape[1] < qwen_audio_chunk_rows || pos.kind != .fp32 {
		return error('invalid Qwen3-ASR positional embedding table')
	}
	positions := load_matrix(pos, 0, u64(c.dim * qwen_audio_chunk_rows * 4), qwen_audio_chunk_rows, c.dim)!
	mut layers := []EncoderLayer{cap: c.layers}
	for i in 0 .. c.layers {
		layers << load_encoder_layer(g, 'a.blk.${i}.', c.dim, c.ffn, erf_gelu: true)!
	}
	post_norm := load_encoder_norm(g, 'a.post_ln', c.dim)!
	output := GeluFfn{
		up:        g.matrix('mm.a.mlp.1.weight', c.dim, c.dim)!
		up_bias:   g.vector('mm.a.mlp.1.bias', c.dim)!
		down:      g.matrix('mm.a.mlp.2.weight', c.output, c.dim)!
		down_bias: g.vector('mm.a.mlp.2.bias', c.output)!
		erf_gelu:  true
	}
	return AudioProjector{
		config:          c
		filters:         new_qwen_audio_mel_filters()
		convolutions:    conv
		conv_projection: projection
		positions:       positions
		layers:          layers
		post_norm:       post_norm
		output:          output
		backend:         ProjectorHandle{ q8_activation_mode: .rounded, projector: new_projector(options.backend)! }
	}
}

fn load_qwen_audio_conv(g &Gguf, index int, in_channels int) !AudioConv {
	name := 'a.conv2d.${index}'
	info := g.tensor_info(name + '.weight', [3, 3, in_channels, qwen_audio_conv_channels])!
	if info.kind !in [.fp16, .bf16, .fp32] {
		return error('Qwen3-ASR convolution requires floating-point weights')
	}
	weights := load_matrix(info, 0, info.size, qwen_audio_conv_channels, 9 * in_channels)!
	bias_info := g.tensor_info(name + '.bias', [1, 1, qwen_audio_conv_channels])!
	mut bias := []f32{len: qwen_audio_conv_channels}
	decode_weights(bias_info.bytes(0, bias_info.size)!, bias_info.kind, mut bias)
	return AudioConv{ weights: weights, bias: bias }
}

pub fn (mut projector AudioProjector) close() {
	if projector.closed {
		return
	}
	projector.backend.close()
	close_mappings(mut projector.mappings)
	projector.closed = true
}

// encode converts finite mono 16 kHz PCM into at most max_rows decoder positions.
pub fn (mut projector AudioProjector) encode(samples []f32, max_rows int) !AudioEmbedding {
	if projector.closed {
		return error('audio projector is closed')
	}
	if samples.len == 0 || samples.len > max_int - qwen_audio_frame_size {
		return error('invalid Qwen3-ASR audio sample count')
	}
	frames := qwen_audio_frames(samples.len)
	rows := qwen_audio_rows(frames)
	if rows > max_rows || frames > max_int / qwen_audio_mel_bins {
		return error('audio exceeds remaining context positions')
	}
	if samples.any(math.is_nan(it) || math.is_inf(it, 0)) {
		return error('audio samples must be finite')
	}
	mel := projector.filters.log_mel(samples)
	if mel.any(math.is_nan(it) || math.is_inf(it, 0)) {
		return error('audio samples produced a non-finite log-mel spectrogram')
	}
	mut projected := [][]f32{cap: rows}
	for start := 0; start < frames; start += qwen_audio_window_frames {
		count := math.min(qwen_audio_window_frames, frames - start)
		projected << projector.encode_window(mel[start * qwen_audio_mel_bins..(start + count) * qwen_audio_mel_bins])!
	}
	return AudioEmbedding{ rows: projected }
}

fn qwen_audio_rows(frames int) int {
	tail := frames % qwen_audio_chunk_frames
	return (frames / qwen_audio_chunk_frames) * qwen_audio_chunk_rows + (tail + 7) / 8
}

fn (mut projector AudioProjector) encode_window(mel []f32) ![][]f32 {
	frames := mel.len / qwen_audio_mel_bins
	mut hidden := [][]f32{cap: qwen_audio_rows(frames)}
	for start := 0; start < frames; start += qwen_audio_chunk_frames {
		count := math.min(qwen_audio_chunk_frames, frames - start)
		mut grid := audio_mel_grid(mel[start * qwen_audio_mel_bins..(start + count) * qwen_audio_mel_bins])
		for conv in projector.convolutions {
			grid = conv.encode(grid)
		}
		for time in 0 .. qwen_audio_rows(count) {
			input := grid.projection_row(time, projector.conv_projection.kind == .fp16)
			mut row := projector.backend.project(projector.conv_projection, input)!
			add_bias(mut row, projector.positions.row(time))
			hidden << row
		}
	}
	c := projector.config
	for layer in projector.layers {
		layer.encode(mut hidden, c.dim, c.heads, c.epsilon, [], mut projector.backend)!
	}
	for i, row in hidden {
		hidden[i] = projector.output.project(projector.post_norm.apply(row, c.epsilon), mut projector.backend)!
	}
	return hidden
}

fn audio_mel_grid(mel []f32) AudioGrid {
	mut data := []f32{len: qwen_audio_mel_bins * qwen_audio_chunk_frames}
	for time in 0 .. mel.len / qwen_audio_mel_bins {
		for bin in 0 .. qwen_audio_mel_bins {
			data[bin * qwen_audio_chunk_frames + time] = mel[time * qwen_audio_mel_bins + bin]
		}
	}
	return AudioGrid{ width: qwen_audio_chunk_frames, height: qwen_audio_mel_bins, channels: 1, data: data }
}

fn (grid AudioGrid) projection_row(time int, round_input bool) []f32 {
	mut features := []f32{len: grid.height * grid.channels}
	for channel in 0 .. grid.channels {
		for frequency in 0 .. grid.height {
			value := grid.data[(frequency * grid.width + time) * grid.channels + channel]
			features[channel * grid.height + frequency] = if round_input {
				half_to_float(float_to_half(value))
			} else {
				value
			}
		}
	}
	return features
}

fn (conv AudioConv) encode(grid AudioGrid) AudioGrid {
	width := (grid.width + 1) / 2
	height := (grid.height + 1) / 2
	patch_size := conv.weights.cols
	input := if conv.weights.kind == .bf16 {
		grid.data
	} else {
		grid.data.map(half_to_float(float_to_half(it)))
	}
	patches := audio_conv_patches(input, grid, width, height, patch_size)
	channels := conv.weights.rows
	mut data := []f32{len: width * height * channels}
	blas.sgemm(.no_trans, .trans, width * height, channels, patch_size, 1, patches, patch_size,
		conv.weights.dense.data.data, patch_size, 0, mut data, channels)
	for i, value in data {
		data[i] = gelu_erf(value + conv.bias[i % channels])
	}
	return AudioGrid{ width: width, height: height, channels: channels, data: data }
}

// 3x3 stride-2 convolution patches, with one zero-padded cell on each border.
@[direct_array_access]
fn audio_conv_patches(input []f32, grid AudioGrid, width int, height int, stride int) []f32 {
	mut patches := []f32{len: width * height * stride}
	for y in 0 .. height {
		for x in 0 .. width {
			patch_start := (y * width + x) * stride
			for dy in 0 .. 3 {
				source_y := 2 * y + dy - 1
				if source_y < 0 || source_y >= grid.height {
					continue
				}
				for dx in 0 .. 3 {
					source_x := 2 * x + dx - 1
					if source_x < 0 || source_x >= grid.width {
						continue
					}
					pixel := (source_y * grid.width + source_x) * grid.channels
					dest := patch_start + dy * 3 + dx
					for channel in 0 .. grid.channels {
						patches[dest + channel * 9] = input[pixel + channel]
					}
				}
			}
		}
	}
	return patches
}
