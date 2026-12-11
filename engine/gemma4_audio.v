module engine

import math
import vsl.blas
import vsl.float.float32

const gemma4_audio_epsilon = f32(0.000001)
const gemma4_audio_history = 12

struct Gemma4Audio {
	filters      Gemma4AudioMel
	convolutions []Gemma4AudioConv
	input        ClippedProjection
	layers       []Gemma4AudioLayer
	relative     [][]f32
	encoder_out  ?ClippedProjection
	output_norm  []f32
	output       ClippedProjection
}

struct Gemma4AudioShape {
	dim    int
	heads  int
	ffn    int
	layers int
	mel    int
	output int
}

struct Gemma4AudioConv {
	weight &WeightMatrix
	bias   []f32
	norm   EncoderNorm
}

struct Gemma4AudioLayer {
	first     Gemma4AudioFfn
	second    Gemma4AudioFfn
	attention Gemma4AudioAttention
	conv      Gemma4AudioDepthwise
	norm      []f32
}

struct Gemma4AudioFfn {
	norm []f32
	up   ClippedProjection
	down ClippedProjection
	post []f32
}

struct Gemma4AudioAttention {
	heads    int
	norm     []f32
	post     []f32
	q_scale  []f32
	k_scale  []f32
	q        ClippedProjection
	k        ClippedProjection
	v        ClippedProjection
	out      ClippedProjection
	relative ?ClippedProjection
}

struct Gemma4AudioDepthwise {
	first  ClippedProjection
	last   ClippedProjection
	kernel &WeightMatrix
	bias   []f32
	norm   []f32
	post   []f32
}

struct Gemma4AudioState {
mut:
	conv_rows [][]f32
	layers    []Gemma4AudioLayerState
}

struct Gemma4AudioLayerState {
mut:
	keys   [][]f32
	values [][]f32
	gates  [][]f32
}

fn (encoder &Gemma4Audio) new_state() Gemma4AudioState {
	return Gemma4AudioState{
		conv_rows: [][]f32{len: encoder.convolutions.len}
		layers:    []Gemma4AudioLayerState{len: encoder.layers.len}
	}
}

fn read_gemma4_audio_shape(g &Gguf) !Gemma4AudioShape {
	if g.value[string]('general.architecture')! != 'clip' || !g.value[bool]('clip.has_audio_encoder')! {
		return error('expected a Gemma 4 audio projector GGUF')
	}
	dim := g.value[u32]('clip.audio.embedding_length')!
	heads := g.value[u32]('clip.audio.attention.head_count')!
	ffn := g.value[u32]('clip.audio.feed_forward_length')!
	layers := g.value[u32]('clip.audio.block_count')!
	mel := g.value[u32]('clip.audio.num_mel_bins')!
	output := g.value[u32]('clip.audio.projection_dim')!
	if dim == 0 || dim > 8192 || dim % 2 != 0 || heads == 0 || dim % heads != 0
		|| ffn == 0 || ffn > 32768 || layers == 0 || layers > 128 || mel == 0 || mel > 512
		|| output == 0 || output > 8192 {
		return error('invalid Gemma 4 audio projector dimensions')
	}
	return Gemma4AudioShape{
		dim:    int(dim)
		heads:  int(heads)
		ffn:    int(ffn)
		layers: int(layers)
		mel:    int(mel)
		output: int(output)
	}
}

fn load_gemma4_audio_vector(g &Gguf, name string, width int, mut loaded []string) ![]f32 {
	if name !in g.tensors {
		return []f32{}
	}
	loaded << name
	return g.vector(name, width)
}

fn load_gemma4_audio_conv(g &Gguf, index int, channels int, mut loaded []string) !Gemma4AudioConv {
	name := 'a.conv1d.${index}'
	info := g.tensors[name + '.weight'] or { return error('missing tensor ${name}.weight') }
	if info.shape.len != 4 || info.shape[..3] != [3, 3, channels] || info.shape[3] > 1024
		|| info.kind !in [.fp32, .fp16, .bf16] {
		return error('invalid Gemma 4 audio convolution ${name}')
	}
	width := info.shape[3]
	loaded << name + '.weight'
	weights := load_matrix(info, 0, info.size, width, 9 * channels)!
	norm := load_gemma4_audio_vector(g, name + '.norm.weight', width, mut loaded)!
	bias_name := name + '.bias'
	mut bias := []f32{len: width}
	if raw := g.tensors[bias_name] {
		if (raw.shape != [width] && raw.shape != [1, 1, width])
			|| raw.kind !in [.fp32, .fp16, .bf16] {
			return error('invalid convolution bias shape for ${name}')
		}
		decode_weights(raw.bytes(0, raw.size)!, raw.kind, mut bias)
		loaded << bias_name
	}
	return Gemma4AudioConv{
		weight: weights
		bias:   bias
		norm:   EncoderNorm{ weight: norm, bias: []f32{len: norm.len} }
	}
}

fn load_gemma4_audio_ffn(g &Gguf, prefix string, suffix string, shape Gemma4AudioShape, mut loaded []string) !Gemma4AudioFfn {
	name := prefix + 'ffn_norm' + suffix + '.weight'
	loaded << name
	return Gemma4AudioFfn{
		norm: g.vector(name, shape.dim)!
		up:   load_clipped_projection(g, prefix + 'ffn_up' + suffix, shape.ffn, shape.dim, mut loaded)!
		down: load_clipped_projection(g, prefix + 'ffn_down' + suffix, shape.dim, shape.ffn, mut loaded)!
		post: load_gemma4_audio_vector(g, prefix + 'ffn_post_norm' + suffix + '.weight', shape.dim, mut loaded)!
	}
}

fn load_gemma4_audio_layer(g &Gguf, prefix string, c Gemma4AudioShape, mut loaded []string) !Gemma4AudioLayer {
	dim := c.dim
	head := dim / c.heads
	before := load_gemma4_audio_vector(g, prefix + 'attn_pre_norm.weight', dim, mut loaded)!
	fallback := load_gemma4_audio_vector(g, prefix + 'ln1.weight', dim, mut loaded)!
	rel := if prefix + 'attn_k_rel.weight' in g.tensors {
		?ClippedProjection(load_clipped_projection(g, prefix + 'attn_k_rel', dim, dim, mut loaded)!)
	} else {
		none
	}
	depth_name := prefix + 'conv_dw.weight'
	depth := g.tensors[depth_name] or { return error('missing tensor ${depth_name}') }
	if depth.shape.len != 2 || depth.shape[1] != dim || depth.shape[0] > 128
		|| depth.kind !in [.fp32, .fp16, .bf16] {
		return error('invalid depthwise audio convolution ${depth_name}')
	}
	loaded << depth_name
	return Gemma4AudioLayer{
		first:     load_gemma4_audio_ffn(g, prefix, '', c, mut loaded)!
		second:    load_gemma4_audio_ffn(g, prefix, '_1', c, mut loaded)!
		attention: Gemma4AudioAttention{
			heads:    c.heads
			norm:     if before.len > 0 { before } else { fallback }
			post:     load_gemma4_audio_vector(g, prefix + 'attn_post_norm.weight', dim, mut loaded)!
			q_scale:  load_gemma4_audio_vector(g, prefix + 'per_dim_scale.weight', head, mut loaded)!
			k_scale:  load_gemma4_audio_vector(g, prefix + 'per_dim_k_scale.weight', head, mut loaded)!
			q:        load_clipped_projection(g, prefix + 'attn_q', dim, dim, mut loaded)!
			k:        load_clipped_projection(g, prefix + 'attn_k', dim, dim, mut loaded)!
			v:        load_clipped_projection(g, prefix + 'attn_v', dim, dim, mut loaded)!
			out:      load_clipped_projection(g, prefix + 'attn_out', dim, dim, mut loaded)!
			relative: rel
		}
		conv:      Gemma4AudioDepthwise{
			first:  load_clipped_projection(g, prefix + 'conv_pw1', 2 * dim, dim, mut loaded)!
			last:   load_clipped_projection(g, prefix + 'conv_pw2', dim, dim, mut loaded)!
			kernel: g.matrix(depth_name, dim, depth.shape[0])!
			bias:   load_gemma4_audio_vector(g, prefix + 'conv_dw.bias', dim, mut loaded)!
			// The GGUF converter names these two normalization weights in reverse order.
			norm:   load_gemma4_audio_vector(g, prefix + 'conv_norm.weight', dim, mut loaded)!
			post:   load_gemma4_audio_vector(g, prefix + 'norm_conv.weight', dim, mut loaded)!
		}
		norm:      load_gemma4_audio_vector(g, prefix + 'ln2.weight', dim, mut loaded)!
	}
}

fn load_gemma4_audio(g &Gguf) !Gemma4Audio {
	c := read_gemma4_audio_shape(g)!
	mut loaded := []string{}
	first := load_gemma4_audio_conv(g, 0, 1, mut loaded)!
	second := load_gemma4_audio_conv(g, 1, first.weight.rows, mut loaded)!
	input := load_clipped_projection(g, 'a.input_projection', c.dim, (c.mel + 3) / 4 * second.weight.rows, mut loaded)!
	mut layers := []Gemma4AudioLayer{cap: c.layers}
	for i in 0 .. c.layers {
		layers << load_gemma4_audio_layer(g, 'a.blk.${i}.', c, mut loaded)!
	}
	projection := 'mm.a.input_projection'
	info := g.tensors[projection + '.weight'] or { return error('missing audio output projector') }
	if info.shape.len != 2 || info.shape[0] > 8192 {
		return error('invalid Gemma 4 audio output projector shape')
	}
	width := info.shape[0]
	encoder_out := if 'a.pre_encode.out.weight' in g.tensors {
		?ClippedProjection(load_clipped_projection(g, 'a.pre_encode.out', width, c.dim, mut loaded)!)
	} else {
		if width != c.dim {
			return error('missing Gemma 4 audio encoder output projection')
		}
		none
	}
	output := load_clipped_projection(g, projection, c.output, width, mut loaded)!
	norm := load_gemma4_audio_vector(g, 'mm.a.soft_emb_norm.weight', width, mut loaded)!
	if loaded.len != g.tensors.len {
		return error('unsupported tensors in the Gemma 4 audio projector')
	}
	return Gemma4Audio{
		filters:      new_gemma4_audio_mel(c.mel)
		convolutions: [first, second]
		input:        input
		layers:       layers
		relative:     gemma4_audio_relative_positions(c.dim)
		encoder_out:  encoder_out
		output_norm:  norm
		output:       output
	}
}

fn gemma4_audio_relative_positions(dim int) [][]f32 {
	half := dim / 2
	step := math.logf(10000) / f32(math.max(1, half - 1))
	mut rows := [][]f32{cap: gemma4_audio_history}
	for distance in 0 .. gemma4_audio_history {
		mut row := []f32{len: dim}
		for i in 0 .. half {
			angle := f32(distance) * f32(math.exp(f64(-f32(i) * step)))
			row[i] = math.sinf(angle)
			row[i + half] = math.cosf(angle)
		}
		rows << row
	}
	return rows
}

fn (encoder &Gemma4Audio) encode(samples []f32, max_rows int, mut backend ProjectorHandle) ![][]f32 {
	full := samples.len / gemma4_audio_segment
	tail := samples.len % gemma4_audio_segment
	rows := full * gemma4_audio_segment_rows(gemma4_audio_segment) + gemma4_audio_segment_rows(tail)
	if rows == 0 || tail == 1 {
		return error('audio segments need at least two samples')
	}
	if rows > max_rows {
		return error('audio exceeds remaining context positions')
	}
	mut output := [][]f32{cap: rows}
	for start := 0; start < samples.len; {
		end := start + math.min(gemma4_audio_segment, samples.len - start)
		output << encoder.encode_segment(samples[start..end], mut backend)!
		start = end
	}
	return output
}

fn (encoder &Gemma4Audio) encode_segment(samples []f32, mut backend ProjectorHandle) ![][]f32 {
	frames := gemma4_audio_frames(samples.len)
	mut state := encoder.new_state()
	return encoder.encode_frames(samples, frames, -gemma4_audio_window / 2, mut state, mut backend)
}

fn (encoder &Gemma4Audio) encode_frames(samples []f32, frames int, first_offset int, mut state Gemma4AudioState, mut backend ProjectorHandle) ![][]f32 {
	mel := encoder.filters.log_mel(samples, frames, first_offset)
	if mel.any(math.is_inf(it, 0) || math.is_nan(it)) {
		return error('audio samples produced a non-finite log-mel spectrogram')
	}
	mut grid := AudioGrid{ width: encoder.filters.bins, height: frames, channels: 1, data: mel }
	for i, layer in encoder.convolutions {
		grid, state.conv_rows[i] = layer.encode(grid, state.conv_rows[i])
	}
	stride := grid.width * grid.channels
	mut hidden := [][]f32{cap: grid.height}
	for t in 0 .. grid.height {
		hidden << encoder.input.project(grid.data[t * stride..(t + 1) * stride], mut backend)!
	}
	for i, layer in encoder.layers {
		layer.encode(mut hidden, encoder.relative, mut state.layers[i], mut backend)!
	}
	for i, value in hidden {
		row := if projection := encoder.encoder_out {
			projection.project(value, mut backend)!
		} else {
			value
		}
		scale := ggml_rms_scale(row, gemma4_audio_epsilon)
		mut normalized := row.map(it * scale)
		for j, weight in encoder.output_norm {
			normalized[j] *= weight
		}
		hidden[i] = encoder.output.project(normalized, mut backend)!
	}
	return hidden
}

fn (conv &Gemma4AudioConv) encode(grid AudioGrid, previous []f32) (AudioGrid, []f32) {
	width := (grid.width + 1) / 2
	height := (grid.height + 1) / 2
	patch_size := conv.weight.cols
	// Keep the already rounded input row for the next packet's first kernel window.
	input := if conv.weight.kind == .bf16 {
		grid.data.map(bfloat16_activation(it))
	} else {
		grid.data.map(half_to_float(float_to_half(it)))
	}
	channels := conv.weight.rows
	mut data := []f32{len: width * height * channels}
	// Generate at most about four MiB of convolution patches at once.
	batch_rows := math.max(1, (1024 * 1024) / (width * patch_size))
	for start := 0; start < height; start += batch_rows {
		count := math.min(batch_rows, height - start)
		patches := audio_conv_patches(input, previous, grid, width, start, count, patch_size)
		mut output := unsafe { data[start * width * channels..(start + count) * width * channels] }
		blas.sgemm(.no_trans, .trans, width * count, channels, patch_size, 1, patches,
			patch_size, conv.weight.dense.data.data, patch_size, 0, mut output, channels)
	}
	for cell in 0 .. width * height {
		mut row := unsafe { data[cell * channels..(cell + 1) * channels] }
		add_bias(mut row, conv.bias)
		if conv.norm.weight.len != 0 {
			copy(mut row, conv.norm.apply(row, gemma4_audio_epsilon))
		}
		for i, value in row {
			row[i] = math.max(f32(0), value)
		}
	}
	return AudioGrid{ width: width, height: height, channels: channels, data: data }, input[input.len - grid.width * grid.channels..].clone()
}

fn gemma4_audio_norm(row []f32, weight []f32) []f32 {
	return if weight.len == 0 {
		row
	} else {
		rms_norm(row, weight, gemma4_audio_epsilon, round_variance: true)
	}
}

fn gemma4_audio_silu(x f32) f32 {
	return x / (1 + f32(math.exp(-f64(x))))
}

fn (ffn &Gemma4AudioFfn) encode(mut rows [][]f32, mut backend ProjectorHandle) ! {
	for i, row in rows {
		input := gemma4_audio_norm(row, ffn.norm)
		mut up := ffn.up.project(input, mut backend)!
		for j, value in up {
			up[j] = gemma4_audio_silu(value)
		}
		down := ffn.down.project(up, mut backend)!
		float32.axpy_unitary(0.5, gemma4_audio_norm(down, ffn.post), mut rows[i])
	}
}

fn (layer &Gemma4AudioLayer) encode(mut rows [][]f32, relative [][]f32, mut state Gemma4AudioLayerState, mut backend ProjectorHandle) ! {
	layer.first.encode(mut rows, mut backend)!
	layer.attention.encode(mut rows, relative, mut state, mut backend)!
	layer.conv.encode(mut rows, mut state, mut backend)!
	layer.second.encode(mut rows, mut backend)!
	if layer.norm.len != 0 {
		for i, row in rows {
			rows[i] = gemma4_audio_norm(row, layer.norm)
		}
	}
}

fn (attention &Gemma4AudioAttention) encode(mut rows [][]f32, relative [][]f32, mut state Gemma4AudioLayerState, mut backend ProjectorHandle) ! {
	width := rows[0].len
	head_width := width / attention.heads
	log2 := math.logf(2)
	q_scale := (1.0 / math.sqrtf(f32(head_width))) / log2
	k_scale := math.logf(1 + f32(math.e)) / log2
	mut queries := [][]f32{cap: rows.len}
	history := state.keys.len
	mut keys := [][]f32{cap: history + rows.len}
	mut values := [][]f32{cap: history + rows.len}
	keys << state.keys
	values << state.values
	for row in rows {
		input := gemma4_audio_norm(row, attention.norm)
		mut query := attention.q.project(input, mut backend)!
		mut key := attention.k.project(input, mut backend)!
		scale_gemma4_audio_heads(mut query, q_scale, attention.q_scale, head_width)
		scale_gemma4_audio_heads(mut key, k_scale, attention.k_scale, head_width)
		queries << query
		keys << key
		values << attention.v.project(input, mut backend)!
	}
	mut positions := [][]f32{}
	if projection := attention.relative {
		for position in relative {
			positions << projection.project(position, mut backend)!
		}
	}
	for i, query in queries {
		t := history + i
		start := math.max(0, t + 1 - gemma4_audio_history)
		mut result := []f32{len: width}
		mut scores := []f32{len: t + 1 - start}
		for h in 0 .. attention.heads {
			from := h * head_width
			end := from + head_width
			head := query[from..end]
			for k in start .. t + 1 {
				mut score := float32.dot_unitary(head, keys[k][from..end])
				if positions.len != 0 {
					score += float32.dot_unitary(head, positions[t - k][from..end])
				}
				scores[k - start] = 50 * f32(math.tanh(f64(score * f32(1.0 / 50.0))))
			}
			softmax(mut scores)
			mut out := unsafe { result[from..end] }
			for i, score in scores {
				float32.axpy_unitary(score, values[start + i][from..end], mut out)
			}
		}
		out := attention.out.project(result, mut backend)!
		float32.axpy_unitary(1, gemma4_audio_norm(out, attention.post), mut rows[i])
	}
	keep := math.max(0, keys.len - gemma4_audio_history)
	state.keys = keys[keep..].clone()
	state.values = values[keep..].clone()
}

fn scale_gemma4_audio_heads(mut row []f32, scale f32, per_dim []f32, width int) {
	float32.scal_unitary(scale, mut row)
	if per_dim.len == 0 {
		return
	}
	for index := 0; index < row.len; index += width {
		for i, weight in per_dim {
			row[index + i] *= weight
		}
	}
}

fn (conv &Gemma4AudioDepthwise) encode(mut rows [][]f32, mut state Gemma4AudioLayerState, mut backend ProjectorHandle) ! {
	width := rows[0].len
	size := conv.kernel.cols
	history := state.gates.len
	mut gates := [][]f32{cap: history + rows.len}
	gates << state.gates
	for row in rows {
		projection := conv.first.project(gemma4_audio_norm(row, conv.norm), mut backend)!
		mut gated := []f32{len: width}
		for i in 0 .. width {
			gated[i] = projection[i] * sigmoid(projection[width + i])
		}
		gates << gated
	}
	weights := conv.kernel.dense.data.data
	for row in 0 .. rows.len {
		t := history + row
		mut window := []f32{len: width}
		for tap in math.max(0, size - 1 - t) .. size {
			input := gates[t + tap + 1 - size]
			for i, value in input {
				window[i] += value * weights[i * size + tap]
			}
		}
		add_bias(mut window, conv.bias)
		mut activated := gemma4_audio_norm(window, conv.post)
		for i, value in activated {
			activated[i] = gemma4_audio_silu(value)
		}
		out := conv.last.project(activated, mut backend)!
		float32.axpy_unitary(1, out, mut rows[row])
	}
	state.gates = gates[math.max(0, gates.len + 1 - size)..].clone()
}
