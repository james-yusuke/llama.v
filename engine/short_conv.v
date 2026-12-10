module engine

struct ShortConvConfig {
	kernel int
	mask   []bool
	count  int
}

fn (c ShortConvConfig) recurrent(index int) bool {
	return c.kernel > 0 && c.mask[index]
}

fn read_short_conv_config(g &Gguf, layers u32) !(ShortConvConfig, u32) {
	kernel := g.value[u32]('lfm2.shortconv.l_cache')!
	heads := g.value[[]i32]('lfm2.attention.head_count_kv')!
	if kernel < 2 || kernel > 32 || u32(heads.len) != layers
		|| !g.optional[bool]('lfm2.attention.causal', true)!
		|| g.optional[u32]('lfm2.decision.block_count', 0)! != 0 {
		return error('unsupported LFM2 convolution or attention configuration')
	}
	mut mask := []bool{len: heads.len}
	mut count := 0
	mut kv_heads := i32(0)
	for i, head_count in heads {
		if head_count < 0 || (head_count > 0 && kv_heads > 0 && head_count != kv_heads) {
			return error('LFM2 attention layers must use a consistent KV head count')
		}
		if head_count == 0 {
			mask[i] = true
			count++
		} else {
			kv_heads = head_count
		}
	}
	return ShortConvConfig{ kernel: int(kernel), mask: mask, count: count }, u32(kv_heads)
}

struct ShortConvLayer {
	in_proj  &WeightMatrix = unsafe { nil }
	out_proj &WeightMatrix = unsafe { nil }
	conv     []f32
}

fn load_short_conv(g &Gguf, prefix string, dim int, kernel int) !&ShortConvLayer {
	info := g.tensor_info(prefix + 'shortconv.conv.weight', [kernel, dim])!
	mut conv := []f32{len: kernel * dim}
	decode_weights(info.bytes(0, info.size)!, info.kind, mut conv)
	return &ShortConvLayer{
		in_proj:  g.matrix(prefix + 'shortconv.in_proj.weight', 3 * dim, dim)!
		out_proj: g.matrix(prefix + 'shortconv.out_proj.weight', dim, dim)!
		conv:     conv
	}
}

fn (layer &ShortConvLayer) project(input []f32, kernel int, mut state LayerState, mut backend Projector) ![]f32 {
	projection := backend.project(layer.in_proj, input)!
	dim := input.len
	mut gated := []f32{len: dim}
	for i in 0 .. dim {
		gated[i] = projection[i] * projection[2 * dim + i]
	}
	depthwise_convolve(mut gated, layer.conv, kernel, mut state.history)
	for i in 0 .. dim {
		gated[i] *= projection[dim + i]
	}
	return backend.project(layer.out_proj, gated)
}
