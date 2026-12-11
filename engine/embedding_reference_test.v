module engine

import crypto.sha256
import json2
import math
import os

struct EmbeddingReferenceCase {
	pooling string
	rows    [][]f32
}

struct EmbeddingReference {
	reference string
	file      string
	sha256    string
	prompt    string
	tokens    []int
	eog       []int
	cases     []EmbeddingReferenceCase
}

fn test_embeddings_match_pinned_cpu_reference() ! {
	fixture := os.join_path(@VMODROOT, 'tests', 'reference', 'embeddings.json')
	spec := json2.decode[EmbeddingReference](os.read_file(fixture)!)!
	assert spec.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	assert spec.cases.len == 4
	path := os.join_path(@VMODROOT, 'models', spec.file)
	bytes := os.read_bytes(path)!
	assert sha256.sum(bytes).hex() == spec.sha256
	mut model := open_model(path)!
	defer { model.close() or { panic(err) } }
	tokens := model.tokenize(spec.prompt, 64)!
	assert tokens == spec.tokens
	mut session := model.new_context(64)!
	defer { session.close() }
	logits := session.decode(tokens)!
	for frame in spec.cases {
		pooling := parse_embedding_pooling(frame.pooling)!
		rows := model.embed(tokens, pooling: pooling)!
		assert rows.len == frame.rows.len
		for i, row in rows {
			assert row.len == frame.rows[i].len
			for j, value in row {
				expected := frame.rows[i][j]
				assert math.abs(value - expected) <= 0.0001 + 0.0001 * math.abs(expected), '${frame.pooling} row ${i}, component ${j}'
			}
		}
	}
	default_rows := model.embed(tokens)!
	assert default_rows.len == tokens.len
	current := session.logits()!
	assert current == logits
}

fn test_embedding_normalization_modes() {
	mut raw := [f32(-3), 4, 0]
	normalize_embedding(mut raw, -1)
	assert raw == [f32(-3), 4, 0]
	mut max_scaled := raw.clone()
	normalize_embedding(mut max_scaled, 0)
	assert max_scaled == [f32(-24570), 32760, 0]
	for exponent in 1 .. 4 {
		mut row := raw.clone()
		normalize_embedding(mut row, exponent)
		mut norm := f64(0)
		for value in row {
			norm += math.pow(f64(math.abs(value)), f64(exponent))
		}
		assert math.abs(norm - 1) < 0.000001
	}
	mut zeros := [f32(0), 0]
	normalize_embedding(mut zeros, 2)
	assert zeros == [f32(0), 0]
}

fn test_symmetric_embedding_window_includes_both_endpoints() {
	start, end := symmetric_attention_bounds(3, 8, 4)
	assert start == 1 && end == 6
	first, first_end := symmetric_attention_bounds(0, 8, 4)
	assert first == 0 && first_end == 3
	last, last_end := symmetric_attention_bounds(7, 8, 4)
	assert last == 5 && last_end == 8
}

fn test_prompt_tokenizer_reserves_space_for_automatic_eos() ! {
	tokenizer := Tokenizer{
		bos:     2
		eos:     1
		add_bos: true
		add_eos: true
		vocab:   {
			'x': 3
		}
	}
	assert tokenizer.encode('x', 3)! == [2, 3, 1]
	assert tokenizer.encode_prompt('x', 2, add_bos: false)! == [3, 1]
	assert tokenizer.encode_prompt('x', 2, add_eos: false)! == [2, 3]
	if _ := tokenizer.encode('x', 2) {
		assert false, 'the EOS token also consumes a context position'
	}
}

fn test_embeddinggemma_matches_pinned_reference() ! {
	models := os.getenv('LLAMA_V_EMBEDDING_GEMMA_MODELS')
	if models == '' {
		return
	}
	backend := parse_backend(os.getenv_opt('LLAMA_V_EMBEDDING_BACKEND') or { 'cpu' })!
	full := compare_embeddinggemma('embeddinggemma', models, backend)!
	local := compare_embeddinggemma('embeddinggemma-swa4', models, backend)!
	// The shortened local window changes the representation of the same tokens.
	assert compare_embedding_vectors(full, local).cosine < 0.995
}

fn test_embeddinggemma_long_apple_cpu_reference() ! {
	$if macos {
		if os.getenv('LLAMA_V_EMBEDDING_GEMMA_LONG') != '1' {
			return
		}
		models := os.getenv('LLAMA_V_EMBEDDING_GEMMA_MODELS')
		if models != '' {
			compare_embeddinggemma('embeddinggemma-long', models, .cpu,
				context:       1024
				pooling_cases: 1
				max_error:     0.0025
			)!
		}
		models2 := os.getenv('LLAMA_V_EMBEDDING_GEMMA2_MODELS')
		if models2 != '' {
			options := EmbeddingReplayOptions{
				architecture:  'gemma-embedding2'
				context:       1024
				pooling_cases: 1
				max_error:     0.0025
			}
			compare_embeddinggemma('embeddinggemma2-long', models2, .cpu, options)!
			compare_embeddinggemma('embeddinggemma2-swa4-long', models2, .cpu, options)!
		}
	}
}

fn test_embeddinggemma2_matches_pinned_reference() ! {
	models := os.getenv('LLAMA_V_EMBEDDING_GEMMA2_MODELS')
	if models == '' {
		return
	}
	backend := parse_backend(os.getenv_opt('LLAMA_V_EMBEDDING_BACKEND') or { 'cpu' })!
	options := EmbeddingReplayOptions{
		architecture: 'gemma-embedding2'
		min_cosine:   0.994
		max_error:    0.12
		pooled_error: 0.05
	}
	full := compare_embeddinggemma('embeddinggemma2', models, backend, options)!
	local := compare_embeddinggemma('embeddinggemma2-swa4', models, backend,
		EmbeddingReplayOptions{ ...options, min_cosine: 0.97, max_error: 0.24 })!
	assert compare_embedding_vectors(full, local).cosine < 0.995
}

fn test_embeddinggemma2_resolves_local_and_global_head_shapes() ! {
	g := Gguf{
		meta: {
			'gemma-embedding2.attention.head_count':             Metadata(u32(4))
			'gemma-embedding2.attention.head_count_kv':          [u32(2), 1]
			'gemma-embedding2.attention.key_length':             u32(512)
			'gemma-embedding2.attention.key_length_swa':         u32(256)
			'gemma-embedding2.attention.value_length_swa':       u32(256)
			'gemma-embedding2.attention.sliding_window_pattern': [true, false]
			'gemma-embedding2.rope.dimension_count_swa':         u32(256)
			'gemma-embedding2.embedding_length_per_layer_input': u32(512)
			'gemma-embedding2.embedding_length_out':             u32(768)
		}
	}
	shape := read_gemma_embedding2_config(&g, 512, 2)!
	config := Config{ embedding_gemma2: shape }
	local := config.encoder_attention(0)
	global := config.encoder_attention(1)
	assert local.q_size == 1024 && local.kv_heads == 2 && local.kv_size == 512
	assert global.q_size == 2048 && global.kv_heads == 1 && global.kv_size == 512
	assert local.rope_width == 256 && global.rope_width == 512
	assert shape.output_width == 768 && shape.max_query == 2048
}

@[params]
struct EmbeddingReplayOptions {
	architecture  string = 'gemma-embedding'
	context       int    = 64
	pooling_cases int    = 4
	min_cosine    f64    = 0.9985
	max_error     f64    = 0.06
	pooled_error  f64    = 0.06
}

fn compare_embeddinggemma(name string, models string, backend Backend, options EmbeddingReplayOptions) ![]f32 {
	fixture := os.join_path(@VMODROOT, 'tests', 'reference', name + '.json')
	spec := json2.decode[EmbeddingReference](os.read_file(fixture)!)!
	assert spec.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	assert spec.cases.len == options.pooling_cases
	mut model := open_model(os.join_path(models, spec.file), backend: backend)!
	defer { model.close() or { panic(err) } }
	assert model.architecture() == options.architecture
	assert model.mappings.len == 1
	mapping := model.mappings[0]
	assert mapping.size <= max_int
	assert sha256.sum(unsafe { mapping.data.vbytes(int(mapping.size)) }).hex() == spec.sha256
	tokens := model.tokenize(spec.prompt, options.context)!
	without_eos := model.tokenize(spec.prompt, options.context, add_eos: false)!
	assert tokens == spec.tokens
	assert without_eos == spec.tokens[..spec.tokens.len - 1]
	mut eog := []int{}
	for id in 0 .. model.tokenizer.tokens.len {
		if model.is_end(id) {
			eog << id
		}
	}
	assert eog == spec.eog
	mut mean := []f32{}
	for frame in spec.cases {
		pooling := parse_embedding_pooling(frame.pooling)!
		rows := model.embed(spec.tokens, pooling: pooling)!
		assert rows.len == frame.rows.len
		mut min_cosine := f64(1)
		mut max_relative_error := f64(0)
		for i, row in rows {
			assert row.len == 768 && row.len == frame.rows[i].len
			error := compare_embedding_vectors(row, frame.rows[i])
			min_cosine = math.min(min_cosine, error.cosine)
			max_relative_error = math.max(max_relative_error, error.relative_error)
		}
		eprintln('${name} ${frame.pooling}: cosine >= ${min_cosine}, relative L2 error <= ${max_relative_error}')
		error_limit := if pooling == .none {
			options.max_error
		} else {
			math.min(options.max_error, options.pooled_error)
		}
		assert min_cosine >= options.min_cosine && max_relative_error <= error_limit
		if pooling == .mean {
			mean = rows[0]
		}
	}
	return mean
}

struct EmbeddingComparison {
	cosine         f64
	relative_error f64
}

fn compare_embedding_vectors(actual []f32, expected []f32) EmbeddingComparison {
	mut dot := f64(0)
	mut actual_norm := f64(0)
	mut expected_norm := f64(0)
	mut error := f64(0)
	for i, item in actual {
		a, b := f64(item), f64(expected[i])
		delta := a - b
		dot += a * b
		actual_norm += a * a
		expected_norm += b * b
		error += delta * delta
	}
	return EmbeddingComparison{
		cosine:         dot / math.sqrt(actual_norm * expected_norm)
		relative_error: math.sqrt(error / expected_norm)
	}
}
