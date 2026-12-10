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
