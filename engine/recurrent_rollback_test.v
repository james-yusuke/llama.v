module engine

import vtl

fn rollback_test_matrix(values []f32, columns int) !&WeightMatrix {
	rows := values.len / columns
	return &WeightMatrix{
		rows:  rows
		cols:  columns
		dense: vtl.from_array(values, [rows, columns])!
	}
}

fn rollback_test_model(delta_model bool) !&Model {
	unit := rollback_test_matrix([f32(1), 0, 0, 1], 2)!
	query := if delta_model {
		rollback_test_matrix([f32(1), 0, 0, 1, 0.5, 0, 0, 0.5], 2)!
	} else {
		unit
	}
	input := rollback_test_matrix([f32(1), 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0], 2)!
	gate := rollback_test_matrix([f32(0.5), -0.25], 2)!
	embedding := rollback_test_matrix([f32(1), 0.5, 0, 1, 0.75, -1, -1, 0.25], 2)!
	norm := [f32(1), 1]
	ffn := DenseFfn{ gate: unit, up: unit, down: unit }
	c := Config{
		dim:        2
		hidden:     2
		heads:      1
		kv_heads:   1
		head_size:  2
		q_size:     2
		kv_size:    2
		layers:     2
		context:    16
		epsilon:    0.00001
		rope_base:  10000
		rope_width: 2
		delta:      if delta_model {
			DeltaConfig{ interval: 2, kernel: 2, head_size: 2, value_heads: 1, key_heads: 1 }
		} else {
			DeltaConfig{}
		}
		short_conv: if delta_model {
			ShortConvConfig{}
		} else {
			ShortConvConfig{ kernel: 3, mask: [true, false], count: 1 }
		}
	}
	return &Model{
		arch:       if delta_model { 'qwen35' } else { 'lfm2' }
		config:     c
		tokenizer:  Tokenizer{ tokens: ['a', 'b', 'c', 'd'] }
		embedding:  embedding
		classifier: embedding
		norm:       norm
		rope_freq:  c.rope_frequencies()
		options:    ModelOptions{}
		layers:     [
			Layer{
				attn_norm:  norm
				ffn_norm:   norm
				ffn:        ffn
				delta:      &DeltaLayer{
					qkv:   input
					gate:  unit
					alpha: gate
					beta:  gate
					out:   unit
					conv:  []f32{len: 12, init: f32(0.5)}
					norm:  norm
					dt:    [f32(0.25)]
					a:     [f32(-0.75)]
				}
				short_conv: &ShortConvLayer{
					in_proj:  input
					out_proj: unit
					conv:     [f32(0.25), 0.75, 0.5, 0.25, 0.75, 0.5]
				}
			},
			Layer{
				attn_norm: norm
				attention: AttentionWeights{ wq: query, wk: unit, wv: unit, wo: unit, q_norm: norm, k_norm: norm }
				ffn_norm:  norm
				ffn:       ffn
			},
		]
	}
}

fn check_recurrent_chunk_rollback(delta_model bool) ! {
	mut model := rollback_test_model(delta_model)!
	defer { model.close() or { panic(err) } }
	mut context := model.new_context(16, recurrent_rollback_slots: 3)!
	defer { context.close() }
	mut reference := model.new_context(16)!
	defer { reference.close() }
	mut restored := model.new_context(16, recurrent_rollback_slots: 3)!
	defer { restored.close() }
	context.decode([0, 1, 2, 3])!
	reference.decode([0, 1])!
	context.rollback_recurrent(2)!
	assert context.snapshot_cache(2) == reference.snapshot_cache(2)
	if _ := context.logits() {
		assert false, 'logits from removed tokens must be discarded'
	}
	mut refused := false
	context.rollback_recurrent(1) or { refused = true }
	assert refused
	state := context.save_state()!
	restored.restore_state(state)!
	assert restored.snapshot_cache(2) == reference.snapshot_cache(2)
	expected := reference.decode([3, 1])!
	continued := context.decode([3, 1])!
	from_disk := restored.decode([3, 1])!
	assert continued == expected && from_disk == expected
	context.decode([0, 1, 2, 3, 0])!
	refused = false
	context.rollback_recurrent(1) or { refused = true }
	assert refused

	c := model.config
	attention, recurrent := c.cache_elements()
	budget := u64(2 * attention * 16 + recurrent) * sizeof(f32) + c.rollback_bytes(3, 16)
	if _ := new_cache(c, 16, budget - 1, rollback_slots: 3) {
		assert false, 'the rollback buffers must be included in the cache budget'
	}
}

fn test_recurrent_chunk_rollback_and_snapshot_roundtrip() ! {
	check_recurrent_chunk_rollback(true)!
	check_recurrent_chunk_rollback(false)!
}
