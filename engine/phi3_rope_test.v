module engine

import math

fn test_phi3_rope_uses_padded_capacity_and_scales_angles() {
	rope := Phi3Rope{
		original_context: 259
		amplitude:        1.25
		short_factors:    [f32(2), 4]
		long_factors:     [f32(3), 5]
	}
	assert rope.factors(256) == rope.short_factors
	assert rope.factors(257) == rope.long_factors
	cosine, sine := ggml_rope_angles(4, 100, 2, 12,
		amplitude:         rope.amplitude
		frequency_factors: rope.factors(257)
	)
	assert math.abs(cosine[0] - math.cosf(2) * 1.25) < 0.000001
	assert math.abs(sine[1] - math.sinf(0.12) * 1.25) < 0.000001
}

fn test_phi3_rope_cache_reuse_requires_matching_factors() ! {
	mut model := &Model{
		arch:      'phi3'
		config:    Config{
			layers:    1
			context:   512
			kv_size:   2
			phi3_rope: Phi3Rope{
				original_context: 256
				short_factors:    [f32(1)]
				long_factors:     [f32(2)]
			}
		}
		tokenizer: Tokenizer{ tokens: ['x'] }
	}
	defer { model.close() or { panic(err) } }
	mut batch := model.new_batch_context({
		0: 128
		1: 256
		2: 257
	})!
	defer { batch.close() }
	initial := batch.save_sequence(0)!
	batch.restore_sequence(2, initial)!
	mut source := batch.sequence(0)!
	source.position = 1
	source.cache.keys[0] = 5
	source.last_logits = [f32(8)]
	state := batch.save_sequence(0)!
	batch.copy_sequence(0, 1)!
	same_mode := batch.sequence(1)!
	assert same_mode.position == 1 && same_mode.cache.keys[0] == 5
	batch.restore_sequence(1, state)!
	if _ := batch.copy_sequence(0, 2) {
		assert false, 'copied incompatible Phi-3 keys'
	}
	if _ := batch.restore_sequence(2, state) {
		assert false, 'restored incompatible Phi-3 keys'
	}
	different_mode := batch.sequence(2)!
	assert different_mode.position == 0 && different_mode.cache.keys[0] == 0
}
