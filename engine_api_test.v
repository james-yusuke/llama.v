module main

import engine
import os
import rand

fn test_public_contexts_can_decode_independently() ! {
	mut model := engine.open_model(os.join_path(@VMODROOT, 'models', 'stories260K.gguf'))!
	defer { model.close() or { panic(err) } }
	tokens := model.tokenize('Once upon a time', 32)!
	without_bos := model.tokenize('Once upon a time', 32, add_bos: false)!
	assert without_bos == tokens[1..]
	mut first := model.new_context(16)!
	defer { first.close() }
	mut second := model.new_context(16)!
	defer { second.close() }
	want := first.decode(tokens)!
	second.decode(tokens[..2])!
	segmented := second.decode(tokens[2..])!
	assert segmented == want

	mut refused := false
	model.close() or { refused = true }
	assert refused

	next := engine.sample(mut want.clone(), 0)!
	first.decode([next])!
	second.reset()!
	reset := second.decode(tokens)!
	assert reset == want

	mut invalid := false
	second.decode([next, -1]) or {
		invalid = true
		[]f32{}
	}
	assert invalid
	first.reset()!
	first.decode(tokens)!
	expected := first.decode([next])!
	actual := second.decode([next])!
	assert actual == expected

	first.close()
	second.close()
	model.close()!
	mut closed := false
	model.new_context(16) or {
		closed = true
		second
	}
	assert closed
}

fn test_batch_logits_match_the_requested_token_positions() ! {
	mut model := engine.open_model(os.join_path(@VMODROOT, 'models', 'stories260K.gguf'))!
	defer { model.close() or { panic(err) } }
	tokens := model.tokenize('Once upon a time', 16)!
	mut separate := model.new_context(16)!
	defer { separate.close() }
	mut batch := model.new_context(16)!
	defer { batch.close() }
	batch.decode(tokens[..1])!
	mut rejected := false
	batch.decode_batch(tokens[1..], [true]) or {
		assert err.msg().contains('one entry per token')
		rejected = true
		[]engine.BatchLogits{}
	}
	assert rejected
	mut mask := []bool{len: tokens.len - 1}
	mask[0] = true
	mask[mask.len - 2] = true
	outputs := batch.decode_batch(tokens[1..], mask)!
	assert outputs.len == 2
	mut step := 0
	for i, token in tokens {
		logits := separate.decode([token])!
		if i > 0 && mask[i - 1] {
			assert outputs[step].position == i
			assert outputs[step].logits == logits
			step++
		}
	}
	assert batch.logits()! == separate.logits()!
	batch.reset()!
	without_outputs := batch.decode_batch(tokens, []bool{len: tokens.len})!
	assert without_outputs.len == 0
	assert batch.logits()! == separate.logits()!
}

fn check_interleaved_sequences(file string, backend engine.Backend) ! {
	mut model := engine.open_model(os.join_path(@VMODROOT, 'models', file), backend: backend)!
	defer { model.close() or { panic(err) } }
	first_tokens := model.tokenize('Once upon a time', 16)!
	second_tokens := model.tokenize('A different story', 16)!
	mut first := model.new_context(16)!
	defer { first.close() }
	mut second := model.new_context(16)!
	defer { second.close() }
	mut batch := model.new_batch_context({
		7:  16
		42: 16
	})!
	defer { batch.close() }
	mut rejected := false
	batch.decode([engine.BatchToken{ sequence_id: 7, token_id: first_tokens[0] },
		engine.BatchToken{ sequence_id: 8, token_id: first_tokens[0] }]) or {
		assert err.msg().contains('unknown sequence ID')
		rejected = true
		[]engine.SequenceLogits{}
	}
	assert rejected
	mut tokens := []engine.BatchToken{}
	for i in 0 .. 3 {
		tokens << engine.BatchToken{ sequence_id: 7, token_id: first_tokens[i], output: true }
		tokens << engine.BatchToken{ sequence_id: 42, token_id: second_tokens[i], output: true }
	}
	outputs := batch.decode(tokens)!
	assert outputs.len == tokens.len
	for i in 0 .. 3 {
		want_first := first.decode([first_tokens[i]])!
		want_second := second.decode([second_tokens[i]])!
		assert outputs[2 * i].position == i && outputs[2 * i].sequence_id == 7
		assert outputs[2 * i].logits == want_first
		assert outputs[2 * i + 1].position == i && outputs[2 * i + 1].sequence_id == 42
		assert outputs[2 * i + 1].logits == want_second
	}
	state := batch.save_sequence(7)!
	keep := batch.sequence_logits(42)!
	batch.reset_sequence(7)!
	batch.restore_sequence(7, state)!
	assert batch.sequence_logits(7)! == first.logits()!
	assert batch.sequence_logits(42)! == keep
	first_last := first.decode([first_tokens[0]])!
	second_last := second.decode([second_tokens[0]])!
	continued := batch.decode([
		engine.BatchToken{ sequence_id: 42, token_id: second_tokens[0], output: true },
		engine.BatchToken{ sequence_id: 7, token_id: first_tokens[0], output: true },
	])!
	assert continued[0].logits == second_last && continued[0].position == 3
	assert continued[1].logits == first_last && continued[1].position == 3
	batch.copy_sequence(7, 42)!
	assert batch.sequence_logits(42)! == first_last
	next := first.decode([second_tokens[1]])!
	fork := batch.decode([engine.BatchToken{ sequence_id: 42, token_id: second_tokens[1], output: true }])!
	assert fork[0].logits == next && fork[0].position == 4
	assert batch.sequence_logits(7)! == first_last
}

fn test_batch_context_keeps_sequences_independent() ! {
	check_interleaved_sequences('stories260K.gguf', .cpu)!
	if os.getenv('LLAMA_V_LFM2_PARITY') == '1' {
		check_interleaved_sequences('LFM2-350M-Q4_0.gguf', .cpu)!
	}
	if os.getenv('LLAMA_V_TEST_VULKAN') == '1' {
		check_interleaved_sequences('stories260K.gguf', .vulkan)!
	}
}

fn test_batch_cache_copy_and_rejected_edits() ! {
	mut model := engine.open_model(os.join_path(@VMODROOT, 'models', 'stories260K.gguf'))!
	defer { model.close() or { panic(err) } }
	mut batch := model.new_batch_context({
		0: 8
		1: 8
	})!
	defer { batch.close() }
	tokens := model.tokenize('Once upon a time', 8)!
	batch.decode(tokens.map(engine.BatchToken{ token_id: it }))!
	batch.shift_sequence_positions(0, 2, -1, 3)!
	batch.copy_sequence(0, 1)!
	first_copy := batch.save_sequence(0)!
	second_copy := batch.save_sequence(1)!
	assert first_copy == second_copy
	mut rejects := 0
	batch.shift_sequence_positions(0, 2, -1, int(max_i32)) or { rejects++ }
	batch.divide_sequence_positions(1, -1, -1, 0) or { rejects++ }
	assert rejects == 2
	first_after := batch.save_sequence(0)!
	second_after := batch.save_sequence(1)!
	assert first_after == first_copy && second_after == second_copy
	frames := batch.decode([
		engine.BatchToken{ sequence_id: 1, token_id: tokens[1], output: true },
		engine.BatchToken{ sequence_id: 0, token_id: tokens[1], output: true },
	])!
	assert frames[0].position == tokens.len + 3
	assert frames[0].position == frames[1].position && frames[0].logits == frames[1].logits
	batch.shift_sequence_positions(1, frames[0].position, -1, int(max_i32) - 1 - frames[0].position)!
	before := batch.save_sequence(0)!
	if _ := batch.decode([engine.BatchToken{ sequence_id: 0, token_id: tokens[2] },
		engine.BatchToken{ sequence_id: 1, token_id: tokens[2] }]) {
		assert false, 'an exhausted position range must reject the entire batch'
	}
	after := batch.save_sequence(0)!
	assert after == before
	batch.keep_sequence(0)!
	first, last := batch.sequence_position_range(1)!
	assert first == -1 && last == -1
	batch.decode([engine.BatchToken{ sequence_id: 1, token_id: tokens[0] }])!
}

fn test_shared_cache_releases_cells_only_when_the_last_sequence_leaves() ! {
	mut model := engine.open_model(os.join_path(@VMODROOT, 'models', 'stories260K.gguf'))!
	defer { model.close() or { panic(err) } }
	mut batch := model.new_shared_batch_context({
		0: 8
		1: 8
		2: 8
	}, 5)!
	defer { batch.close() }
	tokens := model.tokenize('Once upon a time', 8)!
	batch.decode(tokens[..3].map(engine.BatchToken{ token_id: it, shared_with: [1] }))!
	primary := batch.save_sequence(0)!
	secondary := batch.save_sequence(1)!
	assert primary == secondary
	batch.share_sequence_range(0, 2, 1, 3)!
	if _ := batch.sequence_logits(2) {
		assert false, 'a copied range alone has no decoded logits'
	}
	partial := batch.save_sequence(2)!
	batch.reset_sequence(0)!
	if _ := batch.decode(tokens[..3].map(engine.BatchToken{ token_id: it })) {
		assert false, 'resetting one owner must leave the other members intact'
	}
	batch.decode([
		engine.BatchToken{ sequence_id: 1, token_id: tokens[3], output: true },
		engine.BatchToken{ sequence_id: 2, token_id: tokens[3], output: true },
	])!
	if _ := batch.restore_sequence(0, partial) {
		assert false, 'restoring a snapshot must reserve its independent cells'
	}
	first, last := batch.sequence_position_range(0)!
	assert first == -1 && last == -1
	batch.keep_sequence(2)!
	batch.restore_sequence(0, partial)!
	restored := batch.save_sequence(0)!
	assert restored == partial

	mut independent := model.new_batch_context({
		0: 8
	})!
	defer { independent.close() }
	independent.restore_sequence(0, partial)!
	batch.reset_sequence(2)!
	input := [engine.BatchToken{ token_id: tokens[4], output: true }]
	expected := independent.decode(input)!
	actual := batch.decode(input)!
	assert actual[0].position == 3 && actual[0].logits == expected[0].logits

	batch.reset_sequence(0)!
	batch.decode(tokens[..2].map(engine.BatchToken{ token_id: it, shared_with: [1] }))!
	batch.decode([
		engine.BatchToken{ sequence_id: 0, token_id: tokens[2] },
		engine.BatchToken{ sequence_id: 1, token_id: tokens[3] },
	])!
	primary_only := batch.save_sequence(0)!
	independent.restore_sequence(0, primary_only)!
	primary_next := independent.decode(input)!
	shared_next := batch.decode([engine.BatchToken{ token_id: tokens[4], output: true, shared_with: [1] }])!
	assert shared_next[0].logits == primary_next[0].logits
	assert batch.sequence_logits(1)! == primary_next[0].logits
}

fn test_batch_context_checks_the_combined_cache_budget() ! {
	mut model := engine.open_model(os.join_path(@VMODROOT, 'models', 'stories260K.gguf'),
		max_cache_bytes: 4096
	)!
	defer { model.close() or { panic(err) } }
	capacity := int(model.max_cache_positions())
	assert capacity > 0
	mut rejected := false
	if mut batch := model.new_batch_context({
		0: capacity
		1: capacity
	}) {
		batch.close()
	} else {
		assert err.msg().contains('cache budget')
		rejected = true
	}
	assert rejected
}

fn check_state_round_trip(file string, prompt string) ! {
	path := os.join_path(@VMODROOT, 'models', file)
	mut model := engine.open_model(path)!
	defer { model.close() or { panic(err) } }
	tokens := model.tokenize(prompt, 32)!
	mut original := model.new_context(32)!
	defer { original.close() }
	mut borrowed := original.decode(tokens)!
	initial := borrowed.clone()
	borrowed[0] += 1
	snapshot := original.save_state()!
	next := engine.sample(mut initial.clone(), 0)!
	want := original.decode([next])!

	mut reopened := engine.open_model(path)!
	defer { reopened.close() or { panic(err) } }
	mut resumed := reopened.new_context(48)!
	defer { resumed.close() }
	resumed.restore_state(snapshot)!
	assert resumed.logits()! == initial
	mut corrupt := snapshot.clone()
	corrupt[corrupt.len - 1] ^= 1
	mut rejected := false
	resumed.restore_state(corrupt) or {
		assert err.msg().contains('checksum')
		rejected = true
	}
	assert rejected
	actual := resumed.decode([next])!
	assert actual == want

	mut short := reopened.new_context(tokens.len - 1)!
	defer { short.close() }
	rejected = false
	short.restore_state(snapshot) or {
		assert err.msg().contains('capacity')
		rejected = true
	}
	assert rejected
	short.save_state()!
}

fn test_context_state_survives_model_reopen_and_capacity_change() ! {
	check_state_round_trip('stories260K.gguf', 'Once upon a time')!
}

fn test_context_snapshot_checks_the_model_files() ! {
	path := os.join_path(@VMODROOT, 'models', 'stories260K.gguf')
	modified := os.join_path(os.temp_dir(), 'llama-v-model-${rand.uuid_v4()}.gguf')
	mut bytes := os.read_bytes(path)!
	// Trailing padding changes the source identity while retaining the tensor layout.
	bytes << u8(0)
	os.write_file_array(modified, bytes)!
	defer { os.rm(modified) or { panic(err) } }

	mut source := engine.open_model(path)!
	defer { source.close() or { panic(err) } }
	mut origin := source.new_context(8)!
	defer { origin.close() }
	snapshot := origin.save_state()!
	mut other := engine.open_model(modified)!
	defer { other.close() or { panic(err) } }
	mut context := other.new_context(8)!
	defer { context.close() }
	mut rejected := false
	context.restore_state(snapshot) or {
		assert err.msg().contains('different GGUF model')
		rejected = true
	}
	assert rejected
}

fn test_context_snapshot_restores_recurrent_state() ! {
	if os.getenv('LLAMA_V_LFM2_PARITY') == '1' {
		check_state_round_trip('LFM2-350M-Q4_0.gguf', '<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n')!
	}
	if os.getenv('LLAMA_V_EXTENDED_PARITY') == '1' {
		check_state_round_trip('Qwen3.5-0.8B-Q4_0.gguf', '<|im_start|>user\nこんにちは<|im_end|>\n<|im_start|>assistant\n<think>\n')!
	}
}
