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
