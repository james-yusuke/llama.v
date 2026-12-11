module engine

import crypto.sha256
import json2
import math
import os

struct LoraFixtureAdapter {
	file   string
	sha256 string
}

struct LoraFixtureCase {
	name   string
	frames [][]f32
}

struct LoraFixture {
	reference string
	file      string
	sha256    string
	prompt    string
	replay    []int
	adapters  []LoraFixtureAdapter
	tokens    []int
	stride    int
	cases     []LoraFixtureCase
}

fn lora_fixture(name string) !LoraFixture {
	path := os.join_path(@VMODROOT, 'tests', 'reference', '${name}.json')
	fixture := json2.decode[LoraFixture](os.read_file(path)!)!
	assert fixture.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	return fixture
}

fn lora_file(name string) string {
	return os.join_path(@VMODROOT, 'tests', 'reference', 'adapters', name)
}

fn lora_fixture_backend() Backend {
	return if os.getenv('LLAMA_V_LORA_VULKAN') == '1' { Backend.vulkan } else { Backend.cpu }
}

fn check_lora_logits(fixture_name string, tolerance f32) ! {
	fixture := lora_fixture(fixture_name)!
	assert fixture.cases.len == if fixture_name == 'lora' { 6 } else { 2 }
	path := os.join_path(@VMODROOT, 'models', fixture.file)
	assert sha256.sum(os.read_bytes(path)!).hex() == fixture.sha256
	mut model := open_model(path, backend: lora_fixture_backend())!
	defer { model.close() or { panic(err) } }
	mut all := []LoraSelection{}
	for i, spec in fixture.adapters {
		adapter_path := lora_file(spec.file)
		assert sha256.sum(os.read_bytes(adapter_path)!).hex() == spec.sha256
		adapter := model.load_lora(adapter_path)!
		all << LoraSelection{ adapter: adapter, scale: if i == 0 { f32(0.6) } else { f32(-0.35) } }
	}
	tokens := model.tokenize(fixture.prompt, 256)!
	assert tokens == fixture.tokens
	for case in fixture.cases {
		selection := match case.name {
			'base', 'switch' { []LoraSelection{} }
			'positive' { all[..1] }
			'negative', 'invocation' { all[1..] }
			'combined' { all }
			else { return error('unknown fixture case ${case.name}') }
		}
		mut context := model.new_context(tokens.len + fixture.replay.len, loras: selection)!
		defer { context.close() }
		mut actual := if case.name == 'invocation' {
			context.decode_prompt(tokens, selection)!
		} else {
			context.decode(tokens)!
		}
		for frame, expected in case.frames {
			assert expected.len == (actual.len + fixture.stride - 1) / fixture.stride
			mut max_error := f32(0)
			for i, value in expected {
				max_error = math.max(max_error, f32(math.abs(actual[i * fixture.stride] - value)))
			}
			assert max_error <= tolerance, '${fixture_name}/${case.name} frame ${frame} maximum logit error ${max_error}'
			if frame < fixture.replay.len {
				if case.name == 'switch' {
					context.set_loras([all[frame]])!
				}
				actual = context.decode([fixture.replay[frame]])!
			}
		}
	}
}

fn test_dense_lora_matches_pinned_cpu_reference() ! {
	check_lora_logits('lora', 0.003)!
}

fn test_selected_moe_expert_lora_matches_pinned_cpu_reference() ! {
	if os.getenv('LLAMA_V_EXTENDED_PARITY') == '1' {
		check_lora_logits('lora-moe', 0.2)!
	}
}

fn test_lora_context_state_and_batch_use_matching_selections() ! {
	path := os.join_path(@VMODROOT, 'models', 'stories260K.gguf')
	mut model := open_model(path)!
	defer { model.close() or { panic(err) } }
	adapter := model.load_lora(lora_file('stories-lora-a.gguf'))!
	options := ContextOptions{ loras: [LoraSelection{ adapter: adapter, scale: 0.6 }] }
	mut source := model.new_context(8, options)!
	defer { source.close() }
	mut restored := model.new_context(8, options)!
	defer { restored.close() }
	mut bare := model.new_context(8)!
	defer { bare.close() }
	mut different := model.new_context(8, loras: [LoraSelection{ adapter: adapter, scale: -0.6 }])!
	defer { different.close() }
	input := [1, 403]
	first := source.decode(input)!
	unadapted := bare.decode(input)!
	assert first != unadapted
	payload := source.save_state()!
	mut mismatches := [bare, different]
	for mut mismatch in mismatches {
		mismatch.restore_state(payload) or {
			assert err.msg().contains('different GGUF model or LoRA selection')
			continue
		}
		assert false, 'restored a snapshot using different adapters'
	}
	restored.restore_state(payload)!
	next := source.decode([407])!
	resumed := restored.decode([407])!
	assert next == resumed
	mut batch := model.new_batch_context({
		0: 8
		1: 8
	}, options)!
	defer { batch.close() }
	outputs := batch.decode([
		BatchToken{ sequence_id: 0, token_id: input[0] },
		BatchToken{ sequence_id: 1, token_id: 1 },
		BatchToken{ sequence_id: 0, token_id: input[1], output: true },
	])!
	assert outputs.len == 1
	assert outputs[0].logits == first
	batch.set_loras([])!
	batch_after_switch := batch.decode([BatchToken{ sequence_id: 0, token_id: 407, output: true }])!
	mut direct := model.new_context(8, options)!
	defer { direct.close() }
	direct.decode(input)!
	direct.set_loras([])!
	manual := direct.decode([407])!
	assert batch_after_switch[0].logits == manual
}

fn test_activated_lora_uses_only_the_last_matching_invocation() ! {
	path := os.join_path(@VMODROOT, 'models', 'stories260K.gguf')
	mut model := open_model(path)!
	defer { model.close() or { panic(err) } }
	adapter := model.load_lora(lora_file('stories-lora-b.gguf'))!
	assert adapter.invocation_tokens() == [407, 261]
	selection := [LoraSelection{ adapter: adapter }]
	input := [1, 407, 261, 378, 407, 261, 378]
	mut automatic := model.new_context(8)!
	defer { automatic.close() }
	mut manual := model.new_context(8)!
	defer { manual.close() }
	expected_missing := manual.decode([1, 403])!
	missing := automatic.decode_prompt([1, 403], selection)!
	assert missing == expected_missing
	automatic.reset()!
	manual.reset()!
	manual.decode(input[..4])!
	manual.set_loras(selection)!
	expected := manual.decode(input[4..])!
	actual := automatic.decode_prompt(input, selection)!
	assert actual == expected
}

fn test_rejected_lora_does_not_consume_model_budget() ! {
	path := os.join_path(@VMODROOT, 'models', 'stories260K.gguf')
	a := lora_file('stories-lora-a.gguf')
	mapped_bytes := u64(os.file_size(path) + os.file_size(a))
	mut model := open_model(path, max_model_bytes: mapped_bytes)!
	defer { model.close() or { panic(err) } }
	wrong := Gguf{
		tensors: {
			'output.weight.lora_a': TensorInfo{ shape: [63, 2] }
			'output.weight.lora_b': TensorInfo{ shape: [2, 512] }
		}
	}
	if _ := model.read_lora_weights(&wrong) {
		assert false, 'loaded a LoRA matrix with the wrong shape'
	} else {
		assert err.msg().contains('invalid shape')
	}
	adapter := model.load_lora(a)!
	if second := model.load_lora(lora_file('stories-lora-b.gguf')) {
		assert false, 'loaded adapter ${second.alpha} past the mapping budget'
	} else {
		assert err.msg().contains('remaining model budget')
	}
	mut other := open_model(path)!
	defer { other.close() or { panic(err) } }
	if _ := other.load_lora(lora_file('loggenix-expert-lora.gguf')) {
		assert false, 'loaded a LoRA adapter targeting a different architecture'
	} else {
		assert err.msg().contains('architecture does not match')
	}
	if mut misplaced := other.new_context(8, loras: [LoraSelection{ adapter: adapter }]) {
		misplaced.close()
		assert false, 'connected an adapter to a foreign model'
	} else {
		assert err.msg().contains('not loaded by this model')
	}
}
