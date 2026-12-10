module engine

import math
import os

fn test_speculative_sampling_keeps_the_rng_and_history_in_step() ! {
	path := os.join_path(@VMODROOT, 'models', 'stories260K.gguf')
	mut model := open_model(path)!
	defer { model.close() or { panic(err) } }
	prompt := model.tokenize('Once upon a time', 64)!
	mut target := model.new_context(64)!
	defer { target.close() }
	mut ordinary := model.new_context(64)!
	defer { ordinary.close() }
	mut logits := ordinary.decode(prompt)!
	target.decode(prompt)!
	options := SamplerOptions{
		temperature:    0.8
		top_k:          10
		top_p:          0.9
		repeat_penalty: 1.1
		seed:           42
	}
	mut sequential_sampler := new_sampler(options)!
	mut speculative_sampler := new_sampler(options)!
	for id in prompt {
		sequential_sampler.accept(id)
		speculative_sampler.accept(id)
	}
	mut expected := []int{}
	for _ in 0 .. 6 {
		id := sequential_sampler.sample(logits)!
		assert !model.tokenizer.is_end(id)
		expected << id
		sequential_sampler.accept(id)
		logits = ordinary.decode([id])!
	}
	first := target.verify_draft(expected[..3], mut speculative_sampler)!
	assert first.tokens == expected[..4]
	assert first.accepted == 3
	wrong := (expected[5] + 1) % model.tokenizer.tokens.len
	second := target.verify_draft([expected[4], wrong], mut speculative_sampler)!
	assert second.tokens == expected[4..]
	assert second.accepted == 1
	after := target.logits()!
	assert after == logits
	assert speculative_sampler.history == sequential_sampler.history
	assert speculative_sampler.draw.next == sequential_sampler.draw.next
}

fn test_verification_stops_at_eog_and_restores_after_sampling_error() ! {
	path := os.join_path(@VMODROOT, 'models', 'stories260K.gguf')
	mut model := open_model(path)!
	defer { model.close() or { panic(err) } }
	mut target := model.new_context(12)!
	defer { target.close() }
	target.decode([1, 403])!
	checkpoint := target.save_state()!
	mut invalid := new_sampler(
		logit_bias: {
			model.tokenizer.tokens.len: f32(1)
		}
	)!
	if _ := target.verify_draft([407, 261], mut invalid) {
		assert false, 'a logit bias outside the vocabulary should fail'
	}
	after_failure := target.save_state()!
	assert checkpoint == after_failure
	eog := model.tokenizer.end_tokens.keys()[0]
	mut stop := new_sampler(
		logit_bias: {
			eog: f32(1e6)
			403: f32(math.inf(-1))
		}
	)!
	result := target.verify_draft([eog, 407], mut stop)!
	assert result.ended
	assert result.tokens == [eog]
	assert result.accepted == 0
	after_eog := target.save_state()!
	assert checkpoint == after_eog
}
