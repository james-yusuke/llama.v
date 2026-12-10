module engine

import math
import os

fn test_draft_model_reconciles_a_replacement_and_mixes_with_ordinary_decode() ! {
	path := os.join_path(@VMODROOT, 'models', 'stories260K.gguf')
	mut target_model := open_model(path)!
	defer { target_model.close() or { panic(err) } }
	mut draft_model := open_model(path)!
	defer { draft_model.close() or { panic(err) } }
	prompt := target_model.tokenize('Once upon a time', 64)!
	mut target := target_model.new_context(64)!
	defer { target.close() }
	mut ordinary := target_model.new_context(64)!
	defer { ordinary.close() }
	mut initial := target.decode(prompt)!
	predicted := sample(mut initial, 0)!
	mut logits := ordinary.decode(prompt)!
	mut draft := draft_model.new_draft_context(target, prompt)!
	defer { draft.close() }
	options := SamplerOptions{
		repeat_penalty: 1.05
		logit_bias:     {
			predicted: f32(math.inf(-1))
		}
	}
	mut target_sampler := new_sampler(options)!
	mut ordinary_sampler := new_sampler(options)!
	for id in prompt {
		target_sampler.accept(id)
		ordinary_sampler.accept(id)
	}
	first := draft.step(mut target, mut target_sampler, max_output_tokens: 4)!
	assert first.proposed == 3
	assert first.accepted == 0
	assert first.tokens.len == 1
	expected := ordinary_sampler.sample(logits)!
	assert first.tokens == [expected]
	ordinary_sampler.accept(expected)
	logits = ordinary.decode([expected])!
	next := target_sampler.sample(target.logits()!)!
	target_sampler.accept(next)
	target.decode([next])!
	draft.advance([next])!
	ordinary_next := ordinary_sampler.sample(logits)!
	assert next == ordinary_next
	ordinary_sampler.accept(next)
	logits = ordinary.decode([next])!
	second := draft.step(mut target, mut target_sampler, max_output_tokens: 3)!
	assert second.proposed <= 2
	for id in second.tokens {
		baseline := ordinary_sampler.sample(logits)!
		assert id == baseline
		ordinary_sampler.accept(id)
		if !target_model.is_end(id) {
			logits = ordinary.decode([id])!
		}
	}
	current := target.logits()!
	assert current == logits
}

fn test_draft_with_a_grammar_rolls_back_both_contexts_and_the_grammar() ! {
	path := os.join_path(@VMODROOT, 'models', 'stories260K.gguf')
	mut model := open_model(path)!
	defer { model.close() or { panic(err) } }
	prompt := model.tokenize('Once upon a time', 64)!
	mut target := model.new_context(64)!
	defer { target.close() }
	mut logits := target.decode(prompt)!
	first := sample(mut logits, 0)!
	second := (first + 1) % logits.len
	mut grammar := model.new_grammar('root ::= <[${first}]> <[${second}]>', 'root')!
	mut blocked := new_sampler(
		logit_bias: {
			second: f32(math.inf(-1))
		}
	)!
	mut draft := model.new_draft_context(target, prompt)!
	defer { draft.close() }
	target_before := target.save_state()!
	draft_before := draft.context.save_state()!
	mut mask_before := logits.clone()
	grammar.apply(mut mask_before)!
	if _ := draft.step(mut target, mut blocked, grammar: grammar) {
		assert false, 'a masked second token should fail the verification round'
	}
	target_after := target.save_state()!
	draft_after := draft.context.save_state()!
	assert target_before == target_after
	assert draft_before == draft_after
	mut mask_after := logits.clone()
	grammar.apply(mut mask_after)!
	assert mask_before == mask_after
	mut sampler := new_sampler()!
	mut result_tokens := []int{}
	for result_tokens.len < 3 {
		result := draft.step(mut target, mut sampler, grammar: grammar)!
		result_tokens << result.tokens
		if result.ended {
			break
		}
	}
	assert result_tokens.len == 3
	assert result_tokens[..2] == [first, second]
	ended := model.is_end(result_tokens[2])
	assert ended
}

fn test_draft_stops_when_its_cache_cannot_fit_another_token() ! {
	path := os.join_path(@VMODROOT, 'models', 'stories260K.gguf')
	mut model := open_model(path)!
	defer { model.close() or { panic(err) } }
	prompt := model.tokenize('Once upon a time', 64)!
	mut target := model.new_context(64)!
	defer { target.close() }
	target.decode(prompt)!
	attention, _ := model.config.cache_elements()
	mut short_model := open_model(path, max_cache_bytes: u64(2 * attention * (prompt.len + 1) * 4))!
	defer { short_model.close() or { panic(err) } }
	mut draft := short_model.new_draft_context(target, prompt)!
	defer { draft.close() }
	mut sampler := new_sampler()!
	result := draft.step(mut target, mut sampler)!
	assert result.proposed == 0
	assert draft.active()
	draft.step(mut target, mut sampler)!
	assert !draft.active()
}
