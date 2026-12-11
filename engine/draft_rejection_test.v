module engine

import crypto.sha256
import json2
import math
import os

struct DraftRejectionTrial {
	proposal int
	tokens   []int
}

struct DraftRejectionFixture {
	reference     string
	file          string
	sha256        string
	seed          u32
	top_k         int
	temperature   f32
	prompt        string
	tokens        []int
	probabilities []DraftProbability
	trials        []DraftRejectionTrial
}

fn test_probability_ratio_matches_the_pinned_common_sampler() ! {
	path := os.join_path(@VMODROOT, 'tests', 'reference', 'draft-rejection.json')
	fixture := json2.decode[DraftRejectionFixture](os.read_file(path)!)!
	assert fixture.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	assert fixture.trials.len == 24
	model_path := os.join_path(@VMODROOT, 'models', fixture.file)
	assert sha256.sum(os.read_bytes(model_path)!).hex() == fixture.sha256
	mut model := open_model(model_path)!
	defer { model.close() or { panic(err) } }
	prompt := model.tokenize(fixture.prompt, 64)!
	assert prompt == fixture.tokens
	mut context := model.new_context(64)!
	defer { context.close() }
	logits := context.decode(prompt)!
	mut sampler := new_sampler(
		seed:        fixture.seed
		top_k:       fixture.top_k
		temperature: fixture.temperature
		order:       [SamplerStage.top_k, .temperature]
	)!
	for i, trial in fixture.trials {
		fallback := sampler.sample(logits)!
		id, accepted := sampler.reject_draft_token(trial.proposal, fixture.probabilities, fallback)
		sampler.accept(id)
		if accepted {
			bonus := sampler.sample(logits)!
			sampler.accept(bonus)
			assert [id, bonus] == trial.tokens, 'pinned rejection trace trial ${i}'
		} else {
			assert [id] == trial.tokens, 'pinned rejection trace trial ${i}'
		}
	}
}

fn test_probability_ratio_preserves_the_target_distribution() ! {
	expected := [f32(0.52), 0.24, 0.14, 0.10]
	logits := expected.map(math.logf(it))
	proposal_distribution := [
		DraftProbability{ id: 0, probability: 0.14 },
		DraftProbability{ id: 1, probability: 0.28 },
		DraftProbability{ id: 2, probability: 0.42 },
		DraftProbability{ id: 3, probability: 0.16 },
	]
	mut proposal_draw := SamplerRng{}
	proposal_draw.seed(77)
	mut target := new_sampler(seed: 42, temperature: 1)!
	mut counts := []int{len: expected.len}
	mut accepts := 0
	for _ in 0 .. 12000 {
		mut u := proposal_draw.uniform_f32()
		mut proposal := proposal_distribution.last().id
		for item in proposal_distribution {
			u -= item.probability
			if u <= 0 {
				proposal = item.id
				break
			}
		}
		fallback := target.sample(logits)!
		id, accepted := target.reject_draft_token(proposal, proposal_distribution, fallback)
		counts[id]++
		accepts += int(accepted)
	}
	assert accepts > 3000 && accepts < 9000
	for id, probability in expected {
		assert math.abs(f64(counts[id]) / 12000 - probability) < 0.015
	}
}

fn test_rejection_can_replace_a_grammar_masked_proposal_then_stop_at_eog() ! {
	path := os.join_path(@VMODROOT, 'models', 'stories260K.gguf')
	mut model := open_model(path)!
	defer { model.close() or { panic(err) } }
	mut context := model.new_context(12)!
	defer { context.close() }
	context.decode([1, 403])!
	first := 407
	second := 261
	mut grammar := model.new_grammar('root ::= <[${first}]> <[${second}]>', 'root')!
	mut sampler := new_sampler(seed: 9, temperature: 0.8)!
	q := [
		DraftProbability{ id: first, probability: 0.2 },
		DraftProbability{ id: second, probability: 0.8 },
	]
	rejected := context.verify_draft([second], mut sampler, grammar: grammar, probabilities: [q])!
	assert rejected.accepted == 0
	assert rejected.tokens == [first]
	accepted := context.verify_draft([second], mut sampler, grammar: grammar, probabilities: [q])!
	assert accepted.accepted == 1
	assert accepted.tokens[0] == second
	assert accepted.ended
	assert context.position == 4
}
