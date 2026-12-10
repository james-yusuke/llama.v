module engine

import json2
import math
import os

struct AdaptiveCandidate {
	id          int
	logit       f32
	probability f32
}

struct AdaptiveStep {
	masked_id   int
	logits      []f32
	selected    int
	accepted    int
	transformed []AdaptiveCandidate
}

struct AdaptiveCase {
	name   string
	target f32
	decay  f32
	seed   u32
	steps  []AdaptiveStep
}

struct AdaptiveReference {
	reference string
	cases     []AdaptiveCase
}

fn test_adaptive_probabilities_and_feedback_match_pinned_reference() ! {
	fixture := os.join_path(@VMODROOT, 'tests', 'reference', 'adaptive.json')
	reference := json2.decode[AdaptiveReference](os.read_file(fixture)!)!
	assert reference.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	assert reference.cases.len == 4
	for spec in reference.cases {
		mut sampler := new_sampler(
			order:           [SamplerStage.adaptive_p, .top_k]
			seed:            spec.seed
			adaptive_target: spec.target
			adaptive_decay:  spec.decay
		)!
		for _ in 0 .. 2 {
			for step, frame in spec.steps {
				mut logits := frame.logits.clone()
				if frame.masked_id >= 0 {
					logits[frame.masked_id] = f32(math.inf(-1))
				}
				selected := sampler.sample(logits)!
				assert selected == frame.selected, '${spec.name} step ${step}'
				actual := sampler.candidates()
				assert actual.len == frame.transformed.len
				for i, expected in frame.transformed {
					assert actual[i].id == expected.id
					if expected.id == frame.masked_id {
						assert math.is_inf(actual[i].logit, -1)
					} else {
						assert math.abs(actual[i].logit - expected.logit) < 0.000003
					}
					assert math.abs(actual[i].probability - expected.probability) < 0.000003
				}
				if frame.accepted >= 0 {
					sampler.accept(frame.accepted)
				}
			}
			sampler.reset()
		}
	}
}

fn test_adaptive_feedback_is_committed_only_in_the_speculative_trial() ! {
	mut sampler := new_sampler(order: [SamplerStage.adaptive_p], adaptive_target: 0.2, seed: 42)!
	logits := [f32(2), 1, 0, 4]
	id := sampler.sample(logits)!
	before := sampler.adaptive_weighted_sum
	mut trial := sampler.draft_trial()
	trial.accept(id)
	assert trial.adaptive_weighted_sum != before
	assert sampler.adaptive_weighted_sum == before
	sampler.accept((id + 1) % logits.len)
	assert sampler.adaptive_weighted_sum == before
}
