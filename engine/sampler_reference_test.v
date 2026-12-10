module engine

import json2
import math
import os

struct SamplerReferenceCandidate {
	id          int
	logit       f32
	masked      bool
	probability f32
}

struct SamplerReferenceFrame {
	logits     []f32
	selected   int
	candidates []SamplerReferenceCandidate
}

struct SamplerReferenceCase {
	name    string
	options SamplerOptions
	prompt  []int
	warmup  int
	frames  []SamplerReferenceFrame
}

struct SamplerReference {
	reference string
	cases     []SamplerReferenceCase
}

fn test_sampler_matches_pinned_cpu_reference() ! {
	fixture := os.join_path(@VMODROOT, 'tests', 'reference', 'samplers.json')
	reference := json2.decode[SamplerReference](os.read_file(fixture)!)!
	assert reference.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	assert reference.cases.len == 9
	for spec in reference.cases {
		mut sampler := new_sampler(spec.options)!
		// Run twice to verify that reset rewinds both history and random draws.
		for _ in 0 .. 2 {
			for id in spec.prompt {
				sampler.accept(id)
			}
			for _ in 0 .. spec.warmup {
				selected := sampler.sample([f32(0)])!
				assert selected == 0
			}
			for step, frame in spec.frames {
				selected := sampler.sample(frame.logits)!
				assert selected == frame.selected, '\${spec.name} draw \${step}'
				actual := sampler.candidates()
				assert actual.len == frame.candidates.len, '\${spec.name} draw \${step}'
				for i, expected in frame.candidates {
					assert actual[i].id == expected.id, '\${spec.name} draw \${step}'
					if expected.masked {
						assert math.is_inf(actual[i].logit, -1)
					} else {
						assert math.abs(actual[i].logit - expected.logit) < 0.000002
					}
					assert math.abs(actual[i].probability - expected.probability) < 0.000002
				}
				sampler.accept(selected)
			}
			sampler.reset()
		}
	}
}

fn test_mirostat_accepts_a_single_unmasked_candidate() ! {
	masked := f32(math.inf(-1))
	for version in [1, 2] {
		mut sampler := new_sampler(mirostat: version, temperature: 1)!
		id := sampler.sample([masked, 1, masked])!
		assert id == 1
		assert sampler.candidates().len == 1
		assert sampler.candidates()[0].probability == 1
	}
}

fn test_sampler_masks_tokens_and_handles_ties_without_changing_input() ! {
	mut sampler := new_sampler(
		logit_bias: {
			1: f32(math.inf(-1))
		}
		top_k:      1
	)!
	logits := [f32(2), 3, 2]
	selected := sampler.sample(logits)!
	assert selected == 0
	assert sampler.candidates()[0].probability == 1
	assert logits == [f32(2), 3, 2]

	if index := sampler.sample([f32(math.inf(-1)), 3, f32(math.inf(-1))]) {
		assert false, 'selected masked candidate \${index}'
	} else {
		assert err.msg().contains('no unmasked candidates')
	}
	assert sampler.candidates().len == 0
}
