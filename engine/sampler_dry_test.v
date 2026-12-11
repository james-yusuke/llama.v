module engine

import crypto.sha256
import io
import json2
import math
import os

struct DryPenalty {
	id    int
	logit f32
}

struct DryCase {
	name           string
	history        []int
	last_n         int
	allowed_length int
	base           f32
	multiplier     f32
	preferred      int
	selected       int
	breaker        string
	penalties      []DryPenalty
}

struct DryReference {
	reference string
	file      string
	sha256    string
	cases     []DryCase
}

fn compare_dry_logits(name string, file string, expected_sha string) ! {
	fixture := os.join_path(@VMODROOT, 'tests', 'reference', name + '.json')
	reference := json2.decode[DryReference](os.read_file(fixture)!)!
	assert reference.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	assert reference.file == file && reference.sha256 == expected_sha
	assert reference.cases.len == 5
	path := os.join_path(@VMODROOT, 'models', file)
	mut source := os.open(path)!
	defer { source.close() }
	mut digest := sha256.new()
	io.copy_n(mut digest, mut source, i64((os.stat(path)!).size))!
	assert digest.sum([]u8{}).hex() == expected_sha
	mut model := open_model(path)!
	defer { model.close() or { panic(err) } }
	for spec in reference.cases {
		breakers := if spec.breaker != '' { model.dry_breakers([spec.breaker])! } else { [][]int{} }
		mut sampler := new_sampler(
			dry: DryOptions{
				multiplier:     spec.multiplier
				base:           spec.base
				allowed_length: spec.allowed_length
				last_n:         spec.last_n
				breakers:       breakers
			}
		)!
		input := []f32{len: model.tokenizer.tokens.len, init: if index == spec.preferred {
			f32(9)
		} else {
			f32(index % 17) * 0.25 - 2
		}}
		mut expected := input.clone()
		for penalty in spec.penalties {
			expected[penalty.id] = penalty.logit
		}
		for _ in 0 .. 2 {
			for token in spec.history {
				sampler.accept(token)
			}
			selected := sampler.sample(input)!
			assert selected == spec.selected, spec.name
			for candidate in sampler.candidates() {
				assert math.abs(candidate.logit - expected[candidate.id]) < 0.000002, '${spec.name} token ${candidate.id}'
			}
			sampler.reset()
		}
	}
}

fn test_dry_logits_and_greedy_ids_match_pinned_cpu_reference() ! {
	compare_dry_logits('dry', 'stories260K.gguf',
		'270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d')!
}

fn test_dry_bpe_breakers_match_pinned_cpu_reference() ! {
	if os.getenv('LLAMA_V_EXTENDED_PARITY') == '1' {
		compare_dry_logits('dry-bpe', 'Qwen3.5-0.8B-Q4_0.gguf',
			'444406ddd926550c724ec18d5120a9d40ded44908a063b0e66e9a7e5464c652c')!
	}
}

fn test_dry_speculative_trial_keeps_base_history_independent() ! {
	mut sampler := new_sampler(dry: DryOptions{ last_n: 4, multiplier: 1 })!
	for token in [5, 6, 7, 8] {
		sampler.accept(token)
	}
	mut trial := sampler.draft_trial()
	trial.accept(9)
	assert sampler.dry_history == [5, 6, 7, 8]
	assert trial.dry_history == [9, 6, 7, 8]
	assert sampler.dry_oldest == 0
	assert trial.dry_oldest == 1
}
