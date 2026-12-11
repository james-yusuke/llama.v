module engine

import crypto.sha256
import io
import json2
import math
import os

struct InfillCandidate {
	id          int
	logit       f32
	probability f32
	masked      bool
}

struct InfillCase {
	name     string
	input    []InfillCandidate
	retained []InfillCandidate
	selected int
}

struct InfillReference {
	reference string
	file      string
	sha256    string
	fallback  int
	cases     []InfillCase
}

struct InfillGeneratedToken {
	id    int
	ended bool
}

struct InfillCompletionReference {
	reference string
	file      string
	sha256    string
	prompt    string
	context   int
	tokens    []int
	generated []InfillGeneratedToken
}

fn open_infill_reference_model(path string, expected_sha string) !&Model {
	mut source := os.open(path)!
	defer { source.close() }
	mut digest := sha256.new()
	io.copy_n(mut digest, mut source, i64((os.stat(path)!).size))!
	assert digest.sum([]u8{}).hex() == expected_sha
	return open_model(path)
}

fn check_infill_reference(name string, file string, expected_sha string) ! {
	fixture := os.join_path(@VMODROOT, 'tests', 'reference', name + '.json')
	reference := json2.decode[InfillReference](os.read_file(fixture)!)!
	assert reference.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	assert reference.file == file && reference.sha256 == expected_sha
	assert reference.cases.len == 5
	path := os.join_path(@VMODROOT, 'models', file)
	mut model := open_infill_reference_model(path, expected_sha)!
	defer { model.close() or { panic(err) } }
	vocab := model.infill_vocabulary()!
	assert vocab.end == reference.fallback
	for spec in reference.cases {
		mut sampler := new_sampler(seed: 42, order: [.infill], infill_vocab: vocab)!
		sampler.candidates = spec.input.map(SampleCandidate{
			id:    it.id
			logit: if it.masked { f32(math.inf(-1)) } else { it.logit }
		})
		sampler.apply_infill()!
		assert sampler.candidates.len == spec.retained.len, spec.name
		for i, expected in spec.retained {
			candidate := sampler.candidates[i]
			assert candidate.id == expected.id, spec.name
			if expected.masked {
				assert math.is_inf(candidate.logit, -1), spec.name
			} else {
				assert math.abs(candidate.logit - expected.logit) < 0.000002, spec.name
			}
			assert math.abs(candidate.probability - expected.probability) < 0.000002, spec.name
		}
		selected := sampler.select_distribution()!
		assert selected == spec.selected, spec.name
	}
}

fn test_infill_matches_pinned_sentencepiece_reference() ! {
	check_infill_reference('infill', 'stories260K.gguf',
		'270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d')!
}

fn test_infill_matches_pinned_bpe_reference() ! {
	if os.getenv('LLAMA_V_EXTENDED_PARITY') == '1' {
		check_infill_reference('infill-bpe', 'Qwen3.5-0.8B-Q4_0.gguf',
			'444406ddd926550c724ec18d5120a9d40ded44908a063b0e66e9a7e5464c652c')!
	}
}

fn test_qwen_coder_matches_pinned_infill_completion() ! {
	if os.getenv('LLAMA_V_CODER_PARITY') != '1' {
		return
	}
	root := @VMODROOT
	fixture := os.join_path(root, 'tests', 'reference', 'infill-coder.json')
	reference := json2.decode[InfillCompletionReference](os.read_file(fixture)!)!
	assert reference.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	assert reference.file == 'Qwen2.5-Coder-0.5B-Q4_0.gguf'
	assert reference.sha256 == '04ec983399a8d71f858d0fbe1f125aabacfe0b240dadd80bef5c11c5f3d79a42'
	path := os.join_path(root, 'models', reference.file)
	mut model := open_infill_reference_model(path, reference.sha256)!
	defer { model.close() or { panic(err) } }
	tokens := model.tokenize(reference.prompt, reference.context)!
	assert tokens == reference.tokens
	mut context := model.new_context(reference.context)!
	defer { context.close() }
	mut logits := context.decode(tokens)!
	vocab := model.infill_vocabulary()!
	mut sampler := new_sampler(
		top_k:        8
		order:        [.top_k, .infill, .temperature]
		infill_vocab: vocab
	)!
	mut completion := ''
	for expected in reference.generated {
		id := sampler.sample(logits)!
		assert id == expected.id
		ended := model.is_end(id)
		assert ended == expected.ended
		if ended {
			break
		}
		completion += model.token_piece(id)
		logits = context.decode([id])!
	}
	assert completion == 'return a + b'
	assert reference.generated.last().ended
}
