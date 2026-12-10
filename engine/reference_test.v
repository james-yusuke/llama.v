module engine

import crypto.sha256
import json2
import math
import os

const reference_revision = '1579b02545274244eb159d204218d8dfab37baf0'

struct ReferenceScore {
	id    int
	logit f32
}

struct ReferenceFrame {
	next   int
	scores []ReferenceScore
}

struct ReferenceCase {
	reference string
	file      string
	sha256    string
	prompt    string
	context   int
	tokens    []int
	eog       []int
	frames    []ReferenceFrame
}

fn reference_digest(path string) !string {
	mut file := os.open(path)!
	defer { file.close() }
	mut buffer := []u8{len: 1024 * 1024}
	mut digest := sha256.new()
	for {
		count := file.read(mut buffer) or {
			if err is os.Eof {
				break
			}
			return err
		}
		digest.write(buffer[..count])!
	}
	return digest.sum([]u8{}).hex()
}

fn compare_reference(name string, models string, logit_budget ?f32) ! {
	fixture := os.join_path(@VMODROOT, 'tests', 'reference', name + '.json')
	spec := json2.decode[ReferenceCase](os.read_file(fixture)!)!
	assert spec.reference == reference_revision
	assert spec.tokens.len > 0 && spec.frames.len > 0
	path := os.join_path(models, spec.file)
	assert reference_digest(path)! == spec.sha256
	mut model := open_model(path)!
	defer { model.close() or { panic(err) } }
	prompt := model.tokenize(spec.prompt, spec.context)!
	assert prompt == spec.tokens
	mut eog := []int{}
	for id in 0 .. model.tokenizer.tokens.len {
		if model.tokenizer.is_end(id) {
			eog << id
		}
	}
	assert eog == spec.eog
	mut context := model.new_context(spec.context)!
	defer { context.close() }
	mut logits := context.decode(prompt)!
	mut max_error := f32(0)
	mut mismatches := 0
	for i, frame in spec.frames {
		assert frame.scores.len > 0
		if sample(mut logits, 0)! != frame.next {
			mismatches++
		}
		for score in frame.scores {
			delta := f32(math.abs(logits[score.id] - score.logit))
			max_error = math.max(max_error, delta)
			if logit_budget == none {
				assert delta <= 0.001 + 0.001 * math.abs(score.logit)
			}
		}
		if i + 1 < spec.frames.len {
			logits = context.decode([frame.next])!
		}
	}
	assert mismatches == 0
	if limit := logit_budget {
		assert max_error <= limit, '${name}: max logit error ${max_error} exceeds ${limit}'
		eprintln('${name}: max logit error ${max_error}, ${spec.frames.len} greedy IDs matched')
	}
}

fn test_stories_matches_pinned_llama_cpp() ! {
	compare_reference('stories', os.join_path(@VMODROOT, 'models'), none)!
}

fn test_extended_llama_cpp_reference() ! {
	if os.getenv('LLAMA_V_EXTENDED_PARITY') == '1' {
		models := os.join_path(@VMODROOT, 'models')
		compare_reference('qwen35', models, f32(1.25))!
		compare_reference('moe', models, f32(0.15))!
	}
}

fn test_llama32_reference() ! {
	if os.getenv('LLAMA_V_LLAMA32_PARITY') == '1' {
		compare_reference('llama32', os.join_path(@VMODROOT, 'models'), f32(0.3))!
	}
}

fn test_lfm2_reference() ! {
	if os.getenv('LLAMA_V_LFM2_PARITY') == '1' {
		compare_reference('lfm2', os.join_path(@VMODROOT, 'models'), f32(0.35))!
	}
}
