module main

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

fn compare_reference(name string, models string, strict bool) ! {
	fixture := os.join_path(@VMODROOT, 'tests', 'reference', name + '.json')
	spec := json2.decode[ReferenceCase](os.read_file(fixture)!)!
	assert spec.reference == reference_revision
	assert spec.tokens.len > 0 && spec.frames.len > 0
	path := os.join_path(models, spec.file)
	assert reference_digest(path)! == spec.sha256
	mut mapping := map_model(path)!
	defer { mapping.close() }
	g := read_gguf_region(mapping.data, mapping.size)!
	model := load_model(&g, false)!
	prompt := model.tokenizer.encode(spec.prompt, spec.context)!
	assert prompt == spec.tokens
	mut eog := []int{}
	for id in 0 .. model.tokenizer.tokens.len {
		if model.tokenizer.is_end(id) {
			eog << id
		}
	}
	assert model.tokenizer.eos in spec.eog
	if strict {
		assert eog == spec.eog
	}
	mut cache := new_cache(model.config, spec.context)!
	mut backend := Projector(CpuProjector{})
	mut logits := []f32{}
	for position, id in prompt {
		logits = model.forward(id, position, spec.context, position + 1 == prompt.len,
			mut cache, mut backend)!
	}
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
			if strict {
				assert delta <= 0.001 + 0.001 * math.abs(score.logit)
			}
		}
		if i + 1 < spec.frames.len {
			logits = model.forward(frame.next, prompt.len + i, spec.context, true, mut cache,
				mut backend)!
		}
	}
	if strict {
		assert mismatches == 0
	} else {
		eprintln('${name}: EOG ${eog} (reference ${spec.eog}), max logit error ${max_error}, top-token mismatches ${mismatches}/${spec.frames.len}')
	}
}

fn test_stories_matches_pinned_llama_cpp() ! {
	compare_reference('stories', os.join_path(@VMODROOT, 'models'), true)!
}

fn test_extended_llama_cpp_reference() ! {
	if os.getenv('LLAMA_V_EXTENDED_PARITY') == '1' {
		models := os.join_path(@VMODROOT, 'models')
		compare_reference('qwen35', models, false)!
		compare_reference('moe', models, false)!
	}
}
