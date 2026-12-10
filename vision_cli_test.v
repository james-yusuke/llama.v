module main

import crypto.sha256
import encoding.binary
import engine
import json2
import math
import os

struct VisionScore {
	id    int
	logit f32
}

struct VisionFrame {
	next   int
	scores []VisionScore
}

struct VisionChunkReference {
	tokens         []int
	rows           int
	width          int
	embedding_file string
	sha256         string
}

struct VisionCase {
	name            string
	prompt          string
	context         int
	positions       int
	images          []string
	chunks          []VisionChunkReference
	eog             []int
	vocabulary_size int
	frames          []VisionFrame
}

struct VisionReference {
	reference string
	sha256    map[string]string
	cases     []VisionCase
}

fn test_image_flags_require_their_pair() ! {
	for flags in [['--image', 'cat.png'], ['--mmproj', 'mmproj.gguf']] {
		if _ := parse_options(['-m', 'gemma3.gguf', ...flags]) {
			assert false, 'accepted an incomplete image configuration'
		}
	}
	opts := parse_options(['-m', 'gemma3.gguf', '--mmproj', 'mmproj.gguf', '--image', 'cat.png',
		'--image', 'truck.png'])!
	assert opts.images == ['cat.png', 'truck.png']
}

fn vision_pattern() engine.RgbImage {
	width := 19
	height := 13
	mut pixels := []u8{cap: width * height * 3}
	for y in 0 .. height {
		for x in 0 .. width {
			for channel in 0 .. 3 {
				pixels << u8((x * 23 + y * 41 + channel * 71) % 256)
			}
		}
	}
	return engine.RgbImage{ width: width, height: height, pixels: pixels }
}

fn compare_vision_rows(reference_directory string, embedding engine.ImageEmbedding, chunk VisionChunkReference) !f32 {
	path := os.join_path(reference_directory, chunk.embedding_file)
	expected := os.read_bytes(path)!
	assert sha256.sum(expected).hex() == chunk.sha256
	rows := embedding.rows()
	assert rows.len == chunk.rows
	assert expected.len == chunk.rows * chunk.width * 4
	mut maximum := f32(0)
	for i, row in rows {
		assert row.len == chunk.width
		for j, value in row {
			index := (i * chunk.width + j) * 4
			reference := math.f32_from_bits(binary.little_endian_u32_at(expected, index))
			maximum = math.max(maximum, f32(math.abs(value - reference)))
		}
	}
	return maximum
}

fn test_tinygemma3_image_inference_matches_pinned_reference() ! {
	model_directory := os.getenv('LLAMA_V_VISION_MODELS')
	if model_directory == '' {
		return
	}
	reference_directory := os.join_path(@VMODROOT, 'tests', 'reference')
	fixture := json2.decode[VisionReference](os.read_file(os.join_path(reference_directory,
		'vision.json'))!)!
	assert fixture.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	for file, digest in fixture.sha256 {
		assert sha256.sum(os.read_bytes(os.join_path(model_directory, file))!).hex() == digest
	}
	backend_name := os.getenv('LLAMA_V_VISION_BACKEND')
	backend := if backend_name == '' {
		engine.Backend.cpu
	} else {
		engine.parse_backend(backend_name)!
	}
	mut model := engine.open_model(os.join_path(model_directory, 'tinygemma3-Q8_0.gguf'),
		backend: backend
	)!
	defer { model.close() or { panic(err) } }
	mut vision := model.open_image_projector(os.join_path(model_directory, 'mmproj-tinygemma3.gguf'))!
	defer { vision.close() }
	for spec in fixture.cases {
		mut embeddings := []engine.ImageEmbedding{}
		for name in spec.images {
			image := if name == 'pattern.ppm' {
				vision_pattern()
			} else {
				load_cli_image(os.join_path(model_directory, name))!
			}
			embeddings << vision.encode(image)!
		}
		mut image_index := 0
		mut reference_tokens := []int{}
		mut embedding_error := f32(0)
		for chunk in spec.chunks {
			if chunk.rows > 0 {
				embedding_error = math.max(embedding_error, compare_vision_rows(reference_directory,
					embeddings[image_index], chunk)!)
				image_index++
			} else {
				reference_tokens << chunk.tokens
			}
		}
		prepared := model.prepare_image_prompt(spec.prompt, embeddings, spec.context)!
		assert prepared.tokens() == reference_tokens
		assert prepared.token_count() == spec.positions
		mut expected_eog := []int{}
		for id in 0 .. spec.vocabulary_size {
			if model.is_end(id) {
				expected_eog << id
			}
		}
		assert expected_eog == spec.eog
		mut context := model.new_context(spec.context)!
		defer { context.close() }
		mut logits := context.decode_image_prompt(prepared, [])!
		if backend == .cpu {
			snapshot := context.save_state()!
			mut restored := model.new_context(spec.context)!
			defer { restored.close() }
			restored.restore_state(snapshot)!
			assert restored.logits()! == logits
			next := spec.frames[0].next
			resumed := restored.decode([next])!
			uninterrupted := context.decode([next])!
			assert resumed == uninterrupted
			context.restore_state(snapshot)!
		}
		mut logit_error := f32(0)
		mut matches := 0
		for i, frame in spec.frames {
			next := engine.sample(mut logits, 0)!
			matches += int(next == frame.next)
			for score in frame.scores {
				logit_error = math.max(logit_error, f32(math.abs(logits[score.id] - score.logit)))
			}
			if i + 1 < spec.frames.len {
				logits = context.decode([frame.next])!
			}
		}
		eprintln('${spec.name}: projection error ${embedding_error}, logit error ${logit_error}, ${matches}/${spec.frames.len} greedy IDs')
		assert embedding_error < 0.03
		assert logit_error < 0.15
		assert matches == spec.frames.len
	}
}
