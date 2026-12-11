module main

import crypto.sha256
import encoding.binary
import engine
import json2
import math
import os

struct MediaScore {
	id    int
	logit f32
}

struct MediaFrame {
	next   int
	scores []MediaScore
}

struct MediaChunkReference {
	tokens         []int
	rows           int
	width          int
	embedding_file string
	sha256         string
}

struct MediaCase {
	name            string
	prompt          string
	context         int
	positions       int
	images          []string
	audio           string
	chunks          []MediaChunkReference
	eog             []int
	vocabulary_size int
	frames          []MediaFrame
}

struct MediaReference {
	reference string
	sha256    map[string]string
	cases     []MediaCase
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

fn compare_media_rows(reference_directory string, rows [][]f32, chunk MediaChunkReference) !f32 {
	path := os.join_path(reference_directory, chunk.embedding_file)
	expected := os.read_bytes(path)!
	assert sha256.sum(expected).hex() == chunk.sha256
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
	fixture := json2.decode[MediaReference](os.read_file(os.join_path(reference_directory,
		'vision.json'))!)!
	assert fixture.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	for file, digest in fixture.sha256 {
		assert digest_media_file(os.join_path(model_directory, file))! == digest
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
				embedding_error = math.max(embedding_error, compare_media_rows(reference_directory,
					embeddings[image_index].rows(), chunk)!)
				image_index++
			} else {
				reference_tokens << chunk.tokens
			}
		}
		prepared := model.prepare_image_prompt(spec.prompt, embeddings, spec.context)!
		assert prepared.tokens() == reference_tokens
		assert prepared.token_count() == spec.positions
		assert_media_eog(mut model, spec)
		mut context := model.new_context(spec.context)!
		defer { context.close() }
		mut logits := context.decode_image_prompt(prepared, [])!
		if backend == .cpu {
			assert_media_snapshot(mut model, mut context, spec.context, spec.frames[0].next)!
		}
		logit_error, matches := compare_media_logits(mut context, mut logits, spec.frames)!
		eprintln('${spec.name}: projection error ${embedding_error}, logit error ${logit_error}, ${matches}/${spec.frames.len} greedy IDs')
		assert embedding_error < 0.03
		assert logit_error < 0.15
		assert matches == spec.frames.len
	}
}

fn assert_media_eog(mut model engine.Model, spec MediaCase) {
	mut expected_eog := []int{}
	for id in 0 .. spec.vocabulary_size {
		if model.is_end(id) {
			expected_eog << id
		}
	}
	assert expected_eog == spec.eog
}

fn compare_media_logits(mut context engine.Context, mut logits []f32, frames []MediaFrame) !(f32, int) {
	mut logit_error := f32(0)
	mut matches := 0
	for i, frame in frames {
		next := engine.sample(mut logits, 0)!
		matches += int(next == frame.next)
		for score in frame.scores {
			logit_error = math.max(logit_error, f32(math.abs(logits[score.id] - score.logit)))
		}
		if i + 1 < frames.len {
			logits = context.decode([frame.next])!
		}
	}
	return logit_error, matches
}

fn assert_media_snapshot(mut model engine.Model, mut context engine.Context, capacity int, next int) ! {
	snapshot := context.save_state()!
	mut restored := model.new_context(capacity)!
	defer { restored.close() }
	restored.restore_state(snapshot)!
	assert restored.logits()! == context.logits()!
	resumed := restored.decode([next])!
	uninterrupted := context.decode([next])!
	assert resumed == uninterrupted
	context.restore_state(snapshot)!
}

fn test_audio_flags_and_default_prompt() ! {
	for invalid in [
		['--audio', 'speech.wav'],
		['--mmproj', 'mmproj.gguf', '--audio', 'speech.wav', '--image', 'cat.png'],
		['--mmproj', 'mmproj.gguf', '--audio', 'speech.wav', '--embedding'],
	] {
		if _ := parse_options(['-m', 'qwen3-asr.gguf', ...invalid]) {
			assert false, 'accepted invalid audio flags'
		}
	}
	opts := parse_options(['-m', 'qwen3-asr.gguf', '--mmproj', 'mmproj.gguf', '--audio', 'first.wav',
		'--audio', 'second.wav'])!
	assert opts.audio == ['first.wav', 'second.wav']
	assert audio_prompt_text('', 1) == '<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<__media__><|im_end|>\n<|im_start|>assistant\n'
	assert audio_prompt_text('Speaker names', 2).contains('<|im_start|>system\nSpeaker names<|im_end|>')
	assert audio_prompt_text('<__media__> custom', 1) == '<__media__> custom'
}

fn digest_media_file(path string) !string {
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

fn test_qwen3_asr_audio_matches_pinned_reference() ! {
	model_directory := os.getenv('LLAMA_V_ASR_MODELS')
	if model_directory == '' {
		return
	}
	reference_directory := os.join_path(@VMODROOT, 'tests', 'reference')
	fixture := json2.decode[MediaReference](os.read_file(os.join_path(reference_directory,
		'audio.json'))!)!
	assert fixture.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	for file, digest in fixture.sha256 {
		assert digest_media_file(os.join_path(model_directory, file))! == digest
	}
	backend_name := os.getenv('LLAMA_V_ASR_BACKEND')
	backend := if backend_name == '' {
		engine.Backend.cpu
	} else {
		engine.parse_backend(backend_name)!
	}
	mut model := engine.open_model(os.join_path(model_directory, 'Qwen3-ASR-0.6B-Q8_0.gguf'),
		backend: backend
	)!
	defer { model.close() or { panic(err) } }
	spec := fixture.cases[0]
	assert spec.prompt == audio_prompt_text('', 1)
	pcm := load_cli_audio(os.join_path(model_directory, spec.audio))!
	mut projector := model.open_audio_projector(os.join_path(model_directory, 'mmproj-Qwen3-ASR-0.6B-Q8_0.gguf'))!
	defer { projector.close() }
	if _ := projector.encode(pcm, 142) {
		assert false, 'accepted an insufficient context budget'
	}
	audio := projector.encode(pcm, spec.context)!
	projector.close()
	rows := audio.rows()
	mut reference_tokens := []int{}
	mut offset := 0
	mut embedding_error := f32(0)
	for chunk in spec.chunks {
		if chunk.rows > 0 {
			end := offset + chunk.rows
			embedding_error = math.max(embedding_error, compare_media_rows(reference_directory,
				rows[offset..end], chunk)!)
			offset = end
		} else {
			reference_tokens << chunk.tokens
		}
	}
	assert offset == audio.row_count()
	if _ := model.prepare_audio_prompt(spec.prompt, [audio], spec.positions - 1) {
		assert false, 'accepted an audio prompt larger than its context'
	}
	prepared := model.prepare_audio_prompt(spec.prompt, [audio], spec.context)!
	assert prepared.tokens() == reference_tokens
	assert prepared.token_count() == spec.positions
	two_clips := model.prepare_audio_prompt(audio_prompt_text('', 2), [audio, audio],
		2 * spec.context)!
	assert two_clips.token_count() == prepared.token_count() + audio.row_count() + 2
	assert_media_eog(mut model, spec)

	mut context := model.new_context(spec.context)!
	defer { context.close() }
	mut logits := context.decode_audio_prompt(prepared, [])!
	if backend == .cpu {
		assert_media_snapshot(mut model, mut context, spec.context, spec.frames[0].next)!
	}
	logit_error, matches := compare_media_logits(mut context, mut logits, spec.frames)!
	eprintln('${spec.name}: projection error ${embedding_error}, logit error ${logit_error}, ${matches}/${spec.frames.len} greedy IDs')
	assert embedding_error < 0.04
	assert logit_error < 1.1
	assert matches == spec.frames.len
	mut transcript := ''
	for frame in spec.frames {
		if model.is_end(frame.next) {
			break
		}
		transcript += model.token_piece(frame.next)
	}
	assert transcript == 'language English<asr_text>And so, my fellow Americans, ask not what your country can do for you; ask what you can do for your country.'
	ended := model.is_end(spec.frames.last().next)
	assert ended
}
