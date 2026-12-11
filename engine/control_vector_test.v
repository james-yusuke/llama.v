module engine

import crypto.sha256
import json2
import math
import os

struct ControlFixtureFile {
	file   string
	sha256 string
}

struct ControlFixtureCase {
	name   string
	frames [][]f32
}

struct ControlFixture {
	reference string
	file      string
	sha256    string
	prompt    string
	tokens    []int
	replay    []int
	stride    int
	layers    int
	vectors   []ControlFixtureFile
	cases     []ControlFixtureCase
}

fn control_fixture() !(ControlFixture, string, []ControlVectorSource) {
	directory := os.join_path(@VMODROOT, 'tests', 'reference')
	fixture := json2.decode[ControlFixture](os.read_file(os.join_path(directory, 'control-vector.json'))!)!
	assert fixture.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	path := os.join_path(@VMODROOT, 'models', fixture.file)
	assert sha256.hexhash(os.read_file(path)!) == fixture.sha256
	mut sources := []ControlVectorSource{}
	scales := [f32(0.75), -0.5]
	assert fixture.vectors.len == scales.len
	for i, file in fixture.vectors {
		vector_path := os.join_path(directory, 'adapters', file.file)
		assert sha256.hexhash(os.read_file(vector_path)!) == file.sha256
		sources << ControlVectorSource{ path: vector_path, scale: scales[i] }
	}
	return fixture, path, sources
}

fn test_control_vector_logits_against_pinned_reference() {
	fixture, path, sources := control_fixture()!
	name := os.getenv('LLAMA_V_CONTROL_BACKEND')
	backend := if name == '' { Backend.cpu } else { parse_backend(name)! }
	mut model := open_model(path, backend: backend)!
	defer { model.close() or { panic(err) } }
	tokens := model.tokenize(fixture.prompt, 32)!
	assert tokens == fixture.tokens
	assert model.layers.len == fixture.layers
	full := model.load_control_vectors(sources)!
	window := model.load_control_vectors(sources, start_layer: 2, end_layer: 2)!
	terminal := model.load_control_vectors(sources,
		start_layer: fixture.layers
		end_layer:   fixture.layers
	)!
	disabled := &ControlVector(unsafe { nil })
	assert fixture.cases.map(it.name) == ['base', 'all', 'window', 'switch', 'terminal']
	for example in fixture.cases {
		vector := match example.name {
			'all' { full }
			'window' { window }
			'terminal' { terminal }
			else { disabled }
		}
		mut context := model.new_context(32, control_vector: vector)!
		defer { context.close() }
		assert example.frames.len == fixture.replay.len + 1
		for frame, expected in example.frames {
			if example.name == 'switch' {
				if frame == 1 {
					context.set_control_vector(full)!
				} else if frame == 2 {
					context.set_control_vector(disabled)!
				}
			}
			input := if frame == 0 { tokens } else { [fixture.replay[frame - 1]] }
			logits := context.decode(input)!
			mut max_error := f32(0)
			for i, value in expected {
				max_error = math.max(max_error, f32(math.abs(logits[i * fixture.stride] - value)))
			}
			assert max_error <= 0.003, '${backend} ${example.name} frame ${frame} logit error ${max_error}'
		}
	}
}

fn test_control_vector_batch_embedding_and_snapshots() {
	fixture, path, sources := control_fixture()!
	mut model := open_model(path)!
	defer { model.close() or { panic(err) } }
	full := model.load_control_vectors(sources)!
	mut context := model.new_context(32, control_vector: full)!
	defer { context.close() }
	prefill := context.decode(fixture.tokens)!
	saved := context.save_state()!
	mut batch := model.new_batch_context({
		0: 32
		1: 32
	})!
	defer { batch.close() }
	if _ := batch.restore_sequence(0, saved) {
		assert false, 'restored a snapshot with its control vector disabled'
	} else {
		assert err.msg().contains('control vector')
	}
	batch.set_control_vector(full)!
	batch.restore_sequence(0, saved)!
	assert batch.sequence_logits(0)! == prefill
	continuation := context.decode([fixture.replay[0]])!
	outputs := batch.decode([BatchToken{ sequence_id: 0, token_id: fixture.replay[0], output: true }])!
	assert outputs[0].logits == continuation
	base := model.embed(fixture.tokens, pooling: .last)!
	adjusted := model.embed(fixture.tokens, pooling: .last, control_vector: full)!
	assert adjusted[0].len == base[0].len
	assert adjusted != base
	mut other := open_model(path)!
	defer { other.close() or { panic(err) } }
	foreign := other.load_control_vectors(sources)!
	if _ := context.set_control_vector(foreign) {
		assert false, 'accepted a control vector from another model instance'
	} else {
		assert err.msg().contains('not loaded by this model')
	}
}

fn test_control_vector_rejects_invalid_direction() {
	_, path, sources := control_fixture()!
	mut model := open_model(path)!
	defer { model.close() or { panic(err) } }
	invalid := os.join_path(os.temp_dir(), 'llama-v-control-${os.getpid()}.gguf')
	defer { os.rm(invalid) or { panic(err) } }
	original := os.read_file(sources[0].path)!
	corrupt := original.replace('direction.1', 'direction.0')
	assert corrupt != original
	os.write_file(invalid, corrupt)!
	if _ := model.load_control_vectors([ControlVectorSource{ path: invalid }]) {
		assert false, 'accepted a direction for block zero'
	} else {
		assert err.msg().contains('outside the model layer range')
	}
	if _ := model.load_control_vectors(sources, start_layer: 3, end_layer: 2) {
		assert false, 'accepted a reversed range'
	} else {
		assert err.msg().contains('positive and ordered')
	}
}
