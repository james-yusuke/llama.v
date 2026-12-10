module main

import engine
import os

fn test_public_contexts_can_decode_independently() ! {
	mut model := engine.open_model(os.join_path(@VMODROOT, 'models', 'stories260K.gguf'))!
	defer { model.close() or { panic(err) } }
	tokens := model.tokenize('Once upon a time', 32)!
	without_bos := model.tokenize('Once upon a time', 32, add_bos: false)!
	assert without_bos == tokens[1..]
	mut first := model.new_context(16)!
	defer { first.close() }
	mut second := model.new_context(16)!
	defer { second.close() }
	want := first.decode(tokens)!
	second.decode(tokens[..2])!
	segmented := second.decode(tokens[2..])!
	assert segmented == want

	mut refused := false
	model.close() or { refused = true }
	assert refused

	next := engine.sample(mut want.clone(), 0)!
	first.decode([next])!
	second.reset()!
	reset := second.decode(tokens)!
	assert reset == want

	mut invalid := false
	second.decode([next, -1]) or {
		invalid = true
		[]f32{}
	}
	assert invalid
	first.reset()!
	first.decode(tokens)!
	expected := first.decode([next])!
	actual := second.decode([next])!
	assert actual == expected

	first.close()
	second.close()
	model.close()!
	mut closed := false
	model.new_context(16) or {
		closed = true
		second
	}
	assert closed
}
