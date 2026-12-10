module main

fn test_prepare_qwen35_thinking_prompt() ! {
	question := '2+2を答えて下さい。'
	chat := '<|im_start|>user\n${question}<|im_end|>\n<|im_start|>assistant\n'
	assert prepare_prompt(question, 'qwen35', true)! == chat + '<think>\n'
	assert prepare_prompt(chat, 'qwen35', true)! == chat + '<think>\n'
	assert prepare_prompt(chat + '<think>\n', 'qwen35', true)! == chat + '<think>\n'
	assert prepare_prompt(chat + '\\<think>\n', 'qwen35', false)! == chat + '<think>\n'
	assert prepare_prompt(chat + '\\<think>\n', 'qwen2', false)! == chat + '\\<think>\n'
	assert prepare_prompt('Use \\<think> in this example', 'qwen35', false)! == 'Use \\<think> in this example'
}

fn test_select_automatic_or_fixed_generation() ! {
	assert parse_options(['-m', 'model.gguf'])!.predict == none
	assert parse_options(['-m', 'model.gguf', '-n', 'auto'])!.predict? == automatic_tokens
	assert parse_options(['-m', 'model.gguf', '--auto'])!.predict? == automatic_tokens
	opts := parse_options(['-m', 'model.gguf', '--until-answer', '-n', '128'])!
	assert opts.until_answer
	assert opts.predict? == 128
}

fn test_select_projection_backend() ! {
	assert parse_options(['-m', 'model.gguf'])!.engine.backend == .cpu
	assert parse_options(['-m', 'model.gguf', '--gpu'])!.engine.backend == .gpu
	assert parse_options(['-m', 'model.gguf', '--backend', 'vulkan'])!.engine.backend == .vulkan
	assert parse_options(['-m', 'model.gguf', '--gpu', '--backend', 'cuda'])!.engine.backend == .cuda
}

fn test_model_budgets_in_mib() ! {
	defaults := parse_options(['-m', 'model.gguf'])!
	assert defaults.engine.max_model_bytes == u64(12) * 1024 * 1024 * 1024
	opts := parse_options(['-m', 'model.gguf', '--model-budget-mib', '16384', '--host-weight-budget-mib',
		'512', '--gpu-budget-mib', '8192', '--cache-budget-mib', '32'])!
	assert opts.engine.max_model_bytes == u64(16384) * 1024 * 1024
	assert opts.engine.max_decoded_weight_bytes == u64(512) * 1024 * 1024
	assert opts.engine.max_gpu_weight_bytes == u64(8192) * 1024 * 1024
	assert opts.engine.max_cache_bytes == u64(32) * 1024 * 1024
}

fn test_answer_output_stops_a_repeated_phrase() {
	mut output := AnswerOutput{}
	mut actual := ''
	parts := ['何か', 'お手伝い', 'できます', 'か？\n']
	for repeat in 0 .. 3 {
		for id, part in parts {
			visible, stopped := output.push(id, part)
			actual += visible
			assert stopped == (repeat == 2 && id == parts.len - 1)
		}
	}
	assert actual == parts.join('')
	assert output.tail() == ''
}

fn test_answer_output_preserves_a_short_repeat_at_eos() {
	mut output := AnswerOutput{}
	mut actual := ''
	for _ in 0 .. 2 {
		for id, part in ['this ', 'phrase ', 'is ', 'intentional\n'] {
			visible, stopped := output.push(id, part)
			assert !stopped
			actual += visible
		}
	}
	assert actual + output.tail() == 'this phrase is intentional\nthis phrase is intentional\n'
}

fn test_answer_output_resumes_streaming_after_a_shared_prefix() {
	mut output := AnswerOutput{}
	mut actual := ''
	for id in [0, 1, 2, 3, 0, 1, 2, 4] {
		visible, stopped := output.push(id, ['one ', 'two ', 'three ', 'four\n', 'five\n'][id])
		assert !stopped
		actual += visible
	}
	assert actual == 'one two three four\none two three five\n'
	assert output.tail() == ''
}
