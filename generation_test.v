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
	assert parse_options(['-m', 'model.gguf'])!.backend == .cpu
	assert parse_options(['-m', 'model.gguf', '--gpu'])!.backend == .gpu
	assert parse_options(['-m', 'model.gguf', '--backend', 'vulkan'])!.backend == .vulkan
	assert parse_options(['-m', 'model.gguf', '--gpu', '--backend', 'cuda'])!.backend == .cuda
}
