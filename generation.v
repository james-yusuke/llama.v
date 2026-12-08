module main

const chat_assistant = '<|im_start|>assistant\n'
const thinking_open = '<think>\n'
const thinking_end = '</think>'
const thinking_token_limit = 96

fn prepare_prompt(prompt string, architecture string, thinking bool) !string {
	if architecture !in ['qwen3', 'qwen3moe', 'qwen35'] {
		if thinking {
			return error('--thinking and --until-answer require a Qwen3-family model')
		}
		return prompt
	}
	// Bash preserves the backslash in $'\<think>'. Repair it at the assistant boundary.
	escaped := chat_assistant + '\\' + thinking_open
	text := if prompt.ends_with(escaped) {
		prompt[..prompt.len - escaped.len] + chat_assistant + thinking_open
	} else {
		prompt
	}
	if !thinking || text.ends_with(chat_assistant + thinking_open) {
		return text
	}
	if text.ends_with(chat_assistant) {
		return text + thinking_open
	}
	if text.starts_with('<|im_start|>') {
		return error('end the ChatML prompt with an open assistant thinking block')
	}
	if text.trim_space() == '' {
		return error('provide a question with --prompt')
	}
	return '<|im_start|>user\n${text}<|im_end|>\n' + chat_assistant + thinking_open
}

fn thinking_closure(tokenizer &Tokenizer, steps int) ![]int {
	mut ids := tokenizer.encode('\n${thinking_end}\n\n', 32)!
	if tokenizer.add_bos {
		ids = ids[1..]
	}
	if !ids.any(tokenizer.tokens[it] == thinking_end) {
		return error('the model tokenizer does not have a </think> token')
	}
	if steps <= ids.len {
		return error('leave room for an answer by increasing --ctx-size or --n-predict')
	}
	return ids
}
