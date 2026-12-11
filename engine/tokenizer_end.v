module engine

// End markers follow llama.cpp v1.1.1. See licenses/llama.cpp.txt.
const turn_end_markers = ['<|eot_id|>', '<|eot|>', '<|im_end|>', '<|end|>', '<|return|>', '<|call|>',
	'<|flush|>', '<|calls|>', '<end_of_turn>', '<|endoftext|>', '</s>', '<|eom_id|>', '<EOT>',
	'_<EOT>', '[EOT]', '[EOS]', '<|end_of_text|>', '<end_of_utterance>', '<eos>', '<turn|>',
	'<|tool_response>', '<｜end▁of▁sentence｜>', '[e~[', '<|ifm|im_end|>']

const fim_pad_markers = ['<|fim_pad|>', '<fim-pad>', '<fim_pad>', '<PAD>', '[PAD]']
const fim_repo_markers = ['<|fim_repo|>', '<|repo_name|>', '<fim-repo>', '<REPO>', '<reponame>']
const fim_separator_markers = ['<|file_sep|>', '<|plamo:file_separator|>']

const infill_end_markers = ['<|eot_id|>', '<|im_end|>', '<|end|>', '<end_of_turn>', '<|endoftext|>',
	'<|end_of_text|>', '<EOT>', '_<EOT>', '[EOT]', '<｜end▁of▁sentence｜>', '<end_of_utterance>']

fn infill_end_token(g &Gguf, tokens []string, eos int) !int {
	id := g.optional[u32]('tokenizer.ggml.eot_token_id', max_u32)!
	if id < u32(tokens.len) {
		return int(id)
	}
	for candidate, token in tokens {
		if token in infill_end_markers {
			return candidate
		}
	}
	return eos
}

fn end_token_ids(g &Gguf, tokens []string, eos int) !map[int]bool {
	mut ids := {
		eos: true
	}
	for suffix in ['eot', 'eom'] {
		id := g.optional[u32]('tokenizer.ggml.${suffix}_token_id', max_u32)!
		if id < u32(tokens.len) {
			ids[int(id)] = true
		}
	}
	mut markers := map[string]int{}
	for id, token in tokens {
		if token in turn_end_markers || token in fim_pad_markers || token in fim_repo_markers
			|| token in fim_separator_markers {
			markers[token] = id
		}
	}
	for marker in turn_end_markers {
		if id := markers[marker] {
			ids[id] = true
		}
	}
	for field, aliases in {
		'pad': fim_pad_markers
		'rep': fim_repo_markers
		'sep': fim_separator_markers
	} {
		id := g.optional[u32]('tokenizer.ggml.fim_${field}_token_id', max_u32)!
		if id < u32(tokens.len) {
			ids[int(id)] = true
			continue
		}
		for marker in aliases {
			if fallback := markers[marker] {
				ids[fallback] = true
				break
			}
		}
	}
	if ('<|return|>' in markers && '<|call|>' in markers)
		|| ('<|flush|>' in markers && ('<|calls|>' in markers || '<|call|>' in markers)) {
		if end := markers['<|end|>'] {
			ids.delete(end)
		}
	}
	if '<|tool_response>' in markers {
		if normal := markers['</s>'] {
			ids.delete(normal)
		}
	}
	return ids
}
