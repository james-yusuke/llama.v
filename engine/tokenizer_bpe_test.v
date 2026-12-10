module engine

fn test_qwen35_keeps_combining_marks_with_letters() {
	text := 'é_ภาษา 42'
	mut pieces := []string{}
	for start := 0; start < text.len; {
		end := bpe_chunk_end(text, start, true, 1)
		pieces << text[start..end]
		start = end
	}
	assert pieces == ['é', '_ภาษา', ' ', '4', '2']
	assert qwen2_chunk_end(text, 0) == 1
}

fn test_llama3_groups_up_to_three_unicode_numbers() {
	text := "I'LL write １２34567. 日本語\n"
	mut chunks := []string{}
	for start := 0; start < text.len; {
		end := bpe_chunk_end(text, start, false, 3)
		chunks << text[start..end]
		start = end
	}
	assert chunks == ['I', "'LL", ' write', ' ', '１２3', '456', '7', '.', ' 日本語', '\n']
}

fn test_smollm_pretokenization_boundaries() {
	text := "It's  42\t日本 😀\r\n"
	mut chunks := []string{}
	for start := 0; start < text.len; {
		end := gpt2_chunk_end(text, start, true)
		chunks << text[start..end]
		start = end
	}
	assert chunks == ['It', "'s", '  ', '4', '2', '\t', '日本', ' 😀', '\r\n']
}

fn test_gpt2_pretokenization_keeps_numeric_runs() {
	text := "It's  42\t日本 😀\r\n"
	mut chunks := []string{}
	for start := 0; start < text.len; {
		end := gpt2_chunk_end(text, start, false)
		chunks << text[start..end]
		start = end
	}
	assert chunks == ['It', "'s", ' ', ' 42', '\t', '日本', ' 😀', '\r\n']
}

fn test_qwen2_pretokenization_boundaries() {
	text := "I'LLve\t日本 !?\r\n \t\n @abc  42　⓵  "
	mut chunks := []string{}
	for start := 0; start < text.len; {
		end := qwen2_chunk_end(text, start)
		chunks << text[start..end]
		start = end
	}
	assert chunks == ['I', "'LL", 've', '\t日本', ' !?\r\n', ' \t\n', ' @', 'abc', ' ', ' ',
		'4', '2', '　', '⓵', '  ']
}

fn test_bpe_merge_rank_and_special_tokens() ! {
	mut alphabet := []string{len: 256}
	alphabet[`a`] = 'a'
	alphabet[`b`] = 'b'
	alphabet[`c`] = 'c'
	alphabet[4] = 'Ą'
	alphabet[0xc3] = 'Ã'
	alphabet[0xa9] = '©'
	tokens := ['a', 'b', 'c', 'ab', 'bc', 'abc', 'Ã©', '<|im_end|>', '<|endoftext|>']
	tokenizer := Tokenizer{
		tokens:     tokens
		types:      [i32(1), 1, 1, 1, 1, 1, 1, 3, 3]
		vocab:      {
			'a':   0
			'b':   1
			'c':   2
			'ab':  3
			'bc':  4
			'abc': 5
			'Ã©':  6
		}
		end_tokens: end_token_ids(&Gguf{}, tokens, 8)!
		bpe:        BpeVocabulary{
			alphabet: alphabet
			ranks:    {
				'b c': 0
				'a b': 1
				'Ã ©': 2
			}
			bytes:    {
				`Ã`: u8(0xc3)
				`©`: u8(0xa9)
			}
			special:  {
				u8(`<`): [7, 8]
			}
		}
	}
	assert tokenizer.encode('abc<|im_end|>é', 4)! == [0, 4, 7, 6]
	assert tokenizer.encode('a\x04b', 2)! == [0, 1]
	assert tokenizer.piece(6) == 'é'
	assert tokenizer.piece(7) == ''
	assert tokenizer.is_end(7) && tokenizer.is_end(8)
	assert !tokenizer.is_end(6)
}

fn test_end_tokens_use_vocab_and_special_token_metadata() ! {
	tokens := ['eos', '</s>', 'turn', '<|fim_pad|>', '<|repo_name|>', '<|file_sep|>', 'pad', 'ordinary']
	g := Gguf{
		meta: {
			'tokenizer.ggml.eot_token_id':     Metadata(u32(2))
			'tokenizer.ggml.fim_pad_token_id': u32(6)
		}
	}
	ids := end_token_ids(&g, tokens, 0)!
	assert ids.keys().sorted() == [0, 1, 2, 4, 5, 6]
}
