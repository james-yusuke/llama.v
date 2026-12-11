module engine

fn test_mixed_media_prompt_preserves_delimiters_and_row_order() ! {
	mut model := &Model{
		arch:      'gemma-embedding2'
		config:    Config{ dim: 1, context: 11 }
		tokenizer: Tokenizer{
			tokens:      ['<bos>', '<eos>', '<|image>', '<image|>', '<|audio>', '<audio|>', 'x',
				'y']
			scores:      []f32{len: 8}
			vocab:       {
				'x': 6
				'y': 7
			}
			spm_special: [2, 3, 4, 5]
			bos:         0
			eos:         1
			add_bos:     true
			add_eos:     true
		}
	}
	image := MediaInput(ImageEmbedding{ rows: [[f32(1)]] })
	audio := MediaInput(AudioEmbedding{ rows: [[f32(2)], [f32(3)]] })
	text := 'x<__media__>y<__media__>'
	mixed := model.prepare_media_prompt(text, [image, audio], 11)!
	assert mixed.tokens() == [0, 6, 2, 3, 7, 4, 5, 1]
	assert mixed.positions == [0, 6, 2, -1, 3, 7, 4, -1, -1, 5, 1]
	assert mixed.token_count() == 11 && mixed.position_count() == 11
	swapped := model.prepare_media_prompt(text, [audio, image], 11)!
	assert swapped.positions == [0, 6, 4, -1, -1, 5, 7, 2, -1, 3, 1]
	if _ := model.prepare_media_prompt(text, [image, audio], 10) {
		assert false, 'accepted a prompt beyond its context limit'
	}
}
