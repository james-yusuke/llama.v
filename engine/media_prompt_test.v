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

fn test_video_prompt_inserts_timestamps_after_the_matching_frames() ! {
	tokens := ['<bos>', '<eos>', '<|image>', '<image|>', '<|audio>', '<audio|>', 'V', 'i', 'd',
		'e', 'o', ':', '[', '0', 'm', '.', 's', ']', '5', 'x']
	mut pieces := map[string]int{}
	for id in 6 .. tokens.len {
		pieces[tokens[id]] = id
	}
	mut model := &Model{
		arch:      'gemma-embedding2'
		config:    Config{ dim: 1, context: 64 }
		tokenizer: Tokenizer{
			tokens:      tokens
			scores:      []f32{len: tokens.len}
			vocab:       pieces
			spm_special: [2, 3, 4, 5]
			bos:         0
			eos:         1
			add_bos:     true
			add_eos:     true
		}
	}
	frames := [ImageEmbedding{ rows: [[f32(1)]] }, ImageEmbedding{ rows: [[f32(2)]] }]
	video := new_video_embedding(frames, fps: 2, timestamp_interval_ms: 250)!
	audio := AudioEmbedding{ rows: [[f32(3)]] }
	prompt := model.prepare_media_prompt('x<__media__><__media__>', [
		MediaInput(video),
		MediaInput(audio),
	],
		48)!
	assert video.row_count() == 2 && video.frame_count() == 2
	assert prompt.positions == [
		0,
		19,
		6,
		7,
		8,
		9,
		10,
		11,
		2,
		-1,
		3,
		12,
		13,
		14,
		13,
		15,
		13,
		13,
		16,
		17,
		2,
		-1,
		3,
		12,
		13,
		14,
		13,
		15,
		18,
		13,
		16,
		17,
		4,
		-1,
		5,
		1,
	]
	no_timestamps := new_video_embedding(frames, timestamp_interval_ms: 0)!
	short := model.prepare_media_prompt('<__media__>', [MediaInput(no_timestamps)], 64)!
	assert short.positions == [0, 6, 7, 8, 9, 10, 11, 2, -1, 3, 2, -1, 3, 1]
	if _ := model.prepare_media_prompt('<__media__>', [MediaInput(no_timestamps)], 13) {
		assert false, 'accepted video beyond the prompt capacity'
	}
	if _ := new_video_embedding(frames, fps: 0) {
		assert false, 'accepted a video with no frame rate'
	}
}

fn test_video_timestamps_round_ties_to_even() {
	assert video_timestamp(125) == '[0m0.12s]'
	assert video_timestamp(375) == '[0m0.38s]'
	assert video_timestamp(625) == '[0m0.62s]'
	assert video_timestamp(600125) == '[10m0.12s]'
}
