module engine

import encoding.binary
import encoding.hex
import json2
import math
import os

fn test_audio_stream_waits_for_a_complete_window_and_drains_once() ! {
	assert gemma4_audio_stream_frames(160) == 0
	assert gemma4_audio_stream_frames(161) == 1
	assert gemma4_audio_stream_frames(640) == 3
	assert gemma4_audio_stream_frames(641) == 4
	assert gemma4_audio_stream_frames(7680) == 47
	assert gemma4_audio_stream_frames(7681) == 48
	unused := ClippedProjection{ weight: &WeightMatrix{} }
	encoder := Gemma4Audio{ input: unused, output: unused }
	mut stream := AudioStream{
		encoder:    encoder
		projector:  &AudioProjector{ encoder: encoder }
		step_size:  gemma4_audio_step_frames
		delimiters: MediaDelimiters{ begin: 21, end: 22 }
		begin_row:  [f32(1)]
		end_row:    [f32(2)]
	}
	stream.push([f32(0)])!
	pause := stream.flush(false)!
	assert pause == 0
	empty := stream.step()!
	assert empty.row_count() == 0 && !empty.eof
	finish := stream.flush(true)!
	assert finish == 0
	final := stream.step()!
	assert final.begin_token == ?int(21) && final.end_token == ?int(22)
	assert final.rows() == [[f32(1)], [f32(2)]] && !final.eof
	assert stream.encoded_rows() == 0
	eof := stream.step()!
	assert eof.eof && eof.row_count() == 0
}

struct WavDecoderCase {
	name    string
	wav     string
	samples []f32
}

struct WavDecoderReference {
	reference string
	cases     []WavDecoderCase
}

fn load_wav_test_reference() !WavDecoderReference {
	path := os.join_path(@VMODROOT, 'tests', 'reference', 'wav.json')
	return json2.decode[WavDecoderReference](os.read_file(path)!)!
}

fn test_wav_decoder_matches_pinned_miniaudio() ! {
	reference := load_wav_test_reference()!
	assert reference.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	assert reference.cases.len == 13
	for spec in reference.cases {
		actual := decode_audio_wav(hex.decode(spec.wav)!)!
		assert actual.len == spec.samples.len, spec.name
		for i, expected in spec.samples {
			assert math.abs(actual[i] - expected) < 0.000002, '${spec.name} sample ${i}'
		}
	}
}

fn test_wav_adpcm_rejects_invalid_blocks_and_checks_the_sample_budget() ! {
	reference := load_wav_test_reference()!
	ms := hex.decode(reference.cases[9].wav)!
	ima := hex.decode(reference.cases[11].wav)!
	mut bad_predictor := ms.clone()
	bad_predictor[90] = 7
	mut bad_fact := ms.clone()
	binary.little_endian_put_u32_at(mut bad_fact, 100, 78)
	mut bad_index := ima.clone()
	bad_index[50] = 89
	mut bad_group := ima.clone()
	// The last IMA block needs all four encoded bytes for its channel group.
	binary.little_endian_put_u32_at(mut bad_group, 19, 44)
	for invalid in [bad_predictor, bad_fact, bad_index, bad_group] {
		if _ := decode_audio_wav(invalid) {
			assert false, 'accepted corrupt WAV ADPCM input'
		}
	}
	if _ := decode_audio_wav(ms, max_samples: 20) {
		assert false, 'accepted WAV ADPCM over the decoded sample budget'
	}
	// The coefficient table is part of the format. Set predictor 5 to zero.
	mut custom := ms.clone()
	binary.little_endian_put_u32_at(mut custom, 0, 62)
	decoded := decode_audio_wav(custom)!
	assert decoded[..3] == [f32(200) / 32768, f32(-1000) / 32768, f32(-912) / 32768]
}

fn test_wav_pcm16_stereo_with_an_odd_metadata_chunk() ! {
	mut wav := 'RIFF'.bytes()
	wav << [u8(0), 0, 0, 0]
	wav << 'WAVEfmt '.bytes()
	wav << [u8(16), 0, 0, 0, 1, 0, 2, 0, 128, 62, 0, 0, 0, 250, 0, 0, 4, 0, 16, 0]
	wav << 'JUNK'.bytes()
	wav << [u8(1), 0, 0, 0, 7, 0]
	wav << 'data'.bytes()
	wav << [u8(8), 0, 0, 0, 255, 127, 0, 128, 0, 64, 0, 0]
	binary.little_endian_put_u32_at(mut wav, u32(wav.len - 8), 4)
	assert decode_audio_wav(wav)! == [f32(-1.0 / 65536), 0.25]
	if _ := decode_audio_wav(wav, max_samples: 1) {
		assert false, 'decoded WAV beyond the requested sample budget'
	}
	mut slow := wav.clone()
	binary.little_endian_put_u32_at(mut slow, 1, 24)
	binary.little_endian_put_u32_at(mut slow, 4, 28)
	if _ := decode_audio_wav(slow, max_samples: 2) {
		assert false, 'expanded WAV beyond the requested sample budget'
	}
	mut malformed := wav.clone()
	binary.little_endian_put_u32_at(mut malformed, 44100, 24)
	for invalid in [wav[..wav.len - 1], malformed, 'RIFF'.bytes()] {
		if _ := decode_audio_wav(invalid) {
			assert false, 'decoded malformed WAV data'
		}
	}
}

fn test_qwen3_audio_mel_matches_pinned_values() {
	mut samples := []f32{len: 973}
	for i in 0 .. samples.len {
		wave := ((i * 97) % 3072 - 1536) * (1 + i / 160)
		offset := (1049 - (i * i * 31) % 1049) % 1049 - 524
		samples[i] = f32(wave + offset) / 32768
	}
	filters := new_qwen_audio_mel_filters()
	mel := filters.log_mel(samples)
	assert mel.len == 6 * qwen_audio_mel_bins
	// Qwen3-ASR inp_chunks captured from the pinned CPU graph before convolution.
	bins := [0, 4, 2, 13, 27, 39, 64, 84, 103, 127]
	frames := [0, 1, 5, 3, 2, 4, 0, 4, 1, 5]
	expected := [f32(0.365389645), 0.329148412, -0.113187075, 0.305478275, 0.278649390, 0.383318245,
		0.093187451, 0.247715354, -0.001109719, 0.452902615]
	for i, expected_value in expected {
		assert math.abs(mel[frames[i] * qwen_audio_mel_bins + bins[i]] - expected_value) < 0.00005
	}
	silence := filters.log_mel([f32(0)])
	assert silence.len == qwen_audio_mel_bins
	assert silence.all(math.abs(it - f32(-0.80618)) < 0.00001)
	assert [1, 8, 9, 99, 100, 101, 799, 800, 801, 1100].map(qwen_audio_rows(it)) ==
		[1, 1, 2, 13, 13, 14, 104, 104, 105, 143]
}

fn test_gemma4_audio_uses_semicausal_frames_and_two_stride_two_convolutions() {
	assert [1, 2, 160, 320, 321, 480, 481, 640, 641].map(gemma4_audio_frames(it)) ==
		[0, 1, 1, 1, 2, 2, 3, 3, 4]
	assert gemma4_audio_segment_rows(641) == 1
	assert gemma4_audio_segment_rows(801) == 2
	assert gemma4_audio_segment_rows(gemma4_audio_segment) == 750
	filters := new_gemma4_audio_mel(128)
	silence := []f32{len: 161}
	mel := filters.log_mel(silence, gemma4_audio_frames(silence.len), -gemma4_audio_window / 2)
	assert mel.len == 128
	assert mel.all(math.abs(it - math.logf(0.001)) < 0.000001)
}
