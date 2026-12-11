module engine

import encoding.binary
import math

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
