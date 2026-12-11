module engine

@[params]
pub struct AudioDecodeOptions {
pub:
	// Zero leaves the output length limited only by the addressable array size.
	max_samples int
}

// decode_audio recognizes little-endian RIFF/WAVE, native FLAC, and MPEG audio.
// It returns mono 16 kHz samples for the audio projector.
pub fn decode_audio(data []u8, options AudioDecodeOptions) ![]f32 {
	if data.len >= 4 {
		match data[..4].bytestr() {
			'RIFF' { return decode_audio_wav(data, max_samples: options.max_samples) }
			'fLaC' { return decode_audio_flac(data, options) }
			else {}
		}
		if data[..3].bytestr() == 'ID3' || (data[0] == 0xff && data[1] & 0xe0 == 0xe0) {
			return decode_audio_mpeg(data, options)
		}
	}
	return error('expected a RIFF/WAVE, native FLAC, or MPEG audio file')
}

fn checked_audio_samples(frames u64, rate u32, max_samples int) !int {
	limit := u64(max_int) / sizeof(f32)
	if frames == 0 || frames > limit {
		return error('audio sample count is outside the supported range')
	}
	count := audio_output_frames(frames, rate)
	if count == 0 || count > limit {
		return error('resampled audio sample count is outside the supported range')
	}
	if max_samples < 0 || (max_samples > 0 && count > u64(max_samples)) {
		return error('decoded audio exceeds the sample budget')
	}
	return int(count)
}
