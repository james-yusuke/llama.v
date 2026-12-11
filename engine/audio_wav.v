module engine

import encoding.binary

// decode_audio_wav reads a little-endian 16 kHz PCM16 WAV and averages stereo channels.
pub fn decode_audio_wav(data []u8) ![]f32 {
	if data.len < 12 || data[..4].bytestr() != 'RIFF' || data[8..12].bytestr() != 'WAVE' {
		return error('expected a little-endian RIFF/WAVE file')
	}
	riff_end := u64(binary.little_endian_u32_at(data, 4)) + 8
	if riff_end < 12 || riff_end > u64(data.len) {
		return error('invalid WAV container size')
	}
	mut channels := 0
	mut audio_start := 0
	mut audio_end := 0
	for start := u64(12); start < riff_end; {
		if riff_end - start < 8 {
			return error('truncated WAV chunk header')
		}
		chunk := data[int(start)..int(start + 4)].bytestr()
		size := u64(binary.little_endian_u32_at(data, int(start + 4)))
		offset := start + 8
		next := offset + size + size % 2
		if next > riff_end {
			return error('truncated WAV chunk')
		}
		match chunk {
			'fmt ' {
				if channels != 0 || size < 16 {
					return error('duplicate or truncated WAV format chunk')
				}
				channels = read_wav_channels(data[int(offset)..int(offset + size)])!
			}
			'data' {
				if audio_end != 0 || size == 0 {
					return error('duplicate or empty WAV data chunk')
				}
				audio_start = int(offset)
				audio_end = int(offset + size)
			}
			else {}
		}
		start = next
	}
	audio := data[audio_start..audio_end]
	if channels == 0 || audio.len == 0 || audio.len % (channels * 2) != 0 {
		return error('WAV requires a format chunk and complete PCM sample frames')
	}
	mut samples := []f32{len: audio.len / (2 * channels)}
	scale := f32(1) / (32768 * channels)
	for i in 0 .. samples.len {
		mut sum := 0
		for channel in 0 .. channels {
			at := 2 * (i * channels + channel)
			sum += int(i16(binary.little_endian_u16_at(audio, at)))
		}
		samples[i] = f32(sum) * scale
	}
	return samples
}

fn read_wav_channels(format []u8) !int {
	encoding := binary.little_endian_u16_at(format, 0)
	channels := binary.little_endian_u16_at(format, 2)
	rate := binary.little_endian_u32_at(format, 4)
	byte_rate := binary.little_endian_u32_at(format, 8)
	block_size := binary.little_endian_u16_at(format, 12)
	bits := binary.little_endian_u16_at(format, 14)
	if encoding != 1 || channels !in [u16(1), 2] || rate != qwen_audio_sample_rate || bits != 16
		|| block_size != 2 * channels || byte_rate != rate * block_size {
		return error('audio input requires 16 kHz mono or stereo PCM16 WAV')
	}
	return int(channels)
}
