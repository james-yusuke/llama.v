module engine

import encoding.binary
import math

enum WavSampleKind {
	pcm8
	pcm16
	pcm24
	pcm32
	float32
	float64
	alaw
	mulaw
}

struct WavFormat {
	kind         WavSampleKind
	channels     int
	rate         u32
	sample_bytes int
}

@[params]
pub struct WavDecodeOptions {
pub:
	// Zero leaves the output length limited only by the addressable array size.
	max_samples int
}

// decode_audio_wav decodes little-endian WAVE and produces mono 16 kHz samples.
pub fn decode_audio_wav(data []u8, options WavDecodeOptions) ![]f32 {
	if data.len < 12 || data[..4].bytestr() != 'RIFF' || data[8..12].bytestr() != 'WAVE' {
		return error('expected a little-endian RIFF/WAVE file')
	}
	riff_end := u64(binary.little_endian_u32_at(data, 4)) + 8
	if riff_end < 12 || riff_end > u64(data.len) {
		return error('invalid WAV container size')
	}
	mut format := WavFormat{}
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
				if format.channels != 0 || size < 16 {
					return error('duplicate or truncated WAV format chunk')
				}
				format = read_wav_format(data[int(offset)..int(offset + size)])!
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
	stride := format.channels * format.sample_bytes
	if stride == 0 || audio.len == 0 || audio.len % stride != 0 {
		return error('WAV requires a format chunk and complete sample frames')
	}
	frames := audio.len / stride
	count := wav_output_frames(u64(frames), format.rate)
	if count == 0 || count > u64(max_int) / sizeof(f32) || u64(frames) > u64(max_int) / sizeof(f32) {
		return error('WAV sample count is outside the supported range')
	}
	if options.max_samples < 0 || (options.max_samples > 0 && count > u64(options.max_samples)) {
		return error('decoded WAV exceeds the sample budget')
	}
	mut samples := []f32{len: frames}
	for i in 0 .. samples.len {
		mut sum := f32(0)
		for channel in 0 .. format.channels {
			at := i * stride + channel * format.sample_bytes
			sum += read_wav_sample(audio, at, format.kind)
		}
		samples[i] = sum / f32(format.channels)
	}
	if samples.any(math.is_nan(it) || math.is_inf(it, 0)) {
		return error('WAV samples must be finite')
	}
	if format.rate == qwen_audio_sample_rate {
		return samples
	}
	return resample_wav(mut samples, format.rate, int(count))
}

fn read_wav_format(format []u8) !WavFormat {
	mut encoding := binary.little_endian_u16_at(format, 0)
	channels := binary.little_endian_u16_at(format, 2)
	rate := binary.little_endian_u32_at(format, 4)
	byte_rate := binary.little_endian_u32_at(format, 8)
	block_size := binary.little_endian_u16_at(format, 12)
	bits := binary.little_endian_u16_at(format, 14)
	if encoding == 0xfffe {
		if format.len < 40 || binary.little_endian_u16_at(format, 16) < 22
			|| 18 + int(binary.little_endian_u16_at(format, 16)) > format.len {
			return error('truncated WAVEFORMATEXTENSIBLE format')
		}
		valid_bits := binary.little_endian_u16_at(format, 18)
		// PCM and IEEE float use the standard WAVE subtype GUID suffix.
		if valid_bits > bits || format[26..40] != [u8(0), 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0,
			0x38, 0x9b, 0x71] {
			return error('unsupported WAVEFORMATEXTENSIBLE subtype or precision')
		}
		encoding = binary.little_endian_u16_at(format, 24)
	}
	// The pinned miniaudio decoder supports up to 254 channels.
	if channels == 0 || channels > 254 || rate == 0 || bits == 0 || bits % 8 != 0
		|| u32(block_size) != u32(bits / 8) * channels || u64(byte_rate) != u64(rate) * block_size {
		return error('invalid WAV channel count, rate, or frame alignment')
	}
	kind := match encoding {
		1 {
			match bits {
				8 { WavSampleKind.pcm8 }
				16 { WavSampleKind.pcm16 }
				24 { WavSampleKind.pcm24 }
				32 { WavSampleKind.pcm32 }
				else { return error('unsupported WAV PCM sample width') }
			}
		}
		3 {
			match bits {
				32 { WavSampleKind.float32 }
				64 { WavSampleKind.float64 }
				else { return error('unsupported WAV IEEE float sample width') }
			}
		}
		6, 7 {
			if bits != 8 {
				return error('WAV A-law and μ-law require 8-bit samples')
			}
			if encoding == 6 { WavSampleKind.alaw } else { WavSampleKind.mulaw }
		}
		else { return error('unsupported WAV encoding') }
	}
	return WavFormat{ kind: kind, channels: int(channels), rate: rate, sample_bytes: int(bits / 8) }
}

@[direct_array_access]
fn read_wav_sample(data []u8, at int, kind WavSampleKind) f32 {
	return match kind {
		.pcm8 { f32(int(data[at]) - 128) / 128 }
		.pcm16 { f32(i16(binary.little_endian_u16_at(data, at))) / 32768 }
		.pcm24 {
			word := u32(data[at]) << 8 | u32(data[at + 1]) << 16 | u32(data[at + 2]) << 24
			f32(i32(word) >> 8) / 8388608
		}
		.pcm32 { f32(i32(binary.little_endian_u32_at(data, at))) / 2147483648.0 }
		.float32 { math.f32_from_bits(binary.little_endian_u32_at(data, at)) }
		.float64 { f32(math.f64_from_bits(binary.little_endian_u64_at(data, at))) }
		.alaw { f32(decode_wav_alaw(data[at])) / 32768 }
		.mulaw { f32(decode_wav_mulaw(data[at])) / 32768 }
	}
}

fn decode_wav_alaw(code u8) int {
	word := int(code ^ 0x55)
	segment := word >> 4 & 7
	mantissa := (word & 15) << 4
	magnitude := if segment == 0 { mantissa + 8 } else { (mantissa + 264) << (segment - 1) }
	return if word & 0x80 != 0 { magnitude } else { -magnitude }
}

fn decode_wav_mulaw(code u8) int {
	word := int(code ^ 0xff)
	segment := word >> 4 & 7
	magnitude := ((((word & 15) << 3) + 132) << segment) - 132
	return if word & 0x80 != 0 { -magnitude } else { magnitude }
}
