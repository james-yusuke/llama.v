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
	ms_adpcm
	ima_adpcm
}

struct WavFormat {
	kind         WavSampleKind
	channels     int
	rate         u32
	block_bytes  int
	coefficients []WavAdpcmCoefficients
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
	mut fact_frames := u32(0)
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
			'fact' {
				if size >= 4 && fact_frames == 0 {
					fact_frames = binary.little_endian_u32_at(data, int(offset))
				}
			}
			else {}
		}
		start = next
	}
	audio := data[audio_start..audio_end]
	if format.kind in [.ms_adpcm, .ima_adpcm] {
		return decode_wav_adpcm(audio, format, fact_frames, options.max_samples)
	}
	stride := format.block_bytes
	if stride == 0 || audio.len == 0 || audio.len % stride != 0 {
		return error('WAV requires a format chunk and complete sample frames')
	}
	frames := audio.len / stride
	count := checked_audio_samples(u64(frames), format.rate, options.max_samples)!
	sample_bytes := stride / format.channels
	mut samples := []f32{len: frames}
	for i in 0 .. samples.len {
		mut sum := f32(0)
		for channel in 0 .. format.channels {
			at := i * stride + channel * sample_bytes
			sum += read_wav_sample(audio, at, format.kind)
		}
		samples[i] = sum / f32(format.channels)
	}
	if samples.any(math.is_nan(it) || math.is_inf(it, 0)) {
		return error('WAV samples must be finite')
	}
	return resample_audio(mut samples, format.rate, count)
}

fn read_wav_format(format []u8) !WavFormat {
	mut encoding := binary.little_endian_u16_at(format, 0)
	channels := binary.little_endian_u16_at(format, 2)
	rate := binary.little_endian_u32_at(format, 4)
	byte_rate := binary.little_endian_u32_at(format, 8)
	block_size := binary.little_endian_u16_at(format, 12)
	bits := binary.little_endian_u16_at(format, 14)
	extensible := encoding == 0xfffe
	if extensible {
		if format.len < 40 || binary.little_endian_u16_at(format, 16) < 22
			|| 18 + int(binary.little_endian_u16_at(format, 16)) > format.len {
			return error('truncated WAVEFORMATEXTENSIBLE format')
		}
		valid_bits := binary.little_endian_u16_at(format, 18)
		// The WAVE subtype GUID stores the codec tag in its first word.
		if format[26..40] != [u8(0), 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71] {
			return error('unsupported WAVEFORMATEXTENSIBLE subtype')
		}
		encoding = binary.little_endian_u16_at(format, 24)
		// The same extension field holds samples per block for compressed audio.
		if encoding !in [u16(2), 0x11] && valid_bits > bits {
			return error('invalid WAVEFORMATEXTENSIBLE sample precision')
		}
	}
	// The pinned miniaudio decoder supports up to 254 channels.
	if channels == 0 || channels > 254 || rate == 0 {
		return error('invalid WAV channel count or sample rate')
	}
	if encoding in [u16(2), 0x11] {
		if channels > 2 || bits != 4 {
			return error('WAV ADPCM requires 4-bit mono or stereo blocks')
		}
		return read_wav_adpcm_format(format, extensible, WavFormat{
			kind:        if encoding == 2 { .ms_adpcm } else { .ima_adpcm }
			channels:    int(channels)
			rate:        rate
			block_bytes: int(block_size)
		})
	}
	if bits == 0 || bits % 8 != 0
		|| u32(block_size) != u32(bits / 8) * channels || u64(byte_rate) != u64(rate) * block_size {
		return error('invalid WAV sample width, byte rate, or frame alignment')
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
	return WavFormat{ kind: kind, channels: int(channels), rate: rate, block_bytes: int(block_size) }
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
		.ms_adpcm, .ima_adpcm { panic('WAV ADPCM must be decoded by block') }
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
