module engine

import encoding.binary
import math

struct WavAdpcmCoefficients {
	recent int
	older  int
}

const wav_ms_adpcm_coefficients = [
	WavAdpcmCoefficients{256, 0},
	WavAdpcmCoefficients{512, -256},
	WavAdpcmCoefficients{0, 0},
	WavAdpcmCoefficients{192, 64},
	WavAdpcmCoefficients{240, 0},
	WavAdpcmCoefficients{460, -208},
	WavAdpcmCoefficients{392, -232},
]
const wav_ms_adpcm_adaptation = [230, 230, 230, 230, 307, 409, 512, 614, 768, 614, 512, 409, 307,
	230, 230, 230]!
const wav_ima_adpcm_steps = [7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37,
	41, 45, 50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279,
	307, 337, 371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552,
	1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132,
	7845, 8630, 9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086,
	29794, 32767]!
const wav_ima_adpcm_adaptation = [-1, -1, -1, -1, 2, 4, 6, 8]!

fn read_wav_adpcm_format(fmt []u8, extensible bool, fields WavFormat) !WavFormat {
	block_frames := wav_adpcm_block_frames(fields, fields.block_bytes)!
	mut coefficients := []WavAdpcmCoefficients{}
	if fmt.len != 16 {
		if fmt.len < 18 {
			return error('truncated WAV ADPCM extension size')
		}
		extra := int(binary.little_endian_u16_at(fmt, 16))
		if extra > fmt.len - 18 || extra == 1 {
			return error('truncated WAV ADPCM format extension')
		}
		if extra >= 2 {
			declared := int(binary.little_endian_u16_at(fmt, 18))
			if declared != 0 && declared != block_frames {
				return error('WAV ADPCM samples per block disagree with block alignment')
			}
		}
		if fields.kind == .ms_adpcm && !extensible && extra != 0 {
			if extra < 4 {
				return error('truncated WAV Microsoft ADPCM coefficient count')
			}
			total := int(binary.little_endian_u16_at(fmt, 20))
			if total == 0 || total > 256 || 4 + total * 4 > extra {
				return error('invalid WAV Microsoft ADPCM coefficient table')
			}
			coefficients = []WavAdpcmCoefficients{len: total}
			for index in 0 .. total {
				offset := 22 + index * 4
				coefficients[index] = WavAdpcmCoefficients{wav_adpcm_word(fmt, offset), wav_adpcm_word(fmt, offset + 2)}
			}
		}
	}
	return WavFormat{
		...fields
		coefficients: if coefficients.len > 0 { coefficients } else { wav_ms_adpcm_coefficients }
	}
}

fn wav_adpcm_block_frames(format WavFormat, size int) !int {
	if format.kind == .ms_adpcm {
		payload := size - 7 * format.channels
		if payload < 0 {
			return error('truncated WAV Microsoft ADPCM block header')
		}
		return 2 + payload * 2 / format.channels
	}
	group_bytes := 4 * format.channels
	if size < group_bytes || size % group_bytes != 0 {
		return error('WAV IMA ADPCM requires complete channel groups in each block')
	}
	return 1 + (size - group_bytes) * 2 / format.channels
}

fn decode_wav_adpcm(audio []u8, format WavFormat, fact_frames u32, max_samples int) ![]f32 {
	block_frames := wav_adpcm_block_frames(format, format.block_bytes)!
	mut frames := u64(audio.len / format.block_bytes) * u64(block_frames)
	tail := audio.len % format.block_bytes
	if tail > 0 {
		frames += u64(wav_adpcm_block_frames(format, tail)!)
	}
	// The pinned RIFF decoder uses fact for Microsoft ADPCM and the blocks for IMA.
	if format.kind == .ms_adpcm && fact_frames != 0 {
		if u64(fact_frames) > frames {
			return error('WAV ADPCM fact count exceeds the available frames')
		}
		frames = u64(fact_frames)
	}
	count := checked_audio_samples(frames, format.rate, max_samples)!
	mut samples := []f32{len: int(frames)}
	mut written := 0
	mut start := 0
	for start < audio.len && written < samples.len {
		size := math.min(format.block_bytes, audio.len - start)
		block := audio[start..start + size]
		available := math.min(block_frames, samples.len - written)
		// Block and output sizes were validated before allocating the sample buffer.
		mut output := unsafe { samples[written..written + available] }
		if format.kind == .ms_adpcm {
			decode_ms_adpcm_block(block, format, mut output)!
		} else {
			decode_ima_adpcm_block(block, format.channels, mut output)!
		}
		written += available
		start += size
	}
	return resample_audio(mut samples, format.rate, count)
}

fn wav_adpcm_word(data []u8, offset int) int {
	return int(i16(binary.little_endian_u16_at(data, offset)))
}

struct WavMsAdpcmState {
	coefficients WavAdpcmCoefficients
mut:
	recent int
	older  int
	delta  i64
}

fn (mut state WavMsAdpcmState) step(code u8) int {
	prediction := (i64(state.recent) * state.coefficients.recent +
		i64(state.older) * state.coefficients.older) >> 8
	nibble := int(code ^ 8) - 8
	decoded := int(math.max(i64(-32768), math.min(i64(32767), prediction + i64(nibble) * state.delta)))
	adapted := (i64(wav_ms_adpcm_adaptation[code]) * state.delta) >> 8
	state.delta = math.max(i64(16), math.min(i64(0x7fffffff), adapted))
	state.older = state.recent
	state.recent = decoded
	return decoded
}

fn decode_ms_adpcm_block(block []u8, format WavFormat, mut output []f32) ! {
	channels := format.channels
	scale := f32(1) / f32(32768 * channels)
	mut state := [2]WavMsAdpcmState{}
	mut recent := 0
	mut older := 0
	for channel in 0 .. channels {
		predictor := int(block[channel])
		if predictor >= format.coefficients.len {
			return error('WAV Microsoft ADPCM predictor is outside the coefficient table')
		}
		state[channel] = WavMsAdpcmState{
			coefficients: format.coefficients[predictor]
			delta:        i64(wav_adpcm_word(block, channels + 2 * channel))
			recent:       wav_adpcm_word(block, 3 * channels + 2 * channel)
			older:        wav_adpcm_word(block, 5 * channels + 2 * channel)
		}
		recent += state[channel].recent
		older += state[channel].older
	}
	output[0] = f32(older) * scale
	if output.len > 1 {
		output[1] = f32(recent) * scale
	}
	if channels == 1 {
		for index in 2 .. output.len {
			byte := block[7 + (index - 2) / 2]
			code := if index % 2 == 0 { byte >> 4 } else { byte & 15 }
			output[index] = f32(state[0].step(code)) * scale
		}
	} else {
		for index in 2 .. output.len {
			byte := block[14 + index - 2]
			output[index] = f32(state[0].step(byte >> 4) + state[1].step(byte & 15)) * scale
		}
	}
}

struct WavImaAdpcmState {
mut:
	predictor int
	index     int
}

fn (mut state WavImaAdpcmState) step(code u8) int {
	step := wav_ima_adpcm_steps[state.index]
	magnitude := (step >> 3) + int(code & 1) * (step >> 2) + int((code >> 1) & 1) * (step >> 1) +
		int((code >> 2) & 1) * step
	delta := if code & 8 != 0 { -magnitude } else { magnitude }
	state.predictor = math.max(-32768, math.min(32767, state.predictor + delta))
	index := state.index + wav_ima_adpcm_adaptation[code & 7]
	state.index = math.max(0, math.min(wav_ima_adpcm_steps.len - 1, index))
	return state.predictor
}

fn decode_ima_adpcm_block(block []u8, channels int, mut output []f32) ! {
	scale := f32(1) / f32(32768 * channels)
	mut state := [2]WavImaAdpcmState{}
	mut first := 0
	for channel in 0 .. channels {
		offset := 4 * channel
		index := int(block[offset + 2])
		if index >= wav_ima_adpcm_steps.len {
			return error('WAV IMA ADPCM step index is outside the step table')
		}
		state[channel] = WavImaAdpcmState{
			predictor: wav_adpcm_word(block, offset)
			index:     index
		}
		first += state[channel].predictor
	}
	output[0] = f32(first) * scale
	for index in 1 .. output.len {
		coded := index - 1
		// Eight samples occupy four bytes for each channel, left group first.
		offset := (coded / 8 + 1) * 4 * channels + coded % 8 / 2
		shift := (coded % 2) * 4
		mut sum := 0
		for channel in 0 .. channels {
			code := (block[offset + 4 * channel] >> shift) & 15
			sum += state[channel].step(code)
		}
		output[index] = f32(sum) * scale
	}
}
