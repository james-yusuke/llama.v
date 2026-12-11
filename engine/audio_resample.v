module engine

import math

// The input frame count has already been bounded by the host audio array size.
fn audio_output_frames(frames u64, input_rate u32) u64 {
	if input_rate == qwen_audio_sample_rate {
		return frames
	}
	output_rate := u64(qwen_audio_sample_rate)
	count := frames * output_rate / input_rate
	// Match the buffer length advertised by the pinned miniaudio decoder.
	whole := count * (input_rate % output_rate) + count * (input_rate / output_rate) / output_rate
	return count + u64(whole <= frames)
}

struct AudioLowPassSection {
	b0 f32
	b1 f32
	a1 f32
	a2 f32
mut:
	delay1 f32
	delay2 f32
}

fn (mut section AudioLowPassSection) filter(input f32) f32 {
	output := section.b0 * input + section.delay1
	section.delay1 = section.b1 * input - section.a1 * output + section.delay2
	section.delay2 = section.b0 * input - section.a2 * output
	return output
}

fn resample_audio(mut input []f32, input_rate u32, output_count int) ![]f32 {
	// Two biquads make the pinned fourth-order Butterworth low-pass filter.
	output_rate := u32(qwen_audio_sample_rate)
	if input_rate == output_rate {
		return input
	}
	frequency := math.pi * f64(math.min(input_rate, output_rate)) / f64(math.max(input_rate,
		output_rate))
	sine := math.sin(frequency)
	cosine := math.cos(frequency)
	mut sections := [2]AudioLowPassSection{}
	for i in 0 .. sections.len {
		q := 1 / (2 * math.cos(f64(2 * i + 1) * math.pi / 8))
		alpha := sine / (2 * q)
		denominator := 1 + alpha
		sections[i] = AudioLowPassSection{
			b0: f32((1 - cosine) / (2 * denominator))
			b1: f32((1 - cosine) / denominator)
			a1: f32(-2 * cosine / denominator)
			a2: f32((1 - alpha) / denominator)
		}
	}
	if input_rate > output_rate {
		// Downsampling removes high frequencies before interpolation.
		for mut sample in input {
			sample = sections[1].filter(sections[0].filter(sample))
		}
	}
	mut output := []f32{len: output_count}
	for i in 0 .. output.len {
		time := u64(i) * input_rate
		index := int(time / output_rate)
		if index >= input.len {
			// The decoder's advertised size can include one zero-filled frame beyond EOF.
			break
		}
		previous := if index == 0 { f32(0) } else { input[index - 1] }
		fraction := f32(time % output_rate) / f32(output_rate)
		output[i] = previous + (input[index] - previous) * fraction
		if input_rate < output_rate {
			output[i] = sections[1].filter(sections[0].filter(output[i]))
		}
	}
	if output.any(math.is_nan(it) || math.is_inf(it, 0)) {
		return error('resampling produced non-finite audio samples')
	}
	return output
}
