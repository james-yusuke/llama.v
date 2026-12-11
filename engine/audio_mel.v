module engine

import math
import vsl.blas

pub const qwen_audio_sample_rate = 16000
const qwen_audio_window_frames = 800
const qwen_audio_frame_size = 400
const qwen_audio_hop_size = 160
const qwen_audio_mel_bins = 128
const qwen_audio_fft_bins = qwen_audio_frame_size / 2 + 1
const qwen_audio_mel_floor = f32(1.0 / 16777216.0)

struct QwenAudioMelFilters {
	dft    []f32
	slaney []f32
}

fn new_qwen_audio_mel_filters() QwenAudioMelFilters {
	mut cosine := []f32{len: qwen_audio_frame_size}
	mut sine := []f32{len: qwen_audio_frame_size}
	mut window := []f32{len: qwen_audio_frame_size}
	for i in 0 .. qwen_audio_frame_size {
		phase := f32(2 * math.pi * f64(i) / qwen_audio_frame_size)
		cosine[i] = math.cosf(phase)
		sine[i] = math.sinf(phase)
		window[i] = f32(0.5) * (f32(1) - cosine[i])
	}
	mut dft := []f32{len: 2 * qwen_audio_fft_bins * qwen_audio_frame_size}
	for frequency in 0 .. qwen_audio_fft_bins {
		for j in 0 .. qwen_audio_frame_size {
			index := frequency * j % qwen_audio_frame_size
			dft[frequency * qwen_audio_frame_size + j] = window[j] * cosine[index]
			dft[(frequency + qwen_audio_fft_bins) * qwen_audio_frame_size + j] = window[j] * sine[index]
		}
	}

	step := math.log(6.4) / 27
	mel_max := 15 + math.log(8) / step
	mut edges := []f64{len: qwen_audio_mel_bins + 2}
	for i in 0 .. edges.len {
		mel := mel_max * i / (qwen_audio_mel_bins + 1)
		edges[i] = if mel < 15 { mel / 0.015 } else { 1000 * math.exp((mel - 15) * step) }
	}
	mut slaney := []f32{len: qwen_audio_mel_bins * qwen_audio_fft_bins}
	for i in 0 .. qwen_audio_mel_bins {
		left, center, right := edges[i], edges[i + 1], edges[i + 2]
		scale := 2.0 / (right - left)
		for j in 0 .. qwen_audio_fft_bins {
			hz := f64(j * (qwen_audio_sample_rate / qwen_audio_frame_size))
			rise := (hz - left) / (center - left)
			fall := (right - hz) / (right - center)
			slaney[i * qwen_audio_fft_bins + j] = f32(math.max(0.0, math.min(rise, fall)) * scale)
		}
	}
	return QwenAudioMelFilters{ dft: dft, slaney: slaney }
}

fn reflect_qwen_audio(samples []f32) []f32 {
	pad := qwen_audio_frame_size / 2
	mut padded := []f32{len: samples.len + 2 * pad}
	for i in 1 .. math.min(pad + 1, samples.len) {
		padded[pad - i] = samples[i]
		padded[pad + samples.len + i - 1] = samples[samples.len - 1 - i]
	}
	copy(mut padded[pad..], samples)
	return padded
}

fn (filters &QwenAudioMelFilters) log_mel(samples []f32) []f32 {
	padded := reflect_qwen_audio(samples)
	n_frames := qwen_audio_frames(samples.len)
	mut result := []f32{len: n_frames * qwen_audio_mel_bins}
	mut peak := -f32(1e20)
	// Keep one normalization peak for the entire clip, including multiple encoder windows.
	log_scale := f32(1) / math.logf(10)
	for start := 0; start < n_frames; start += qwen_audio_window_frames {
		count := math.min(qwen_audio_window_frames, n_frames - start)
		mut spectra := []f32{len: count * 2 * qwen_audio_fft_bins}
		mut framed := []f32{len: count * qwen_audio_frame_size}
		for i in 0 .. count {
			from := (start + i) * qwen_audio_hop_size
			copy(mut framed[i * qwen_audio_frame_size..], padded[from..from + qwen_audio_frame_size])
		}
		blas.sgemm(.no_trans, .trans, count, 2 * qwen_audio_fft_bins, qwen_audio_frame_size, 1, framed, qwen_audio_frame_size,
			filters.dft, qwen_audio_frame_size, 0, mut spectra, 2 * qwen_audio_fft_bins)
		mut power := []f32{len: count * qwen_audio_fft_bins}
		for i in 0 .. count {
			for j in 0 .. qwen_audio_fft_bins {
				real := spectra[i * 2 * qwen_audio_fft_bins + j]
				imag := spectra[i * 2 * qwen_audio_fft_bins + j + qwen_audio_fft_bins]
				power[i * qwen_audio_fft_bins + j] = real * real + imag * imag
			}
		}
		mut mel := []f32{len: count * qwen_audio_mel_bins}
		blas.sgemm(.no_trans, .trans, count, qwen_audio_mel_bins, qwen_audio_fft_bins, 1, power, qwen_audio_fft_bins,
			filters.slaney, qwen_audio_fft_bins, 0, mut mel, qwen_audio_mel_bins)
		for i, value in mel {
			logged := math.logf(math.max(qwen_audio_mel_floor, value)) * log_scale
			result[start * qwen_audio_mel_bins + i] = logged
			peak = math.max(peak, logged)
		}
	}
	for i, value in result {
		result[i] = (math.max(value, peak - 8) + 4) / 4
	}
	return result
}

fn qwen_audio_frames(samples int) int {
	return math.max(1, samples / qwen_audio_hop_size)
}
