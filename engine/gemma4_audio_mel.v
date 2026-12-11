module engine

import math
import vsl.blas

const gemma4_audio_window = 320
const gemma4_audio_fft = 512
const gemma4_audio_bins = gemma4_audio_fft / 2 + 1
const gemma4_audio_hop = 160
const gemma4_audio_segment = 30 * qwen_audio_sample_rate
const gemma4_audio_frames_per_row = 4

struct Gemma4AudioMel {
	bins int
	dft  []f32
	htk  []f32
}

fn new_gemma4_audio_mel(bins int) Gemma4AudioMel {
	mut cosine := []f32{len: gemma4_audio_fft}
	mut sine := []f32{len: gemma4_audio_fft}
	mut window := []f32{len: gemma4_audio_window}
	for i in 0 .. gemma4_audio_fft {
		theta := (2 * f32(math.pi) * f32(i)) / gemma4_audio_fft
		cosine[i] = math.cosf(theta)
		sine[i] = math.sinf(theta)
	}
	for i in 0 .. gemma4_audio_window {
		theta := (2 * f32(math.pi) * f32(i)) / gemma4_audio_window
		window[i] = 0.5 - 0.5 * math.cosf(theta)
	}
	mut dft := []f32{len: 2 * gemma4_audio_bins * gemma4_audio_window}
	for k in 0 .. gemma4_audio_bins {
		for i, w in window {
			angle := k * i % gemma4_audio_fft
			dft[k * gemma4_audio_window + i] = w * cosine[angle]
			dft[(k + gemma4_audio_bins) * gemma4_audio_window + i] = w * sine[angle]
		}
	}

	mel_max := math.log10(1.0 + 8000.0 / 700.0)
	mut edges := []f64{len: bins + 2}
	for i in 0 .. edges.len {
		edges[i] = 700 * (math.pow(10, mel_max * f64(i) / (bins + 1)) - 1)
	}
	mut htk := []f32{len: bins * gemma4_audio_bins}
	for i in 0 .. bins {
		left, center, right := edges[i], edges[i + 1], edges[i + 2]
		for k in 0 .. gemma4_audio_bins {
			hz := f64(k * qwen_audio_sample_rate) / gemma4_audio_fft
			rise := (hz - left) / (center - left)
			fall := (right - hz) / (right - center)
			htk[i * gemma4_audio_bins + k] = f32(math.max(0.0, math.min(rise, fall)))
		}
	}
	return Gemma4AudioMel{ bins: bins, dft: dft, htk: htk }
}

fn gemma4_audio_frames(samples int) int {
	return if samples < 2 { 0 } else { math.max(1, (samples - 1) / gemma4_audio_hop) }
}

fn gemma4_audio_segment_rows(samples int) int {
	return (gemma4_audio_frames(samples) + gemma4_audio_frames_per_row - 1) / gemma4_audio_frames_per_row
}

fn (filters &Gemma4AudioMel) log_mel(samples []f32, frames int, first_offset int) []f32 {
	mut mel := []f32{len: frames * filters.bins}
	// Batch the spectral projections to bound the temporary buffers on long clips.
	for start := 0; start < frames; start += 128 {
		count := math.min(128, frames - start)
		mut framed := []f32{len: count * gemma4_audio_window}
		for i in 0 .. count {
			offset := first_offset + (start + i) * gemma4_audio_hop
			first := math.max(0, offset)
			last := math.min(samples.len, offset + gemma4_audio_window)
			copy(mut framed[i * gemma4_audio_window + first - offset..], samples[first..last])
		}
		mut spectrum := []f32{len: count * 2 * gemma4_audio_bins}
		blas.sgemm(.no_trans, .trans, count, 2 * gemma4_audio_bins, gemma4_audio_window, 1,
			framed, gemma4_audio_window, filters.dft, gemma4_audio_window, 0, mut spectrum,
			2 * gemma4_audio_bins)
		mut magnitude := []f32{len: count * gemma4_audio_bins}
		for i in 0 .. count {
			for k in 0 .. gemma4_audio_bins {
				real := spectrum[i * 2 * gemma4_audio_bins + k]
				imag := spectrum[i * 2 * gemma4_audio_bins + k + gemma4_audio_bins]
				magnitude[i * gemma4_audio_bins + k] = math.sqrtf(real * real + imag * imag)
			}
		}
		mut rows := unsafe { mel[start * filters.bins..(start + count) * filters.bins] }
		blas.sgemm(.no_trans, .trans, count, filters.bins, gemma4_audio_bins, 1, magnitude,
			gemma4_audio_bins, filters.htk, gemma4_audio_bins, 0, mut rows, filters.bins)
		for i, value in rows {
			rows[i] = math.logf(math.max(f32(0.001), value))
		}
	}
	return mel
}
