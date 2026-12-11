module engine

import math

const mp3_qmf_history_size = 15 * 64
const mp3_qmf_work_size = (15 + mp3_slots) * 64

// Factored 32-point synthesis DCT. Samples stay in subband-major order.
fn mp3_synthesis_dct(mut samples []f32, slots int) {
	for slot in 0 .. slots {
		mut partial := [4][8]f32{}
		for i in 0 .. 8 {
			x0 := samples[slot + i * mp3_slots]
			x1 := samples[slot + (15 - i) * mp3_slots]
			x2 := samples[slot + (16 + i) * mp3_slots]
			x3 := samples[slot + (31 - i) * mp3_slots]
			sum_outer := x0 + x3
			sum_inner := x1 + x2
			difference_inner := (x1 - x2) * mp3_dct_secants[3 * i]
			difference_outer := (x0 - x3) * mp3_dct_secants[3 * i + 1]
			secant := mp3_dct_secants[3 * i + 2]
			partial[0][i] = sum_outer + sum_inner
			partial[1][i] = (sum_outer - sum_inner) * secant
			partial[2][i] = difference_outer + difference_inner
			partial[3][i] = (difference_outer - difference_inner) * secant
		}
		for i in 0 .. partial.len {
			partial[i] = mp3_synthesis_dct8(partial[i])
		}
		for i in 0 .. 7 {
			index := slot + 4 * i * mp3_slots
			samples[index] = partial[0][i]
			samples[index + mp3_slots] = partial[2][i] + partial[3][i] + partial[3][i + 1]
			samples[index + 2 * mp3_slots] = partial[1][i] + partial[1][i + 1]
			samples[index + 3 * mp3_slots] = partial[2][i + 1] + partial[3][i] + partial[3][i + 1]
		}
		index := slot + 28 * mp3_slots
		samples[index] = partial[0][7]
		samples[index + mp3_slots] = partial[2][7] + partial[3][7]
		samples[index + 2 * mp3_slots] = partial[1][7]
		samples[index + 3 * mp3_slots] = partial[3][7]
	}
}

fn mp3_synthesis_dct8(x [8]f32) [8]f32 {
	mut extra := x[0] - x[7]
	mut x0 := x[0] + x[7]
	mut x7 := x[1] - x[6]
	mut x1 := x[1] + x[6]
	mut x6 := x[2] - x[5]
	x2 := x[2] + x[5]
	mut x5 := x[3] - x[4]
	mut x3 := x[3] + x[4]
	x4 := x0 - x3
	x0 += x3
	x3 = x1 - x2
	x1 += x2
	diagonal := f32(0.70710677)
	mut result := [8]f32{}
	result[0] = x0 + x1
	result[4] = (x0 - x1) * diagonal
	x5 += x6
	x6 = (x6 + x7) * diagonal
	x7 += extra
	x3 = (x3 + x4) * diagonal
	x5 -= x7 * f32(0.198912367)
	x7 += x5 * f32(0.382683432)
	x5 -= x7 * f32(0.198912367)
	x0 = extra - x6
	extra += x6
	result[1] = (extra + x7) * f32(0.50979561)
	result[2] = (x4 + x3) * f32(0.54119611)
	result[3] = (x0 - x5) * f32(0.60134488)
	result[5] = (x0 + x5) * f32(0.89997619)
	result[6] = (x4 - x3) * f32(1.30656302)
	result[7] = (extra - x7) * f32(2.56291556)
	return result
}

fn mp3_pcm16(value f32) i16 {
	if value >= f32(32766.5) {
		return 32767
	}
	if value <= f32(-32767.5) {
		return -32768
	}
	rounded := int(value + f32(0.5))
	return i16(rounded - int(rounded < 0))
}

// Match the pinned decoder's vector-lane rounding on its NEON and SSE builds.
fn mp3_polyphase_pcm16(value f32) i16 {
	$if arm64 {
		shifted := value + f32(0.5)
		rounded := int(shifted) - int(shifted < 0)
		return i16(math.max(-32768, math.min(32767, rounded)))
	} $else $if amd64 {
		bounded := math.max(f32(-32768), math.min(f32(32767), value))
		return i16(math.round_to_even(f64(bounded)))
	} $else {
		return mp3_pcm16(value)
	}
}

fn mp3_synthesis_edges(history []f32, base int) (i16, i16) {
	mut z := base
	mut a := (history[z + 14 * 64] - history[z]) * 29
	a += (history[z + 64] + history[z + 13 * 64]) * 213
	a += (history[z + 12 * 64] - history[z + 2 * 64]) * 459
	a += (history[z + 3 * 64] + history[z + 11 * 64]) * 2037
	a += (history[z + 10 * 64] - history[z + 4 * 64]) * 5153
	a += (history[z + 5 * 64] + history[z + 9 * 64]) * 6574
	a += (history[z + 8 * 64] - history[z + 6 * 64]) * 37489
	a += history[z + 7 * 64] * 75038
	z += 2
	mut b := history[z + 14 * 64] * 104
	b += history[z + 12 * 64] * 1567
	b += history[z + 10 * 64] * 9727
	b += history[z + 8 * 64] * 64019
	b += history[z + 6 * 64] * -9975
	b += history[z + 4 * 64] * -45
	b += history[z + 2 * 64] * 146
	b += history[z] * -5
	return mp3_pcm16(a), mp3_pcm16(b)
}

fn mp3_polyphase_slot(samples []f32, slot int, channels int, mut work []f32, mut pcm []i16) {
	base := slot * 64 + mp3_qmf_history_size
	pcm_start := slot * 32 * channels
	right_offset := mp3_granule_samples * (channels - 1)
	for lane in 0 .. 2 {
		source := if lane == 0 { slot } else { slot + right_offset }
		work[base + 4 * 15 + lane] = samples[source + mp3_slots * 16]
		work[base + 4 * 15 + lane + 2] = samples[source]
		work[base + 4 * 31 + lane] = samples[source + 1 + mp3_slots * 16]
		work[base + 4 * 31 + lane + 2] = samples[source + 1]
	}
	for ch in 0 .. channels {
		for time in 0 .. 2 {
			left, center := mp3_synthesis_edges(work, slot * 64 + 4 * 15 + time * 64 + ch)
			pcm[pcm_start + time * 32 * channels + ch] = left
			pcm[pcm_start + (time * 32 + 16) * channels + ch] = center
		}
	}
	for i := 14; i >= 0; i-- {
		entry := base + 4 * i
		high := slot + mp3_slots * (31 - i)
		low := slot + mp3_slots * (1 + i)
		for lane in 0 .. 2 {
			channel := lane * right_offset
			work[entry + lane] = samples[channel + high]
			work[entry + 2 + lane] = samples[channel + high + 1]
			work[entry + 64 + lane] = samples[channel + low + 1]
			work[entry - 64 + 2 + lane] = samples[channel + low]
		}
		mut a := [4]f32{}
		mut b := [4]f32{}
		for tap in 0 .. 8 {
			weight := (14 - i) * 16 + 2 * tap
			w0 := mp3_synth_window[weight]
			w1 := mp3_synth_window[weight + 1]
			for lane in 0 .. 4 {
				z := work[entry + lane - tap * 64]
				y := work[entry + lane - (15 - tap) * 64]
				difference := z * w0 - y * w1
				a[lane] += if tap & 1 == 0 { difference } else { -difference }
				b[lane] += z * w1 + y * w0
			}
		}
		for ch in 0 .. channels {
			pcm[pcm_start + (15 - i) * channels + ch] = mp3_polyphase_pcm16(a[ch])
			pcm[pcm_start + (17 + i) * channels + ch] = mp3_polyphase_pcm16(b[ch])
			pcm[pcm_start + (47 - i) * channels + ch] = mp3_polyphase_pcm16(a[ch + 2])
			pcm[pcm_start + (49 + i) * channels + ch] = mp3_polyphase_pcm16(b[ch + 2])
		}
	}
}

fn mp3_synthesis_filter(mut grbuf []f32, mut history []f32, slots int, channels int, mut pcm []i16) {
	for channel in 0 .. channels {
		start := channel * mp3_granule_samples
		mut samples := unsafe { grbuf[start..start + mp3_granule_samples] }
		mp3_synthesis_dct(mut samples, slots)
	}
	mut work := []f32{len: mp3_qmf_work_size}
	copy(mut work, history)
	for slot := 0; slot < slots; slot += 2 {
		mp3_polyphase_slot(grbuf, slot, channels, mut work, mut pcm)
	}
	for i := 0; i < history.len; i += if channels == 1 { 2 } else { 1 } {
		history[i] = work[slots * 64 + i]
	}
}
