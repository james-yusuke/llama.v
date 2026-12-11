module engine

import math

const mp3_granule_samples = 576
const mp3_subbands = 32
const mp3_slots = 18
const mp3_overlap_size = mp3_subbands * 9
const mp3_intensity_pan = [f32(0), 1, 0.21132487, 0.78867513, 0.36602540, 0.63397460, 0.5, 0.5,
	0.63397460, 0.36602540, 0.78867513, 0.21132487, 1, 0]!

fn mp3_mid_side(mut spectrum []f32, start int, width int) {
	for i in start .. start + width {
		left := spectrum[i]
		right := spectrum[mp3_granule_samples + i]
		spectrum[i] = left + right
		spectrum[mp3_granule_samples + i] = left - right
	}
}

fn mp3_intensity_stereo(mut spectrum []f32, mut positions [40]int, header Mp3Header, granule &Mp3Granule, bands []u8, exponent int) {
	mut top := [-1, -1, -1]!
	mut offset := mp3_granule_samples
	for band, width in bands {
		for i in offset .. offset + int(width) {
			if spectrum[i] != 0 {
				top[band % 3] = band
				break
			}
		}
		offset += int(width)
	}
	if granule.long_bands != 0 {
		maximum := math.max(top[0], math.max(top[1], top[2]))
		top = [maximum, maximum, maximum]!
	}
	windows := if granule.short_bands > 0 { 3 } else { 1 }
	default_position := if header.version == 3 { 3 } else { 0 }
	for i in 0 .. windows {
		last := bands.len - windows + i
		prior := last - windows
		positions[last] = if top[i] >= prior { default_position } else { positions[prior] }
	}
	mut start := 0
	limit := if header.version == 3 { 7 } else { 64 }
	scale := if header.mid_side() { f32(1.41421356) } else { f32(1) }
	for band, width in bands {
		position := positions[band]
		if band > top[band % 3] && position < limit {
			left, right := if header.version == 3 {
				mp3_intensity_pan[2 * position], mp3_intensity_pan[2 * position + 1]
			} else {
				attenuated := mp3_quarter_scale(1, ((position + 1) >> 1) << exponent)
				if position & 1 != 0 { attenuated, f32(1) } else { f32(1), attenuated }
			}
			for i in start .. start + int(width) {
				spectrum[mp3_granule_samples + i] = spectrum[i] * (scale * right)
				spectrum[i] *= scale * left
			}
		} else if header.mid_side() {
			mp3_mid_side(mut spectrum, start, int(width))
		}
		start += int(width)
	}
}

fn mp3_reorder_short(mut spectrum []f32, short_bands []u8, offset int) {
	mut reordered := [mp3_granule_samples]f32{}
	mut start := offset
	for group := 0; group < short_bands.len; group += 3 {
		width := int(short_bands[group])
		for bin in 0 .. width {
			for window in 0 .. 3 {
				reordered[start + 3 * bin + window] = spectrum[start + width * window + bin]
			}
		}
		start += 3 * width
	}
	for i in offset .. start {
		spectrum[i] = reordered[i]
	}
}

fn mp3_antialias(mut spectrum []f32, boundaries int) {
	for band in 0 .. boundaries {
		base := (band + 1) * mp3_slots
		for i in 0 .. 8 {
			above := spectrum[base + i]
			below := spectrum[base - 1 - i]
			cosine := mp3_alias_coefficients[0][i]
			sine := mp3_alias_coefficients[1][i]
			spectrum[base + i] = above * cosine - below * sine
			spectrum[base - 1 - i] = above * sine + below * cosine
		}
	}
}

// Factored nine-point DCT used by the long MP3 IMDCT.
fn mp3_dct3_9(y [9]f32) [9]f32 {
	mut s0 := y[0]
	mut s2 := y[2]
	mut s4 := y[4]
	mut s6 := y[6]
	mut s8 := y[8]
	mut t0 := s0 + s6 * f32(0.5)
	s0 -= s6
	mut t4 := (s4 + s2) * f32(0.93969262)
	mut t2 := (s8 + s2) * f32(0.76604444)
	s6 = (s4 - s8) * f32(0.17364818)
	s4 += s8 - s2
	s2 = s0 - s4 * f32(0.5)
	center := s4 + s0
	s8 = t0 - t2 + s6
	s0 = t0 - t4 + t2
	s4 = t0 + t4 - s6
	mut s1 := y[1]
	mut s3 := y[3] * f32(0.86602540)
	mut s5 := y[5]
	mut s7 := y[7]
	t0 = (s5 + s1) * f32(0.98480775)
	t4 = (s5 - s7) * f32(0.34202014)
	t2 = (s1 + s7) * f32(0.64278761)
	s1 = (s1 - s5 - s7) * f32(0.86602540)
	s5 = t0 - s3 - t2
	s7 = t4 - s3 - t0
	s3 = t4 + s3 - t2
	return [s4 - s7, s2 + s1, s0 - s3, s8 + s5, center, s8 - s5, s0 + s3, s2 - s1, s4 + s7]!
}

fn mp3_imdct_long(mut spectrum []f32, mut overlap []f32, band int, stop bool) {
	offset := band * mp3_slots
	history := band * 9
	window := mp3_mdct_windows[int(stop)]
	mut even := [9]f32{}
	mut odd := [9]f32{}
	even[0] = -spectrum[offset]
	odd[0] = spectrum[offset + 17]
	for i in 0 .. 4 {
		base := offset + i * 4
		odd[8 - 2 * i] = spectrum[base + 1] - spectrum[base + 2]
		even[1 + 2 * i] = spectrum[base + 1] + spectrum[base + 2]
		odd[7 - 2 * i] = spectrum[base + 4] - spectrum[base + 3]
		even[2 + 2 * i] = -(spectrum[base + 3] + spectrum[base + 4])
	}
	cosine := mp3_dct3_9(even)
	mut sine := mp3_dct3_9(odd)
	for i := 1; i < 9; i += 2 {
		sine[i] = -sine[i]
	}
	for i in 0 .. 9 {
		prior := overlap[history + i]
		w0 := mp3_mdct_twiddle_9[i]
		w1 := mp3_mdct_twiddle_9[9 + i]
		sum := cosine[i] * w1 + sine[i] * w0
		overlap[history + i] = cosine[i] * w0 - sine[i] * w1
		spectrum[offset + i] = prior * window[i] - sum * window[9 + i]
		spectrum[offset + 17 - i] = prior * window[9 + i] + sum * window[i]
	}
}

fn mp3_idct3(x0 f32, x1 f32, x2 f32) [3]f32 {
	middle := x1 * f32(0.86602540)
	base := x0 - x2 * f32(0.5)
	return [base + middle, x0 + x2, base - middle]!
}

fn mp3_imdct12(x [18]f32, window int, mut overlap [3]f32) [6]f32 {
	cosine := mp3_idct3(-x[window], x[window + 6] + x[window + 3], x[window + 12] + x[window + 9])
	mut sine := mp3_idct3(x[window + 15], x[window + 12] - x[window + 9], x[window + 6] - x[window + 3])
	sine[1] = -sine[1]
	mut result := [6]f32{}
	for i in 0 .. 3 {
		prior := overlap[i]
		w0 := mp3_mdct_twiddle_3[i]
		w1 := mp3_mdct_twiddle_3[3 + i]
		sum := cosine[i] * w1 + sine[i] * w0
		overlap[i] = cosine[i] * w0 - sine[i] * w1
		result[i] = prior * mp3_mdct_twiddle_3[2 - i] - sum * mp3_mdct_twiddle_3[5 - i]
		result[5 - i] = prior * mp3_mdct_twiddle_3[5 - i] + sum * mp3_mdct_twiddle_3[2 - i]
	}
	return result
}

fn mp3_imdct_short(mut spectrum []f32, mut overlap []f32, band int) {
	offset := band * mp3_slots
	history := band * 9
	mut input := [18]f32{}
	for i in 0 .. input.len {
		input[i] = spectrum[offset + i]
	}
	mut tail := [overlap[history + 6], overlap[history + 7], overlap[history + 8]]!
	first := mp3_imdct12(input, 0, mut tail)
	second := mp3_imdct12(input, 1, mut tail)
	third := mp3_imdct12(input, 2, mut tail)
	for i in 0 .. 6 {
		spectrum[offset + i] = overlap[history + i]
		spectrum[offset + 6 + i] = first[i]
		spectrum[offset + 12 + i] = second[i]
		overlap[history + i] = third[i]
	}
	for i in 0 .. 3 {
		overlap[history + 6 + i] = tail[i]
	}
}

fn mp3_hybrid_synthesis(mut spectrum []f32, mut overlap []f32, granule &Mp3Granule, header Mp3Header) {
	mixed_long := if granule.mixed { 2 << int(header.rate_index == 2) } else { 0 }
	mut borders := 31
	if granule.short_bands > 0 {
		bands := granule.bands(header)
		mp3_reorder_short(mut spectrum, bands[granule.long_bands..], mixed_long * mp3_slots)
		borders = math.max(0, mixed_long - 1)
	}
	mp3_antialias(mut spectrum, borders)
	for band in 0 .. mp3_subbands {
		if band >= mixed_long && granule.block_type == 2 {
			mp3_imdct_short(mut spectrum, mut overlap, band)
		} else {
			mp3_imdct_long(mut spectrum, mut overlap, band, band >= mixed_long && granule.block_type == 3)
		}
		if band & 1 != 0 {
			for i := 1; i < mp3_slots; i += 2 {
				index := band * mp3_slots + i
				spectrum[index] = -spectrum[index]
			}
		}
	}
}
