module engine

import math

const mp3_scf_lengths = [0, 1, 2, 3, 12, 5, 6, 7, 9, 10, 11, 13, 14, 15, 18, 19]!
const mp3_scf_radices = [5, 5, 4, 4, 5, 5, 4, 1, 4, 3, 1, 1, 5, 6, 6, 1, 4, 4, 4, 1, 4, 3, 1, 1]!
const mp3_scf_preemphasis = [1, 1, 1, 1, 2, 2, 3, 3, 3, 2]!
const mp3_quarter_exponents = [f32(9.31322575e-10), 7.83145814e-10, 6.58544508e-10, 5.53767716e-10]!

struct Mp3Granule {
mut:
	bits        int
	pairs       int
	gain        int
	compression int
	block_type  int
	mixed       bool
	tables      [3]int
	regions     [3]int
	subblock    [3]int
	preemphasis bool
	scale_shift int
	count1_b    bool
	reuse       int
	long_bands  int
	short_bands int
}

struct Mp3SideInfo {
	reservoir int
	granules  [4]Mp3Granule
}

fn read_mp3_layer3_side(frame []u8, header Mp3Header) !Mp3SideInfo {
	start := header.side_offset()
	end := start + header.side_bytes()
	if end > frame.len {
		return error('truncated MP3 side information')
	}
	mpeg1 := header.version == 3
	mut input := new_mp3_bits(frame[start..end])
	reservoir := input.read(if mpeg1 { 9 } else { 8 })!
	mut reuse := [2]int{}
	if mpeg1 {
		input.skip(if header.channels == 1 { 5 } else { 3 })!
		for ch in 0 .. header.channels {
			reuse[ch] = input.read(4)!
		}
	} else {
		input.skip(header.channels)!
	}
	mut granules := [4]Mp3Granule{}
	mut payload_bits := 0
	count := header.frames() / 576 * header.channels
	for index in 0 .. count {
		ch := index % header.channels
		mut granule := read_mp3_granule(mut input, mpeg1)!
		if granule.short_bands > 0 {
			reuse[ch] = 0
		}
		if index >= header.channels {
			granule.reuse = reuse[ch]
		}
		granules[index] = granule
		payload_bits += granule.bits
	}
	if payload_bits > (frame.len - end + reservoir) * 8 {
		return error('MP3 granules exceed the available frame and reservoir bits')
	}
	return Mp3SideInfo{reservoir, granules}
}

fn read_mp3_granule(mut input Mp3Bits, mpeg1 bool) !Mp3Granule {
	mut granule := Mp3Granule{
		bits:        input.read(12)!
		pairs:       input.read(9)!
		gain:        input.read(8)!
		compression: input.read(if mpeg1 { 4 } else { 9 })!
		long_bands:  22
	}
	if granule.pairs > 288 {
		return error('MP3 granule has too many Huffman pairs')
	}
	if input.read(1)! != 0 {
		granule.block_type = input.read(2)!
		granule.mixed = input.read(1)! != 0
		if granule.block_type == 0 {
			return error('invalid MP3 switched block type')
		}
		granule.tables[0] = input.read(5)!
		granule.tables[1] = input.read(5)!
		for i in 0 .. 3 {
			granule.subblock[i] = input.read(3)!
		}
		granule.regions = [8, 256, 256]!
		if granule.block_type == 2 {
			granule.long_bands = if granule.mixed {
				if mpeg1 { 8 } else { 6 }
			} else {
				0
			}
			granule.short_bands = if granule.mixed { 30 } else { 39 }
			if !granule.mixed {
				granule.regions[0] = 9
			}
		}
	} else {
		for i in 0 .. 3 {
			granule.tables[i] = input.read(5)!
		}
		granule.regions = [input.read(4)! + 1, input.read(3)! + 1, 256]!
	}
	granule.preemphasis = if mpeg1 { input.read(1)! != 0 } else { granule.compression >= 500 }
	granule.scale_shift = 1 + input.read(1)!
	granule.count1_b = input.read(1)! != 0
	return granule
}

fn (granule &Mp3Granule) bands(header Mp3Header) []u8 {
	index := math.max(0, header.rate_index - 1)
	if granule.short_bands == 0 {
		return mp3_long_bands[index][..granule.long_bands]
	}
	if granule.mixed {
		return mp3_mixed_bands[index][..granule.long_bands + granule.short_bands]
	}
	return mp3_short_bands[index][..granule.short_bands]
}

// Multiplying by 2^(-quarters/4) in bounded steps avoids a wide exponent shift.
fn mp3_quarter_scale(value f32, quarters int) f32 {
	mut left := quarters
	mut result := value
	for {
		step := math.min(120, left)
		result *= mp3_quarter_exponents[step & 3] * f32(1 << (30 - step / 4))
		left -= step
		if left <= 0 {
			return result
		}
	}
	return result
}

fn mp3_scalefactor_layout(granule &Mp3Granule, header Mp3Header, channel int) !([4]int, int) {
	if header.version == 3 {
		layout := mp3_scf_lengths[granule.compression]
		return [layout >> 2, layout >> 2, layout & 3, layout & 3]!, 0
	}
	intensity := header.intensity() && channel == 1
	begin := if intensity { 12 } else { 0 }
	mut compression := granule.compression >> int(intensity)
	for group := begin; group < begin + 12; group += 4 {
		mut width := [4]int{}
		mut product := 1
		for i := 3; i >= 0; i-- {
			radix := mp3_scf_radices[group + i]
			width[i] = compression / product % radix
			product *= radix
		}
		if compression < product {
			return width, group + 4
		}
		compression -= product
	}
	return error('invalid MP3 scalefactor partition')
}

fn decode_mp3_scalefactors(mut input Mp3Bits, granule &Mp3Granule, header Mp3Header, channel int, mut intensity [40]int) ![40]f32 {
	widths, layout := mp3_scalefactor_layout(granule, header, channel)!
	partitions := if granule.short_bands == 0 {
		0
	} else if granule.mixed {
		1
	} else {
		2
	}
	mut scalefactors := [40]int{}
	mut band := 0
	for group in 0 .. 4 {
		count := int(mp3_scf_partitions[partitions][layout + group])
		if count == 0 {
			break
		}
		for _ in 0 .. count {
			if granule.reuse & (8 >> group) != 0 {
				scalefactors[band] = intensity[band]
			} else {
				value := input.read(widths[group])!
				scalefactors[band] = value
				forbidden := header.version != 3 && widths[group] != 0
					&& value == (1 << widths[group]) - 1
				intensity[band] = if forbidden { 255 } else { value }
			}
			band++
		}
	}
	if granule.short_bands > 0 {
		for short_band in 0 .. granule.short_bands {
			scalefactors[granule.long_bands + short_band] += granule.subblock[short_band % 3] << (3 - granule.scale_shift)
		}
	} else if granule.preemphasis {
		for i, pre in mp3_scf_preemphasis {
			scalefactors[11 + i] += pre
		}
	}
	gain := mp3_quarter_scale(2048, 258 + 2 * int(header.mid_side()) - granule.gain)
	mut scale := [40]f32{}
	for i in 0 .. granule.long_bands + granule.short_bands {
		scale[i] = mp3_quarter_scale(gain, scalefactors[i] << granule.scale_shift)
	}
	return scale
}

fn mp3_power_43(value int) f32 {
	if value < 129 {
		return mp3_pow43_values[16 + value]
	}
	scaled := if value < 1024 { value << 3 } else { value }
	multiple := if value < 1024 { f32(16) } else { f32(256) }
	sign := 2 * scaled & 64
	fraction := f32((scaled & 63) - sign) / f32((scaled & ~63) + sign)
	return mp3_pow43_values[16 + ((scaled + sign) >> 6)] *
		(1 + fraction * (f32(4) / 3 + fraction * (f32(2) / 9))) * multiple
}

fn read_mp3_huffman_pair(mut input Mp3Bits, table int) !(int, int) {
	offset := mp3_huffman_offsets[table]
	mut width := 5
	mut leaf := int(mp3_huffman_leaves[offset + input.peek(width)])
	for leaf < 0 {
		input.skip(width)!
		width = leaf & 7
		leaf = int(mp3_huffman_leaves[offset + input.peek(width) - (leaf >> 3)])
	}
	input.skip(leaf >> 8)!
	return leaf & 15, (leaf >> 4) & 15
}

fn read_mp3_quantized_sample(mut input Mp3Bits, symbol int, escape_bits int, scale f32) !f32 {
	if symbol == 0 {
		return 0
	}
	value := if symbol == 15 { symbol + input.read(escape_bits)! } else { symbol }
	sign := if input.read(1)! != 0 { f32(-1) } else { f32(1) }
	return mp3_power_43(value) * scale * sign
}

fn read_mp3_quad(mut input Mp3Bits, table_b bool) ?[4]int {
	prefix := input.peek(4)
	mut leaf := if table_b { int(mp3_count1_b[prefix]) } else { int(mp3_count1_a[prefix]) }
	if leaf & 8 == 0 {
		extra := leaf & 3
		suffix := input.peek(4 + extra) & ((1 << extra) - 1)
		leaf = int(mp3_count1_a[(leaf >> 3) + suffix])
	}
	input.skip(leaf & 7) or { return none }
	mut quad := [4]int{}
	for j in 0 .. 4 {
		if leaf & (128 >> j) != 0 {
			quad[j] = if (input.read(1) or { return none }) != 0 { -1 } else { 1 }
		}
	}
	return quad
}

fn decode_mp3_huffman(mut input Mp3Bits, granule &Mp3Granule, bands []u8, scales [40]f32, mut spectrum []f32) ! {
	mut band := 0
	mut band_end := int(bands[0])
	for index in 0 .. granule.pairs {
		pos := index * 2
		if pos >= band_end {
			band++
			band_end += int(bands[band])
		}
		region := if band < granule.regions[0] {
			0
		} else if band < granule.regions[0] + granule.regions[1] {
			1
		} else {
			2
		}
		table := granule.tables[region]
		first, second := read_mp3_huffman_pair(mut input, table)!
		escape_bits := int(mp3_huffman_linbits[table])
		spectrum[pos] = read_mp3_quantized_sample(mut input, first, escape_bits, scales[band])!
		spectrum[pos + 1] = read_mp3_quantized_sample(mut input, second, escape_bits, scales[band])!
	}
	for pos := granule.pairs * 2; pos + 4 <= spectrum.len && input.pos < input.limit; pos += 4 {
		quad := read_mp3_quad(mut input, granule.count1_b) or { break }
		for j, value in quad {
			if pos + j >= band_end {
				band++
				band_end += int(bands[band])
			}
			spectrum[pos + j] = f32(value) * scales[band]
		}
	}
	input.pos = input.limit
}
