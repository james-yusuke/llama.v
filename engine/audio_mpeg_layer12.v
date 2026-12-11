module engine

import math

const mpeg_layer12_slots = 12
const mpeg_layer12_samples = mpeg_layer12_slots * mp3_subbands

struct MpegAllocationGroup {
	offset int
	width  int
	count  int
}

const mpeg_layer1_allocation = [MpegAllocationGroup{76, 4, 32}]
const mpeg_layer2_lsf_allocation = [
	MpegAllocationGroup{60, 4, 4},
	MpegAllocationGroup{44, 3, 7},
	MpegAllocationGroup{44, 2, 19},
]
const mpeg_layer2_main_allocation = [
	MpegAllocationGroup{0, 4, 3},
	MpegAllocationGroup{16, 4, 8},
	MpegAllocationGroup{32, 3, 12},
	MpegAllocationGroup{40, 2, 7},
]
const mpeg_layer2_lowrate_allocation = [
	MpegAllocationGroup{44, 4, 2},
	MpegAllocationGroup{44, 3, 10},
]

// The allocation tables and scale factors follow the pinned dr_mp3 decoder.
// Values 2–16 give an ungrouped code width. Values 17–19 select grouped codes.
const mpeg_layer12_quantizers = [
	0,
	17,
	3,
	4,
	5,
	6,
	7,
	8,
	9,
	10,
	11,
	12,
	13,
	14,
	15,
	16,
	0,
	17,
	18,
	3,
	19,
	4,
	5,
	6,
	7,
	8,
	9,
	10,
	11,
	12,
	13,
	16,
	0,
	17,
	18,
	3,
	19,
	4,
	5,
	16,
	0,
	17,
	18,
	16,
	0,
	17,
	18,
	19,
	4,
	5,
	6,
	7,
	8,
	9,
	10,
	11,
	12,
	13,
	14,
	15,
	0,
	17,
	18,
	3,
	19,
	4,
	5,
	6,
	7,
	8,
	9,
	10,
	11,
	12,
	13,
	14,
	0,
	2,
	3,
	4,
	5,
	6,
	7,
	8,
	9,
	10,
	11,
	12,
	13,
	14,
	15,
	16,
]!
const mpeg_layer12_scale_reuse = [7, 5, 4, 6]!
const mpeg_layer12_scale_bases = [f32(9.53674316e-7), 7.56931807e-7, 6.00777173e-7]!

struct MpegSubbandConfig {
	bands       int
	independent int
	allocation  [mp3_subbands][2]int
	scale       [mp3_subbands][2][3]f32
}

fn mpeg_layer12_allocation(header Mp3Header) ([]MpegAllocationGroup, int) {
	if header.layer == 1 {
		return mpeg_layer1_allocation, 32
	}
	if header.version != 3 {
		return mpeg_layer2_lsf_allocation, 30
	}
	kbps := if header.bitrate == 0 { 192 } else { header.bitrate / header.channels }
	if kbps < 56 {
		return mpeg_layer2_lowrate_allocation, if header.rate == 32000 { 12 } else { 8 }
	}
	return mpeg_layer2_main_allocation, if kbps >= 96 && header.rate != 48000 { 30 } else { 27 }
}

fn read_mpeg_subband_config(mut input Mp3Bits, header Mp3Header) !MpegSubbandConfig {
	groups, bands := mpeg_layer12_allocation(header)
	independent := if header.channels == 1 {
		0
	} else if header.mode == 1 {
		math.min(bands, (header.mode_extension + 1) * 4)
	} else {
		bands
	}
	mut allocation := [mp3_subbands][2]int{}
	mut start := 0
	for group in groups {
		end := math.min(start + group.count, bands)
		for band in start .. end {
			left := mpeg_layer12_quantizers[group.offset + input.read(group.width)!]
			allocation[band][0] = left
			if band < independent {
				allocation[band][1] = mpeg_layer12_quantizers[group.offset + input.read(group.width)!]
			} else if header.channels == 2 {
				allocation[band][1] = left
			}
		}
		start = end
	}
	mut reuse := [mp3_subbands][2]int{}
	if header.layer == 2 {
		for band in 0 .. bands {
			for channel in 0 .. header.channels {
				if allocation[band][channel] != 0 {
					reuse[band][channel] = input.read(2)!
				}
			}
		}
	}
	mut scale := [mp3_subbands][2][3]f32{}
	for band in 0 .. bands {
		for channel in 0 .. header.channels {
			quantizer := allocation[band][channel]
			if quantizer == 0 {
				continue
			}
			// Layer I has one scalefactor. Layer II can reuse it over three groups.
			mask := if header.layer == 1 {
				4
			} else {
				mpeg_layer12_scale_reuse[reuse[band][channel]]
			}
			levels := f32(mpeg_layer12_levels(quantizer))
			mut value := f32(0)
			for group in 0 .. 3 {
				if mask & (4 >> group) != 0 {
					factor := input.read(6)!
					value = (mpeg_layer12_scale_bases[factor % 3] / levels) * f32(1 << (21 - factor / 3))
				}
				scale[band][channel][group] = value
			}
		}
	}
	return MpegSubbandConfig{bands, independent, allocation, scale}
}

fn mpeg_layer12_levels(quantizer int) int {
	return if quantizer < 17 { (1 << quantizer) - 1 } else { (2 << (quantizer - 17)) + 1 }
}

fn read_mpeg_subband_samples(mut input Mp3Bits, quantizer int, slots int) ![3]int {
	mut values := [3]int{}
	if quantizer == 0 {
		return values
	}
	levels := mpeg_layer12_levels(quantizer)
	midpoint := levels / 2
	if quantizer < 17 {
		for slot in 0 .. slots {
			values[slot] = input.read(quantizer)! - midpoint
		}
	} else {
		width := levels + 2 - (levels >> 3)
		mut code := input.read(width)!
		for slot in 0 .. slots {
			values[slot] = code % levels - midpoint
			code /= levels
		}
	}
	return values
}

fn (mut decoder Mp3PcmDecoder) decode_layer12(frame []u8, header Mp3Header) ![]i16 {
	start := header.side_offset()
	if start > frame.len {
		return error('truncated MPEG audio frame header')
	}
	mut input := new_mp3_bits(frame[start..])
	config := read_mpeg_subband_config(mut input, header)!
	mut pcm := []i16{len: header.frames() * header.channels}
	stride := mpeg_layer12_samples * header.channels
	group_slots := if header.layer == 1 { 1 } else { 3 }
	for block in 0 .. pcm.len / stride {
		mut spectrum := []f32{len: mp3_granule_samples * header.channels}
		for group := 0; group < mpeg_layer12_slots; group += group_slots {
			for band in 0 .. config.bands {
				left := read_mpeg_subband_samples(mut input, config.allocation[band][0], group_slots)!
				index := band * mp3_slots + group
				for slot in 0 .. group_slots {
					spectrum[index + slot] = f32(left[slot]) * config.scale[band][0][block]
				}
				if header.channels == 2 {
					right := if band < config.independent {
						read_mpeg_subband_samples(mut input, config.allocation[band][1], group_slots)!
					} else {
						left
					}
					for slot in 0 .. group_slots {
						spectrum[mp3_granule_samples + index + slot] =
							f32(right[slot]) * config.scale[band][1][block]
					}
				}
			}
		}
		mut output := unsafe { pcm[block * stride..(block + 1) * stride] }
		mp3_synthesis_filter(mut spectrum, mut decoder.history, mpeg_layer12_slots, header.channels,
			mut output)
	}
	return pcm
}
