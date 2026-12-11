module engine

import encoding.binary
import math
import math.bits

const flac_sample_rates = [u32(88200), 176400, 192000, 8000, 16000, 22050, 24000, 32000, 44100,
	48000, 96000]!
const flac_sample_depths = [0, 8, 12, 0, 16, 20, 24, 32]!

struct FlacStreamInfo {
	min_block int
	max_block int
	rate      u32
	channels  int
	depth     int
	total     u64
}

struct FlacFrame {
	number   u64
	variable bool
	block    int
	layout   int
}

// decode_audio_flac decodes native FLAC integer PCM to mono 16 kHz samples.
pub fn decode_audio_flac(data []u8, options AudioDecodeOptions) ![]f32 {
	info, start := read_flac_metadata(data)!
	if info.total > 0 {
		checked_audio_samples(info.total, info.rate, options.max_samples)!
	}
	mut input := FlacBits{
		data: data
		bit:  u64(start) * 8
	}
	mut samples := []f32{cap: info.max_block}
	mut scratch := []i64{len: info.max_block * info.channels}
	mut previous := FlacFrame{}
	mut frame_number := u64(0)
	for input.byte_offset() < data.len {
		frame_start := input.byte_offset()
		frame := read_flac_frame_header(mut input, info)!
		expected := if frame.variable { u64(samples.len) } else { frame_number }
		minimum_previous_block := if frame.variable { info.min_block } else { info.max_block }
		if frame.number != expected || (frame_number != 0 && (frame.variable != previous.variable
			|| previous.block < minimum_previous_block)) {
			return error('invalid FLAC frame sequence')
		}
		total := u64(samples.len) + u64(frame.block)
		if info.total > 0 && total > info.total {
			return error('FLAC has more samples than declared')
		}
		checked_audio_samples(total, info.rate, options.max_samples)!
		read_flac_frame_pcm(mut input, frame, info, mut scratch)!
		padding := int((8 - input.bit % 8) % 8)
		if input.read(padding)! != 0 {
			return error('invalid FLAC frame padding')
		}
		frame_end := input.byte_offset()
		checksum := input.read(16)!
		if checksum != flac_crc(data[frame_start..frame_end], 0x8005) {
			return error('invalid FLAC frame CRC')
		}
		append_flac_mono(frame, info, scratch, mut samples)!
		previous = frame
		frame_number++
	}
	if info.total > 0 && u64(samples.len) != info.total {
		return error('truncated FLAC sample data')
	}
	count := checked_audio_samples(u64(samples.len), info.rate, options.max_samples)!
	return resample_audio(mut samples, info.rate, count)
}

fn read_flac_metadata(data []u8) !(FlacStreamInfo, int) {
	if data.len < 42 || data[..4].bytestr() != 'fLaC' {
		return error('expected a native FLAC stream')
	}
	mut info := FlacStreamInfo{}
	mut offset := 4
	mut last := false
	for !last {
		if data.len - offset < 4 {
			return error('truncated FLAC metadata header')
		}
		flags := data[offset]
		kind := flags & 0x7f
		size := int(binary.big_endian_u32_at(data, offset) & 0xffffff)
		offset += 4
		if size > data.len - offset {
			return error('truncated FLAC metadata block')
		}
		if kind == 0 {
			if offset != 8 || size != 34 {
				return error('invalid FLAC STREAMINFO block')
			}
			format := binary.big_endian_u64_at(data, offset + 10)
			info = FlacStreamInfo{
				min_block: int(binary.big_endian_u16_at(data, offset))
				max_block: int(binary.big_endian_u16_at(data, offset + 2))
				rate:      u32(format >> 44)
				channels:  1 + int((format >> 41) & 7)
				depth:     1 + int((format >> 36) & 31)
				total:     format & 0xfffffffff
			}
			if info.min_block < 16 || info.max_block < info.min_block || info.rate == 0
				|| info.depth < 4 {
				return error('invalid FLAC stream format')
			}
		} else if offset == 8 || kind == 127 {
			return error('invalid FLAC metadata block type')
		}
		offset += size
		last = flags & 0x80 != 0
	}
	return info, offset
}

fn read_flac_frame_header(mut input FlacBits, info FlacStreamInfo) !FlacFrame {
	start := input.byte_offset()
	sync := input.read(16)!
	if sync & 0xfffe != 0xfff8 {
		return error('invalid FLAC frame sync')
	}
	codes := input.read(16)!
	block_code := int(codes >> 12)
	rate_code := int((codes >> 8) & 15)
	layout := int((codes >> 4) & 15)
	depth_code := int((codes >> 1) & 7)
	channels := if layout < 8 { layout + 1 } else { 2 }
	if block_code == 0 || rate_code == 15 || layout > 10 || channels != info.channels
		|| codes & 1 != 0 || (depth_code != 0 && flac_sample_depths[depth_code] != info.depth) {
		return error('invalid FLAC frame format')
	}
	variable := sync & 1 != 0
	number := input.coded_number()!
	if !variable && number >= u64(1) << 31 {
		return error('invalid FLAC frame number')
	}
	block := match block_code {
		1 { 192 }
		2...5 { 576 << (block_code - 2) }
		6 { 1 + int(input.read(8)!) }
		7 { 1 + int(input.read(16)!) }
		else { 1 << block_code }
	}
	rate := match rate_code {
		0 { info.rate }
		12 { u32(input.read(8)!) * 1000 }
		13 { u32(input.read(16)!) }
		14 { u32(input.read(16)!) * 10 }
		else { flac_sample_rates[rate_code - 1] }
	}
	if block > info.max_block || rate != info.rate {
		return error('FLAC frame disagrees with STREAMINFO')
	}
	header_end := input.byte_offset()
	checksum := input.read(8)!
	if checksum != flac_crc(input.data[start..header_end], 0x0700) >> 8 {
		return error('invalid FLAC header CRC')
	}
	return FlacFrame{number, variable, block, layout}
}

fn read_flac_frame_pcm(mut input FlacBits, frame FlacFrame, info FlacStreamInfo, mut work []i64) ! {
	for channel in 0 .. info.channels {
		offset := channel * info.max_block
		// Each channel owns a disjoint slice of the reusable frame workspace.
		mut values := unsafe { work[offset..offset + frame.block] }
		side := (frame.layout in [8, 10] && channel == 1) || (frame.layout == 9 && channel == 0)
		read_flac_subframe(mut input, info.depth + int(side), mut values)!
	}
}

fn append_flac_mono(frame FlacFrame, info FlacStreamInfo, work []i64, mut mono []f32) ! {
	scale := f32(1) / f32(u64(1) << (info.depth - 1))
	for sample in 0 .. frame.block {
		mut sum := f32(0)
		if frame.layout < 8 {
			for channel in 0 .. info.channels {
				sum += f32(work[channel * info.max_block + sample]) * scale
			}
		} else {
			first := work[sample]
			second := work[info.max_block + sample]
			left, right := match frame.layout {
				8 { first, first - second }
				9 { first + second, second }
				else {
					mid := first * 2 + (second & 1)
					(mid + second) >> 1, (mid - second) >> 1
				}
			}
			if !flac_fits_sample(left, info.depth) || !flac_fits_sample(right, info.depth) {
				return error('FLAC stereo reconstruction exceeded the sample depth')
			}
			sum = f32(left) * scale + f32(right) * scale
		}
		mono << sum / f32(info.channels)
	}
}

struct FlacBits {
	data []u8
mut:
	bit u64
}

fn (input &FlacBits) byte_offset() int {
	return int(input.bit / 8)
}

fn (mut input FlacBits) read(width int) !u64 {
	if input.bit + u64(width) > u64(input.data.len) * 8 {
		return error('truncated FLAC bitstream')
	}
	mut value := u64(0)
	mut remaining := width
	for remaining > 0 {
		in_byte := 8 - int(input.bit % 8)
		take := math.min(remaining, in_byte)
		chunk := u64(input.data[input.byte_offset()] >> (in_byte - take))
		value = (value << take) | (chunk & ((u64(1) << take) - 1))
		input.bit += u64(take)
		remaining -= take
	}
	return value
}

fn (mut input FlacBits) signed(width int) !i64 {
	if width == 0 {
		return 0
	}
	code := i64(input.read(width)!)
	sign := i64(1) << (width - 1)
	return (code ^ sign) - sign
}

fn (mut input FlacBits) unary(limit u64) !u64 {
	mut zeros := u64(0)
	for input.byte_offset() < input.data.len {
		in_byte := int(input.bit % 8)
		value := u8(u16(input.data[input.byte_offset()]) << in_byte)
		if value != 0 {
			leading := u64(bits.leading_zeros_8(value))
			zeros += leading
			if zeros <= limit {
				input.bit += leading + 1
				return zeros
			}
			break
		}
		zeros += u64(8 - in_byte)
		input.bit += u64(8 - in_byte)
		if zeros > limit {
			break
		}
	}
	return error('invalid FLAC unary code')
}

fn (mut input FlacBits) coded_number() !u64 {
	first := input.read(8)!
	if first < 128 {
		return first
	}
	count := bits.leading_zeros_8(~u8(first))
	if count < 2 || count > 7 {
		return error('invalid FLAC coded number')
	}
	mut value := first & (0x7f >> count)
	for _ in 1 .. count {
		next := input.read(8)!
		if next & 0xc0 != 0x80 {
			return error('invalid FLAC coded number continuation')
		}
		value = (value << 6) | (next & 0x3f)
	}
	min_bits := if count == 2 { 7 } else { 5 * count - 4 }
	if value < u64(1) << min_bits {
		return error('overlong FLAC coded number')
	}
	return value
}

// Both FLAC CRCs process the most significant bit first, starting at zero.
// The 8-bit header polynomial and result occupy the high byte.
fn flac_crc(data []u8, polynomial u16) u16 {
	mut crc := u16(0)
	for byte in data {
		crc ^= u16(byte) << 8
		for _ in 0 .. 8 {
			top := crc & 0x8000 != 0
			crc <<= 1
			if top {
				crc ^= polynomial
			}
		}
	}
	return crc
}
