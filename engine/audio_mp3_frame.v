module engine

import encoding.binary
import math

const mp3_mpeg1_bitrates = [
	[0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320]!,
	[0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384]!,
	[0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448]!,
]!
const mp3_mpeg2_bitrates = [
	[0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160]!,
	[0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160]!,
	[0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256]!,
]!
const mp3_sample_rates = [u32(44100), 48000, 32000]!
const mp3_max_reservoir = 511
const mp3_max_free_frame = 2304

struct Mp3Header {
	version        int
	layer          int
	rate           u32
	rate_index     int
	channels       int
	mode           int
	mode_extension int
	bitrate        int
	crc            bool
	padded         bool
}

fn parse_mp3_header(data []u8, at int) ?Mp3Header {
	if at < 0 || data.len - at < 4 || data[at] != 0xff || data[at + 1] & 0xe0 != 0xe0 {
		return none
	}
	version := int(data[at + 1] >> 3 & 3)
	layer := 4 - int(data[at + 1] >> 1 & 3)
	bitrate_index := int(data[at + 2] >> 4)
	rate_code := int(data[at + 2] >> 2 & 3)
	if version == 1 || layer == 4 || bitrate_index == 15 || rate_code == 3
		|| (version == 0 && layer != 3) {
		return none
	}
	mode := int(data[at + 3] >> 6)
	rate_family := if version == 3 {
		2
	} else if version == 2 {
		1
	} else {
		0
	}
	bitrate := if version == 3 {
		mp3_mpeg1_bitrates[3 - layer][bitrate_index]
	} else {
		mp3_mpeg2_bitrates[3 - layer][bitrate_index]
	}
	return Mp3Header{
		version:        version
		layer:          layer
		rate:           mp3_sample_rates[rate_code] >> (2 - rate_family)
		rate_index:     rate_family * 3 + rate_code
		channels:       if mode == 3 { 1 } else { 2 }
		mode:           mode
		mode_extension: int(data[at + 3] >> 4 & 3)
		bitrate:        bitrate
		crc:            data[at + 1] & 1 == 0
		padded:         data[at + 2] & 2 != 0
	}
}

fn (header Mp3Header) same_stream(other Mp3Header) bool {
	return header.layer == other.layer && header.version == other.version && header.rate == other.rate
		&& (header.bitrate == 0) == (other.bitrate == 0)
}

fn (header Mp3Header) frames() int {
	return match header.layer {
		1 { 384 }
		3 {
			if header.version == 3 { 1152 } else { 576 }
		}
		else { 1152 }
	}
}

fn (header Mp3Header) padding() int {
	if !header.padded {
		return 0
	}
	return if header.layer == 1 { 4 } else { 1 }
}

fn (header Mp3Header) frame_bytes(free_bytes int) int {
	if header.bitrate == 0 {
		return free_bytes + header.padding()
	}
	bytes := header.frames() * header.bitrate * 125 / int(header.rate)
	return (if header.layer == 1 { bytes & ~3 } else { bytes }) + header.padding()
}

fn (header Mp3Header) side_bytes() int {
	return if header.version == 3 {
		if header.channels == 1 { 17 } else { 32 }
	} else {
		if header.channels == 1 { 9 } else { 17 }
	}
}

fn (header Mp3Header) side_offset() int {
	return 4 + 2 * int(header.crc)
}

fn (header Mp3Header) mid_side() bool {
	return header.mode == 1 && header.mode_extension & 2 != 0
}

fn (header Mp3Header) intensity() bool {
	return header.mode == 1 && header.mode_extension & 1 != 0
}

// ID3 can occur before the first frame and older ID3 or APE tags at the end.
fn mp3_audio_bytes(data []u8) ![]u8 {
	mut start := 0
	mut end := data.len
	for end - start >= 3 && data[start..start + 3].bytestr() == 'ID3' {
		if end - start < 10 {
			return error('truncated MP3 ID3 header')
		}
		mut size := 0
		for byte in data[start + 6..start + 10] {
			if byte & 0x80 != 0 {
				return error('invalid MP3 ID3 tag size')
			}
			size = size * 128 + int(byte)
		}
		header_bytes := 10 + 10 * int(data[start + 5] & 0x10 != 0)
		if size > end - start - header_bytes {
			return error('truncated MP3 ID3 tag')
		}
		start += header_bytes + size
	}
	if end - start >= 128 && data[end - 128..end - 125].bytestr() == 'TAG' {
		end -= 128
	}
	if end - start >= 32 && data[end - 32..end - 24].bytestr() == 'APETAGEX' {
		size := u64(binary.little_endian_u32_at(data, end - 20))
		if size < 32 || size > u64(end - start) {
			return error('invalid MP3 APE tag size')
		}
		end -= int(size)
		if end - start >= 32 && data[end - 32..end - 24].bytestr() == 'APETAGEX' {
			end -= 32
		}
	}
	return data[start..end]
}

fn mp3_first_frame(data []u8) !(int, int, Mp3Header) {
	for at in 0 .. data.len - 3 {
		header := parse_mp3_header(data, at) or { continue }
		if header.bitrate == 0 {
			for stride in 4 .. math.min(mp3_max_free_frame, data.len - at - 4) {
				next := parse_mp3_header(data, at + stride) or { continue }
				if !header.same_stream(next) {
					continue
				}
				free_bytes := stride - header.padding()
				third := parse_mp3_header(data, at + stride + next.frame_bytes(free_bytes)) or { continue }
				if header.same_stream(third) {
					return at, free_bytes, header
				}
			}
		} else {
			next_at := at + header.frame_bytes(0)
			if at == 0 && next_at == data.len {
				return at, 0, header
			}
			next := parse_mp3_header(data, next_at) or { continue }
			if header.same_stream(next) && next.frame_bytes(0) <= data.len - next_at {
				return at, 0, header
			}
		}
	}
	return error('no complete MPEG audio frame sequence found')
}

struct Mp3Gapless {
	tagged  bool
	frames  u64
	delay   int
	padding int
}

fn read_mp3_gapless(frame []u8, header Mp3Header) Mp3Gapless {
	offset := header.side_offset() + header.side_bytes()
	if header.layer != 3 || frame.len - offset < 8 {
		return Mp3Gapless{}
	}
	signature := frame[offset..offset + 4].bytestr()
	if signature != 'Xing' && signature != 'Info' {
		return Mp3Gapless{}
	}
	flags := binary.big_endian_u32_at(frame, offset + 4)
	mut cursor := offset + 8
	mut frames := u64(0)
	for flag, length in [4, 4, 100, 4] {
		if flags & (u32(1) << flag) == 0 {
			continue
		}
		if length > frame.len - cursor {
			return Mp3Gapless{}
		}
		if flag == 0 {
			frames = u64(binary.big_endian_u32_at(frame, cursor)) * u64(header.frames())
		}
		cursor += length
	}
	if cursor >= frame.len || (frame[cursor] != 0 && frame.len - cursor < 36) {
		return Mp3Gapless{}
	}
	if frame[cursor] == 0 {
		return Mp3Gapless{ tagged: true, frames: frames }
	}
	delay := (int(frame[cursor + 21]) << 4) | int(frame[cursor + 22] >> 4)
	padding := (int(frame[cursor + 22] & 15) << 8) | int(frame[cursor + 23])
	return Mp3Gapless{
		tagged:  true
		frames:  frames
		delay:   delay + 529
		padding: math.max(0, padding - 529)
	}
}

struct Mp3Bits {
	data []u8
mut:
	pos   int
	limit int
}

fn new_mp3_bits(data []u8) Mp3Bits {
	return Mp3Bits{ data: data, limit: data.len * 8 }
}

// Huffman tables need lookahead even when a short code ends at a granule boundary.
fn (input &Mp3Bits) peek(width int) int {
	mut left := math.min(width, input.limit - input.pos)
	mut cursor := input.pos
	mut value := u32(0)
	zeros := width - left
	for left > 0 {
		byte_bits := 8 - cursor % 8
		take := math.min(left, byte_bits)
		byte := input.data[cursor / 8]
		value = (value << take) | ((u32(byte) >> (byte_bits - take)) & ((u32(1) << take) - 1))
		cursor += take
		left -= take
	}
	return int(value << zeros)
}

fn (mut input Mp3Bits) read(width int) !int {
	if width > input.limit - input.pos {
		return error('truncated MPEG audio bitstream')
	}
	value := input.peek(width)
	input.pos += width
	return value
}

fn (mut input Mp3Bits) skip(width int) ! {
	if width > input.limit - input.pos {
		return error('truncated MPEG audio bitstream')
	}
	input.pos += width
}
