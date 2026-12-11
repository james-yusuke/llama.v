module engine

import math

struct Mp3PcmDecoder {
mut:
	// The payload of one Layer III frame can begin in an earlier frame.
	reservoir []u8
	overlap   []f32 = []f32{len: mp3_overlap_size * 2}
	history   []f32 = []f32{len: mp3_qmf_history_size}
}

// decode_audio_mp3 decodes MPEG Layer III and returns mono 16 kHz samples.
pub fn decode_audio_mp3(data []u8, options AudioDecodeOptions) ![]f32 {
	return decode_mpeg_audio(data, options, true)
}

// decode_audio_mpeg decodes MPEG Audio Layers I, II, and III to mono 16 kHz.
pub fn decode_audio_mpeg(data []u8, options AudioDecodeOptions) ![]f32 {
	return decode_mpeg_audio(data, options, false)
}

fn decode_mpeg_audio(data []u8, options AudioDecodeOptions, layer3_only bool) ![]f32 {
	stream := mp3_audio_bytes(data)!
	first, free_bytes, initial := mp3_first_frame(stream)!
	if layer3_only && initial.layer != 3 {
		return error('the MP3 decoder requires MPEG Layer III audio')
	}
	mut offset := first
	gapless := read_mp3_gapless(stream[first..first + initial.frame_bytes(free_bytes)], initial)
	if gapless.tagged {
		offset += initial.frame_bytes(free_bytes)
	}
	delay := u64(gapless.delay)
	mut through := max_u64
	if gapless.frames != 0 {
		if gapless.frames <= delay + u64(gapless.padding) {
			return error('MP3 encoder delay and padding exceed the frame count')
		}
		through = gapless.frames - u64(gapless.padding)
		checked_audio_samples(through - delay, initial.rate, options.max_samples)!
	}
	mut decoder := Mp3PcmDecoder{}
	mut samples := []f32{}
	mut frames := u64(0)
	for offset < stream.len && frames < through {
		header := parse_mp3_header(stream, offset) or {
			return error('invalid MPEG frame at byte ${offset}')
		}
		if !initial.same_stream(header) {
			return error('MPEG audio parameters change within the stream')
		}
		size := header.frame_bytes(free_bytes)
		if size < 4 || size > stream.len - offset {
			return error('truncated MPEG frame at byte ${offset} (${size} bytes, ${stream.len - offset} available)')
		}
		frame := stream[offset..offset + size]
		output := if header.layer == 3 {
			decoder.decode_layer3(frame, header)
		} else {
			decoder.decode_layer12(frame, header)
		} or { return error('MPEG audio frame at byte ${offset}: ${err}') }
		offset += size
		if output.len == 0 {
			continue
		}
		frame_end := frames + u64(header.frames())
		start := math.max(frames, delay)
		end := math.min(frame_end, through)
		if end > start {
			count := u64(samples.len) + (end - start)
			checked_audio_samples(count, initial.rate, options.max_samples)!
			mp3_append_mono(output, header.channels, int(start - frames), int(end - frames), mut samples)
		}
		frames = frame_end
	}
	if through != max_u64 && frames < through {
		return error('MP3 stream ended before its declared frame count')
	}
	count := checked_audio_samples(u64(samples.len), initial.rate, options.max_samples)!
	return resample_audio(mut samples, initial.rate, count)
}

fn mp3_append_mono(pcm []i16, channels int, start int, end int, mut output []f32) {
	scale := f32(1) / f32(32768 * channels)
	for i in start .. end {
		base := i * channels
		mut sum := int(pcm[base])
		if channels == 2 {
			sum += int(pcm[base + 1])
		}
		output << f32(sum) * scale
	}
}

fn (mut decoder Mp3PcmDecoder) decode_layer3(frame []u8, header Mp3Header) ![]i16 {
	side := read_mp3_layer3_side(frame, header)!
	history := math.min(decoder.reservoir.len, side.reservoir)
	payload := frame[header.side_offset() + header.side_bytes()..]
	mut main := []u8{cap: history + payload.len}
	main << decoder.reservoir[decoder.reservoir.len - history..]
	main << payload
	if history < side.reservoir {
		decoder.save_reservoir(main, 0)
		return []i16{}
	}
	mut input := new_mp3_bits(main)
	mut pcm := []i16{len: header.frames() * header.channels}
	mut intensity := [2][40]int{}
	for i in 0 .. header.frames() / mp3_granule_samples {
		start := i * header.channels
		stride := mp3_granule_samples * header.channels
		mut output := unsafe { pcm[i * stride..(i + 1) * stride] }
		decoder.decode_granule(mut input, header, side.granules[start..start + header.channels],
			mut intensity, mut output)!
	}
	decoder.save_reservoir(main, (input.pos + 7) / 8)
	return pcm
}

fn (mut decoder Mp3PcmDecoder) save_reservoir(data []u8, consumed int) {
	start := math.max(consumed, data.len - mp3_max_reservoir)
	decoder.reservoir.clear()
	decoder.reservoir << data[start..]
}

fn (mut decoder Mp3PcmDecoder) decode_granule(mut input Mp3Bits, header Mp3Header, granules []Mp3Granule, mut intensity [2][40]int, mut output []i16) ! {
	mut spectrum := []f32{len: mp3_granule_samples * header.channels}
	limit := input.limit
	for ch, granule in granules {
		if granule.bits > limit - input.pos {
			return error('MP3 granule exceeds the bit reservoir')
		}
		input.limit = input.pos + granule.bits
		scales := decode_mp3_scalefactors(mut input, granule, header, ch, mut intensity[ch]) or {
			return error('scalefactors for channel ${ch} at bit ${input.pos}/${input.limit}: ${err}')
		}
		start := ch * mp3_granule_samples
		mut bins := unsafe { spectrum[start..start + mp3_granule_samples] }
		decode_mp3_huffman(mut input, granule, granule.bands(header), scales, mut bins) or {
			return error('Huffman data for channel ${ch} at bit ${input.pos}/${input.limit}: ${err}')
		}
	}
	input.limit = limit
	if header.intensity() {
		mp3_intensity_stereo(mut spectrum, mut intensity[1], header, granules[0],
			granules[0].bands(header), granules[1].compression & 1)
	} else if header.mid_side() {
		mp3_mid_side(mut spectrum, 0, mp3_granule_samples)
	}
	for ch, granule in granules {
		start := ch * mp3_granule_samples
		history := ch * mp3_overlap_size
		mut bins := unsafe { spectrum[start..start + mp3_granule_samples] }
		mut overlap := unsafe { decoder.overlap[history..history + mp3_overlap_size] }
		mp3_hybrid_synthesis(mut bins, mut overlap, granule, header)
	}
	mp3_synthesis_filter(mut spectrum, mut decoder.history, mp3_slots, header.channels, mut output)
}
