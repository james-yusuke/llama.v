module engine

import encoding.hex
import json2
import math
import os

struct Mp3DecoderCase {
	name    string
	mp3     string
	samples []f32
}

struct Mp3DecoderReference {
	reference string
	cases     []Mp3DecoderCase
}

struct MpegDecoderCase {
	name    string
	mpeg    string
	samples []f32
}

struct MpegDecoderReference {
	reference string
	cases     []MpegDecoderCase
}

fn load_mp3_test_reference() !Mp3DecoderReference {
	path := os.join_path(@VMODROOT, 'tests', 'reference', 'mp3.json')
	return json2.decode[Mp3DecoderReference](os.read_file(path)!)!
}

fn test_mp3_matches_pinned_miniaudio() ! {
	reference := load_mp3_test_reference()!
	assert reference.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	assert reference.cases.len == 4
	for spec in reference.cases {
		actual := decode_audio(hex.decode(spec.mp3)!)!
		assert_mpeg_waveform(spec.name, actual, spec.samples)
	}
}

fn test_mpeg_layers_one_and_two_match_pinned_miniaudio() ! {
	path := os.join_path(@VMODROOT, 'tests', 'reference', 'mpeg.json')
	reference := json2.decode[MpegDecoderReference](os.read_file(path)!)!
	assert reference.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	assert reference.cases.len == 8
	for spec in reference.cases {
		data := hex.decode(spec.mpeg)!
		actual := decode_audio(data)!
		assert_mpeg_waveform(spec.name, actual, spec.samples)
		if _ := decode_audio_mpeg(data, max_samples: 16) {
			assert false, 'decoded MPEG audio beyond the configured sample budget'
		}
		if _ := decode_audio_mp3(data) {
			assert false, 'decoded Layer I or II through the Layer III API'
		}
		first, _, header := mp3_first_frame(data)!
		mut decoder := Mp3PcmDecoder{}
		if _ := decoder.decode_layer12(data[first..first + 5], header) {
			assert false, 'decoded incomplete MPEG subband allocation'
		}
	}
}

fn assert_mpeg_waveform(name string, actual []f32, reference []f32) {
	assert actual.len == reference.len, name
	mut error_sum := f64(0)
	for i, expected in reference {
		difference := math.abs(actual[i] - expected)
		assert difference < 0.000065, '${name} sample ${i}'
		error_sum += f64(difference) * difference
	}
	assert math.sqrt(error_sum / f64(actual.len)) < 0.000006, name
}

fn test_mp3_rejects_short_packets_and_excess_output() ! {
	reference := load_mp3_test_reference()!
	file := hex.decode(reference.cases[0].mp3)!
	for invalid in ['ID3'.bytes(), file[..9], file[..file.len / 2]] {
		if _ := decode_audio_mp3(invalid) {
			assert false, 'decoded an incomplete MP3 file'
		}
	}
	if _ := decode_audio_mp3(file, max_samples: 32) {
		assert false, 'decoded MP3 beyond the configured sample budget'
	}
}
