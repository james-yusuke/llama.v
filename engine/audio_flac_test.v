module engine

import encoding.binary
import encoding.hex
import json2
import math
import os

struct FlacDecoderCase {
	name    string
	flac    string
	samples []f32
}

struct FlacDecoderReference {
	reference string
	cases     []FlacDecoderCase
}

fn read_flac_test_reference() !FlacDecoderReference {
	path := os.join_path(@VMODROOT, 'tests', 'reference', 'flac.json')
	return json2.decode[FlacDecoderReference](os.read_file(path)!)!
}

fn test_flac_matches_pinned_miniaudio() ! {
	reference := read_flac_test_reference()!
	assert reference.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	assert reference.cases.len == 4
	for spec in reference.cases {
		actual := decode_audio(hex.decode(spec.flac)!)!
		assert actual.len == spec.samples.len, spec.name
		for i, expected in spec.samples {
			assert math.abs(actual[i] - expected) < 0.000002, '${spec.name} sample ${i}'
		}
	}
}

fn test_flac_length_budgets_and_malformed_data() ! {
	reference := read_flac_test_reference()!
	data := hex.decode(reference.cases[2].flac)!
	_, frame_start := read_flac_metadata(data)!
	mut unknown := data.clone()
	binary.big_endian_put_u64_at(mut unknown, binary.big_endian_u64_at(data, 18) & ~u64(0xfffffffff),
		18)
	assert decode_audio_flac(unknown)! == decode_audio_flac(data)!
	for input in [data, unknown] {
		if _ := decode_audio_flac(input, max_samples: 47) {
			assert false, 'accepted FLAC over the sample budget'
		}
	}
	mut metadata := data.clone()
	metadata[7] -= 1
	mut header := data.clone()
	header[frame_start + 6] ^= 1
	mut checksum := data.clone()
	checksum[checksum.len - 1] ^= 1
	for invalid in [metadata, header, checksum, data[..data.len - 1], 'fLaC'.bytes()] {
		if _ := decode_audio(invalid) {
			assert false, 'decoded malformed FLAC data'
		}
	}
}
