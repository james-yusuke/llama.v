module engine

import encoding.binary
import encoding.hex
import json2
import math
import os
import rand

fn append_test_string(mut bytes []u8, value string) {
	bytes << binary.little_endian_get_u64(u64(value.len))
	bytes << value.bytes()
}

fn shard_header(index u16, count u16, total u32, names []string, offset u64) []u8 {
	mut bytes := 'GGUF'.bytes()
	bytes << binary.little_endian_get_u32(3)
	bytes << binary.little_endian_get_u64(u64(names.len))
	bytes << binary.little_endian_get_u64(3)
	for i, key in ['split.no', 'split.count'] {
		append_test_string(mut bytes, key)
		bytes << binary.little_endian_get_u32(2)
		bytes << binary.little_endian_get_u16(if i == 0 { index } else { count })
	}
	append_test_string(mut bytes, 'split.tensors.count')
	bytes << binary.little_endian_get_u32(5)
	bytes << binary.little_endian_get_u32(total)
	for name in names {
		append_test_string(mut bytes, name)
		bytes << binary.little_endian_get_u32(1) // Rank
		bytes << binary.little_endian_get_u64(1) // Width
		bytes << binary.little_endian_get_u32(0) // F32
		bytes << binary.little_endian_get_u64(offset)
	}
	if names.len > 0 {
		bytes << []u8{len: (32 - bytes.len % 32) % 32}
	}
	return bytes
}

fn expect_load_error(path string, budget u64, message string) {
	_, mut mappings := read_model_files(path, budget) or {
		assert err.msg().contains(message)
		return
	}
	close_mappings(mut mappings)
	assert false, 'unexpectedly loaded ${path}'
}

fn test_split_gguf_checks_numbering_size_and_names() ! {
	dir := os.join_path(os.temp_dir(), 'llama-v-shards-${rand.uuid_v4()}')
	os.mkdir(dir)!
	defer { os.rmdir_all(dir) or { panic(err) } }
	first_path := os.join_path(dir, 'model' + split_suffix(0, 2))
	second_path := os.join_path(dir, 'model' + split_suffix(1, 2))
	one := binary.little_endian_get_u32(0x3f800000)
	two := binary.little_endian_get_u32(0x40000000)
	mut first := shard_header(0, 2, 2, ['one'], 0)
	first << one
	os.write_file_array(first_path, first)!
	expect_load_error(first_path, model_byte_limit, 'missing GGUF shard')

	for invalid in [
		shard_header(0, 2, 2, ['two'], 0),
		shard_header(1, 3, 2, ['two'], 0),
		shard_header(1, 2, 3, ['two'], 0),
	] {
		mut data := invalid.clone()
		data << two
		os.write_file_array(second_path, data)!
		expect_load_error(first_path, model_byte_limit, 'inconsistent GGUF split metadata')
	}
	mut duplicate := shard_header(1, 2, 2, ['one'], 0)
	duplicate << two
	os.write_file_array(second_path, duplicate)!
	expect_load_error(first_path, model_byte_limit, 'duplicate GGUF tensor across shards')

	mut outside := shard_header(1, 2, 2, ['two'], max_u64 - 31)
	outside << two
	os.write_file_array(second_path, outside)!
	expect_load_error(first_path, model_byte_limit, 'invalid GGUF tensor data range')

	mut second := shard_header(1, 2, 2, ['two'], 0)
	second << two
	os.write_file_array(second_path, second)!
	expect_load_error(second_path, model_byte_limit, 'open the first GGUF shard')
	expect_load_error(first_path, u64(first.len + second.len - 1), 'remaining model budget')
	g, mut mappings := read_model_files(first_path, u64(first.len + second.len))!
	defer { close_mappings(mut mappings) }
	assert g.vector('one', 1)! == [f32(1)]
	assert g.vector('two', 1)! == [f32(2)]
}

fn test_only_model_metadata_in_first_shard() ! {
	dir := os.join_path(os.temp_dir(), 'llama-v-metadata-${rand.uuid_v4()}')
	os.mkdir(dir)!
	defer { os.rmdir_all(dir) or { panic(err) } }
	first_path := os.join_path(dir, 'model' + split_suffix(0, 2))
	os.write_file_array(first_path, shard_header(0, 2, 1, [], 0))!
	mut second := shard_header(1, 2, 1, ['one'], 0)
	second << binary.little_endian_get_u32(0x3f800000)
	os.write_file_array(os.join_path(dir, 'model' + split_suffix(1, 2)), second)!
	g, mut mappings := read_model_files(first_path, model_byte_limit)!
	defer { close_mappings(mut mappings) }
	assert g.vector('one', 1)! == [f32(1)]
}

fn test_mapped_tensor_at_offset_above_four_gib() ! {
	// A sparse file exercises both mapping and tensor slicing with only a few pages.
	$if !windows && (amd64 || arm64) {
		path := os.join_path(os.temp_dir(), 'llama-v-large-${rand.uuid_v4()}.gguf')
		defer { os.rm(path) or { panic(err) } }
		offset := (u64(1) << 32) + 32
		mut header := shard_header(0, 1, 1, ['one'], offset)
		binary.little_endian_put_u32_at(mut header, 2, 4)
		mut file := os.create(path)!
		file.write(header)!
		file.seek(i64(offset) + header.len, .start)!
		file.write(binary.little_endian_get_u32(0x3f800000))!
		file.close()
		g, mut mappings := read_model_files(path, model_byte_limit)!
		defer { close_mappings(mut mappings) }
		info := g.tensor_info('one', [1])!
		assert info.offset == offset
		assert g.vector('one', 1)! == [f32(1)]
	}
}

struct AuxiliaryTensorFixture {
	reference string
	gguf      string
	tensors   []AuxiliaryTensorEntry
}

struct AuxiliaryTensorEntry {
	name           string
	kind           u32
	cols           int
	rows           int
	block_elements int
	block_bytes    int
	offset         u64
	data           string
}

fn test_gguf_auxiliary_tensor_layouts_from_pinned_ggml() ! {
	path := os.join_path(@VMODROOT, 'tests', 'reference', 'auxiliary-tensors.json')
	fixture := json2.decode[AuxiliaryTensorFixture](os.read_file(path)!)!
	assert fixture.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	assert fixture.tensors.map(it.kind) == [u32(9), 15, 24, 25, 26, 27, 28]
	bytes := hex.decode(fixture.gguf)!
	g := read_gguf_region(unsafe { &u8(bytes.data) }, u64(bytes.len))!
	assert g.tensors.len == fixture.tensors.len
	budget := g.check_weight_budget(
		backend:                  .vulkan
		max_decoded_weight_bytes: 1
		max_gpu_weight_bytes:     1
	)!
	assert budget.max_decoded_weight_bytes == 1 && budget.max_gpu_weight_bytes == 1
	for expected in fixture.tensors {
		tensor := g.tensors[expected.name]!
		assert tensor.shape == [expected.cols, expected.rows]
		assert u32(tensor.kind) == expected.kind
		assert tensor.kind.block_elements() == expected.block_elements
		assert tensor.kind.block_bytes() == expected.block_bytes
		assert tensor.offset == expected.offset
		data := tensor.bytes(0, tensor.size)!
		assert hex.encode(data) == expected.data
		if tensor.kind in [.q8_1, .q8_k] {
			check_activation_tensor(tensor, data)!
		}
		g.matrix(expected.name, expected.rows, expected.cols) or {
			assert err.msg().contains('cannot be used as model weights')
			continue
		}
		assert false, 'auxiliary GGML tensor accepted as a model matrix'
	}
	// GGUF stores the first Q8_1 tensor name immediately after the 24-byte header.
	width_offset := 24 + 8 + fixture.tensors[0].name.len + 4
	mut incomplete_block := bytes.clone()
	binary.little_endian_put_u64_at(mut incomplete_block, 63, width_offset)
	read_gguf_region(unsafe { &u8(incomplete_block.data) }, u64(incomplete_block.len)) or {
		assert err.msg().contains('invalid quantized row width for tensor q8_1')
		return
	}
	assert false, 'accepted an incomplete Q8_1 block'
}

fn check_activation_tensor(tensor TensorInfo, data []u8) ! {
	cols := tensor.shape[0]
	width := tensor.kind.block_elements()
	blocks := cols / width
	stride := tensor.kind.block_bytes()
	for row in 0 .. tensor.shape[1] {
		input := []f32{len: cols, init: f32((index * 37 + row * 11) % 255 - 127) / 64}
		affine := tensor.kind == .q8_1
		activation := if affine {
			quantize_q8_32_activations(input, true)
		} else {
			quantize_k_activations(input)
		}
		quantized := activation or { return error('reference activation could not be quantized') }
		for block in 0 .. blocks {
			start := (row * blocks + block) * stride
			if affine {
				assert float_to_half(quantized.scales[block]) == binary.little_endian_u16_at(data,
					start)
				assert float_to_half(quantized.scaled_sums[block]) == binary.little_endian_u16_at(data,
					start + 2)
			} else {
				assert math.f32_bits(quantized.scales[block]) == binary.little_endian_u32_at(data,
					start)
				for group in 0 .. width / 16 {
					sum := i16(binary.little_endian_u16_at(data, start + 4 + width + group * 2))
					assert quantized.sums[block * (width / 16) + group] == int(sum)
				}
			}
			for lane in 0 .. width {
				assert quantized.quants[block * width + lane] == i8(data[start + 4 + lane])
			}
		}
	}
}
