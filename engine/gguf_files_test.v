module engine

import encoding.binary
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
