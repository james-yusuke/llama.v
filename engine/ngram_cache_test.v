module engine

import encoding.binary
import encoding.hex
import io.util
import json2
import os

struct NgramCacheReference {
	reference string
	cases     []NgramCacheCase
}

struct NgramCacheCase {
	name   string
	corpus string
	prior  string
	merged string
	steps  []NgramCacheStep
}

struct NgramCacheStep {
	begin   bool
	history []int
	draft   []int
}

fn test_ngram_cache_matches_pinned_proposals_and_persisted_counts() ! {
	fixture := os.join_path(@VMODROOT, 'tests', 'reference', 'ngram-cache.json')
	reference := json2.decode[NgramCacheReference](os.read_file(fixture)!)!
	assert reference.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	assert reference.cases.len == 4
	dir := util.temp_dir(pattern: 'llama-v-ngram-cache-*')!
	defer { os.rmdir_all(dir) or {} }
	for example in reference.cases {
		static_path := if example.corpus != '' {
			os.join_path(dir, example.name + '.static')
		} else {
			''
		}
		dynamic_path := os.join_path(dir, example.name + '.dynamic')
		expected_path := os.join_path(dir, example.name + '.expected')
		if static_path != '' {
			os.write_file_array(static_path, hex.decode(example.corpus)!)!
		}
		if example.prior != '' {
			os.write_file_array(dynamic_path, hex.decode(example.prior)!)!
		}
		os.write_file_array(expected_path, hex.decode(example.merged)!)!
		mut cache := new_ngram_cache(static_path: static_path, dynamic_path: dynamic_path)!
		for i, step in example.steps {
			if step.begin {
				cache.begin()
			}
			proposal := cache.propose(step.history)!
			assert proposal == step.draft, '${example.name} step ${i}'
		}
		cache.save()!
		bytes := os.read_bytes(dynamic_path)!
		cache.save()!
		assert os.read_bytes(dynamic_path)! == bytes
		if static_path != '' {
			assert os.read_bytes(static_path)! == hex.decode(example.corpus)!
		}
		expected := read_ngram_table(expected_path, false)!
		saved := read_ngram_table(dynamic_path, false)!
		assert saved.len == expected.len, example.name
		for key, row in expected {
			actual := saved[key] or { return error('missing n-gram record for ${example.name}') }
			assert actual.tokens == row.tokens, example.name
		}
	}
}

fn test_ngram_cache_merges_saves_from_stale_instances() ! {
	dir := util.temp_dir(pattern: 'llama-v-ngram-merge-*')!
	defer { os.rmdir_all(dir) or {} }
	path := os.join_path(dir, 'dynamic')
	mut first := new_ngram_cache(dynamic_path: path)!
	mut second := new_ngram_cache(dynamic_path: path)!
	first.propose([100, 20, 3, 40, 5])!
	second.propose([11, 20, 3, 40, 6])!
	first.save()!
	second.save()!
	first.propose([100, 20, 3, 40, 5, 20, 3, 40, 6])!
	first.save()!
	saved := read_ngram_table(path, false)!
	bigram := saved[ngram_cache_key([3, 40])] or { return error('missing saved bigram') }
	assert bigram.tokens.len == 2
	assert bigram.tokens[5] == 1
	assert bigram.tokens[6] == 2
}

fn test_ngram_cache_rejects_truncated_counts_and_invalid_keys() ! {
	dir := util.temp_dir(pattern: 'llama-v-ngram-invalid-*')!
	defer { os.rmdir_all(dir) or {} }
	path := os.join_path(dir, 'invalid')
	mut data := ngram_cache_key([1, 2]).bytes()
	data << binary.little_endian_get_u32(1)
	os.write_file_array(path, data)!
	if _ := new_ngram_cache(dynamic_path: path) {
		assert false, 'accepted a truncated token record'
	}
	binary.little_endian_put_u32_at(mut data, 0xffffffff, 0)
	data << binary.little_endian_get_u32(3)
	data << binary.little_endian_get_u32(1)
	os.write_file_array(path, data)!
	if _ := new_ngram_cache(static_path: path) {
		assert false, 'accepted a padded key beginning with -1'
	}
}

fn test_ngram_cache_can_draft_from_a_two_token_history() ! {
	mut corpus := NgramTable{}
	corpus[ngram_cache_key([11, 12])] = &NgramCounts{
		tokens: {
			13: u32(2)
		}
	}
	mut cache := NgramCache{ corpus: corpus }
	short := cache.propose([11])!
	proposal := cache.propose([11, 12])!
	assert short == []
	assert proposal == [13]
}
