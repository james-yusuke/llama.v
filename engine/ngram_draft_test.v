module engine

import json2
import os

struct NgramReferenceCase {
	name    string
	size_n  int
	size_m  int
	history []int
	draft   []int
}

struct NgramReference {
	reference string
	cases     []NgramReferenceCase
}

fn test_simple_ngram_proposals_match_pinned_reference() ! {
	path := os.join_path(@VMODROOT, 'tests', 'reference', 'ngram-simple.json')
	fixture := json2.decode[NgramReference](os.read_file(path)!)!
	assert fixture.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	assert fixture.cases.len == 6
	for example in fixture.cases {
		proposed := ngram_draft(example.history, size_n: example.size_n, size_m: example.size_m)!
		assert proposed == example.draft, example.name
	}
}
