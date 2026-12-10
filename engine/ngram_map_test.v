module engine

import json2
import os

struct NgramMapStep {
	begin   int
	accept  int
	history []int
	draft   []int
}

struct NgramMapCase {
	name     string
	size_n   int
	size_m   int
	min_hits int
	key_only bool
	steps    []NgramMapStep
}

struct NgramMapReference {
	reference string
	cases     []NgramMapCase
}

fn test_ngram_map_proposals_match_pinned_reference() ! {
	path := os.join_path(@VMODROOT, 'tests', 'reference', 'ngram-map.json')
	fixture := json2.decode[NgramMapReference](os.read_file(path)!)!
	assert fixture.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	assert fixture.cases.len == 5
	for example in fixture.cases {
		mut state := new_ngram_map(
			size_n:   example.size_n
			size_m:   example.size_m
			min_hits: example.min_hits
			key_only: example.key_only
		)!
		for i, step in example.steps {
			if step.begin >= 0 {
				state.begin(step.begin)!
			}
			proposed := state.propose(step.history)!
			assert proposed == step.draft, '${example.name} step ${i}'
			if step.accept >= 0 {
				state.accept(step.accept)
			}
		}
	}
}
