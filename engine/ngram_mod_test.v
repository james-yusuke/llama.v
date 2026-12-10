module engine

import json2
import os

struct NgramModStep {
	begin   bool
	accept  int
	history []int
	draft   []int
}

struct NgramModCase {
	name    string
	n_match int
	n_max   int
	n_min   int
	steps   []NgramModStep
}

struct NgramModReference {
	reference string
	cases     []NgramModCase
}

fn test_ngram_mod_proposals_match_pinned_reference() ! {
	path := os.join_path(@VMODROOT, 'tests', 'reference', 'ngram-mod.json')
	fixture := json2.decode[NgramModReference](os.read_file(path)!)!
	assert fixture.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	assert fixture.cases.len == 4
	for example in fixture.cases {
		mut state := new_ngram_mod(
			n_match: example.n_match
			n_max:   example.n_max
			n_min:   example.n_min
		)!
		for i, step in example.steps {
			if step.begin {
				state.begin(step.history[..step.history.len - 1])
			}
			proposal := state.propose(step.history)!
			assert proposal == step.draft, '${example.name} step ${i}'
			if step.accept >= 0 && proposal.len > 0 {
				state.accept(step.accept)
			}
		}
	}
}
