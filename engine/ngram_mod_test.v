module engine

import json2
import os

struct NgramModStep {
	sequence int
	begin    bool
	accept   int
	history  []int
	draft    []int
}

struct NgramModCase {
	name      string
	n_match   int
	n_max     int
	n_min     int
	sequences int
	steps     []NgramModStep
}

struct NgramModReference {
	reference string
	cases     []NgramModCase
}

fn test_ngram_mod_proposals_match_pinned_reference() ! {
	path := os.join_path(@VMODROOT, 'tests', 'reference', 'ngram-mod.json')
	fixture := json2.decode[NgramModReference](os.read_file(path)!)!
	assert fixture.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	assert fixture.cases.len == 5
	for example in fixture.cases {
		mut state := new_ngram_mod(
			n_match: example.n_match
			n_max:   example.n_max
			n_min:   example.n_min
		)!
		mut sequences := [state]
		for _ in 1 .. example.sequences {
			sequences << state.new_sequence()
		}
		for i, step in example.steps {
			mut sequence := sequences[step.sequence]
			if step.begin {
				sequence.begin(step.history[..step.history.len - 1])
			}
			proposal := sequence.propose(step.history)!
			assert proposal == step.draft, '${example.name} step ${i}'
			if step.accept >= 0 && proposal.len > 0 {
				sequence.accept(step.accept)
			}
		}
	}
}
