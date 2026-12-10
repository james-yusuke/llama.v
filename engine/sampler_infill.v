module engine

import math

// InfillVocabulary holds rendered pieces and the model's termination tokens.
@[heap; noinit]
pub struct InfillVocabulary {
	pieces []string
	ends   map[int]bool
	end    int
}

// infill_vocabulary prepares the model vocabulary for the infill sampler.
pub fn (mut model Model) infill_vocabulary() !&InfillVocabulary {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.closed {
		return error('model is closed')
	}
	tokenizer := &model.tokenizer
	mut pieces := []string{cap: tokenizer.tokens.len}
	for id, token in tokenizer.tokens {
		pieces << match tokenizer.types[id] {
			1, 6 { tokenizer.piece(id) }
			4 { token }
			else { '' }
		}
	}
	return &InfillVocabulary{
		pieces: pieces
		ends:   tokenizer.end_tokens.clone()
		end:    tokenizer.infill_end
	}
}

fn (mut sampler Sampler) apply_infill() ! {
	vocab := sampler.options.infill_vocab
	sampler.sort_candidates()
	sampler.normalize()!
	mut eog := f32(0)
	mut text := f32(0)
	for item in sampler.candidates {
		if item.id < 0 || item.id >= vocab.pieces.len {
			return error('infill candidate is outside the model vocabulary')
		}
		if item.id in vocab.ends {
			eog += item.probability
		} else {
			text += item.probability
		}
	}

	if 3 * eog * f32(sampler.candidates.len) > text {
		_, total := sampler.filter_infill(2)
		sampler.scale_infill_probabilities(total)
		return
	}

	sampler.combine_infill_prefixes()
	first := sampler.candidates[0].probability
	non_eog, total := sampler.filter_infill(0.2)
	if non_eog == 0 {
		previous := if sampler.candidates.len > 0 {
			sampler.candidates[0].probability
		} else {
			first
		}
		sampler.candidates = [SampleCandidate{ id: vocab.end, logit: 1, probability: previous }]
		return
	}
	sampler.scale_infill_probabilities(total)
	_, remaining := sampler.filter_infill(1 / f32(non_eog + 1))
	sampler.scale_infill_probabilities(remaining)
}

fn (mut sampler Sampler) scale_infill_probabilities(total f32) {
	if total > 0 {
		for mut item in sampler.candidates {
			item.probability /= total
		}
	}
}

// Index matching extensions in the original candidate order. The merge order
// matters because an earlier merge changes a candidate's accumulated mass.
fn (mut sampler Sampler) combine_infill_prefixes() {
	vocab := sampler.options.infill_vocab
	mut pieces := []string{cap: sampler.candidates.len}
	mut extensions := map[string][]int{}
	for item in sampler.candidates {
		piece := if math.is_inf(item.logit, -1) { '' } else { vocab.pieces[item.id] }
		pieces << piece
		if piece != '' && piece !in extensions {
			extensions[piece] = []
		}
	}
	for i, piece in pieces {
		for length in 1 .. piece.len + 1 {
			prefix := piece[..length]
			if prefix in extensions {
				extensions[prefix] << i
			}
		}
	}
	for head, piece in pieces {
		matches := extensions[piece] or { continue }
		for extension in matches {
			if math.is_inf(sampler.candidates[head].logit, -1) {
				break
			}
			if extension == head || math.is_inf(sampler.candidates[extension].logit, -1) {
				continue
			}
			dst, src := if sampler.candidates[extension].probability > sampler.candidates[head].probability {
				extension, head
			} else {
				head, extension
			}
			sampler.candidates[dst].probability += sampler.candidates[src].probability
			sampler.candidates[src].probability = 0
			sampler.candidates[src].logit = f32(math.inf(-1))
		}
	}
}

fn (mut sampler Sampler) filter_infill(threshold f32) (int, f32) {
	mut kept := 0
	mut non_eog := 0
	mut total := f32(0)
	for item in sampler.candidates {
		eog := item.id in sampler.options.infill_vocab.ends
		if !eog && item.probability < threshold {
			continue
		}
		if !eog {
			non_eog++
		}
		total += item.probability
		sampler.candidates[kept] = item
		kept++
	}
	sampler.candidates.trim(kept)
	return non_eog, total
}
