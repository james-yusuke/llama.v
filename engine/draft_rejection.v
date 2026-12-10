module engine

import math

// DraftProbability describes one entry of the proposal distribution used to
// draw the token at the corresponding draft position.
pub struct DraftProbability {
pub:
	id          int
	probability f32
}

fn validate_draft_probabilities(draft []int, distributions [][]DraftProbability) ! {
	if distributions.len == 0 {
		return
	}
	if distributions.len != draft.len {
		return error('each draft token must have one proposal distribution')
	}
	for i, distribution in distributions {
		mut total := f64(0)
		mut contains_token := false
		mut seen := map[int]bool{}
		for item in distribution {
			if item.id < 0 || item.id in seen || !finite_logit(item.probability)
				|| item.probability < 0 || item.probability > 1 {
				return error('invalid candidate in draft distribution at position ${i}')
			}
			seen[item.id] = true
			total += item.probability
			contains_token = contains_token || (item.id == draft[i] && item.probability > 0)
		}
		if !contains_token || math.abs(total - 1) > 0.0001 {
			return error('draft distribution at position ${i} must be normalized and include its sampled token')
		}
	}
}

// The target candidates already reflect the target sampler and the grammar
// mask. Accept with min(1,p/q), or sample the positive residual p-q.
fn (mut sampler Sampler) reject_draft_token(proposal int, q []DraftProbability, fallback int) (int, bool) {
	sampler.sort_candidates()
	mut proposal_probabilities := map[int]f32{}
	for item in q {
		proposal_probabilities[item.id] = item.probability
	}
	q_proposal := proposal_probabilities[proposal]
	mut p_proposal := f32(0)
	for candidate in sampler.candidates {
		if candidate.id == proposal {
			p_proposal = candidate.probability
			break
		}
	}
	if q_proposal > 0 && (p_proposal >= q_proposal
		|| sampler.reject_draw.uniform_f32() < p_proposal / q_proposal) {
		return proposal, true
	}
	mut residual := []DraftProbability{}
	mut weight_sum := f32(0)
	for candidate in sampler.candidates {
		weight := candidate.probability - proposal_probabilities[candidate.id]
		if weight > 0 {
			residual << DraftProbability{ id: candidate.id, probability: weight }
			weight_sum += weight
		}
	}
	if weight_sum == 0 {
		return fallback, false
	}
	mut weight := sampler.reject_draw.uniform_f32() * weight_sum
	for candidate in residual {
		weight -= candidate.probability
		if weight <= 0 {
			return candidate.id, false
		}
	}
	return residual.last().id, false
}
