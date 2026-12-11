module engine

import math

pub enum DraftSampling {
	greedy
	probabilistic
}

@[params]
pub struct DraftModelOptions {
pub mut:
	max_tokens      int = 3
	min_tokens      int
	min_probability f32
	sampling        DraftSampling
}

@[params]
pub struct DraftStepOptions {
pub:
	max_output_tokens int
	grammar           &Grammar = unsafe { nil }
}

// DraftContext owns one draft sequence and borrows a prefilled target.
@[heap; noinit]
pub struct DraftContext {
	target  &Context
	options DraftModelOptions
mut:
	context       &Context = unsafe { nil }
	closed        bool
	proposal_draw SamplerRng
	proposal_seed ?u32
}

fn check_draft_vocabulary(target &Tokenizer, draft &Tokenizer) ! {
	if (target.bpe == none) != (draft.bpe == none) {
		return error('draft tokenizer type differs from the target')
	}
	if target.add_bos != draft.add_bos || (target.add_bos && target.bos != draft.bos) {
		return error('draft BOS settings differ from the target')
	}
	if math.abs(target.tokens.len - draft.tokens.len) > 128 {
		return error('draft vocabulary size differs from the target by more than 128 tokens')
	}
	// The pinned draft compatibility test permits different special IDs
	// below five and compares the text of all remaining shared IDs.
	for id in 5 .. math.min(target.tokens.len, draft.tokens.len) {
		if target.tokens[id] != draft.tokens[id] {
			return error('draft vocabulary differs from the target at token ${id}')
		}
	}
}

// new_draft_context starts a draft sequence from the same tokens as target.
// These tokens must be the full prefix currently cached by the target.
pub fn (mut model Model) new_draft_context(target &Context, prefix []int, options DraftModelOptions) !&DraftContext {
	if target.closed || target.failed || target.position == 0 || target.position != prefix.len {
		return error('draft prefix must match the position of a prefilled target context')
	}
	if options.max_tokens < 0 || options.min_tokens < 0 || math.is_nan(options.min_probability)
		|| options.min_probability < 0 || options.min_probability > 1 {
		return error('invalid draft length or probability threshold')
	}
	check_draft_vocabulary(&target.model.tokenizer, &model.tokenizer)!
	mut draft := &DraftContext{ target: target, options: options }
	positions := int(math.min(i64(target.capacity), model.max_cache_positions()))
	if options.max_tokens == 0 || positions <= prefix.len
		|| prefix.any(it < 0 || it >= model.tokenizer.tokens.len) {
		return draft
	}
	mut context := model.new_context(positions)!
	context.decode(prefix) or {
		context.close()
		return err
	}
	draft.context = context
	return draft
}

pub fn (draft &DraftContext) active() bool {
	return !draft.closed && !isnil(draft.context)
}

fn (mut draft DraftContext) disable() {
	if !isnil(draft.context) {
		draft.context.close()
		draft.context = unsafe { nil }
	}
}

pub fn (mut draft DraftContext) close() {
	draft.disable()
	draft.closed = true
}

// advance follows tokens decoded separately by the target. A target token
// absent from the draft vocabulary ends drafting for the current sequence.
pub fn (mut draft DraftContext) advance(tokens []int) ! {
	if draft.closed {
		return error('draft context is closed')
	}
	if !draft.active() || tokens.len == 0 {
		return
	}
	if tokens.len > draft.context.capacity - draft.context.position
		|| tokens.any(it < 0 || it >= draft.context.model.tokenizer.tokens.len) {
		draft.disable()
		return
	}
	draft.context.decode(tokens)!
}

struct DraftSample {
	id            int
	confident     bool
	probabilities []DraftProbability
}

fn draft_candidate(logits []f32, options DraftModelOptions, temperature f32, mut draw SamplerRng) !DraftSample {
	mut values := logits.clone()
	greedy := sample(mut values, 0)!
	if options.sampling == .greedy && options.min_probability == 0 {
		return DraftSample{ id: greedy, confident: true }
	}
	mut candidates := []SampleCandidate{cap: values.len}
	for i, logit in values {
		candidates << SampleCandidate{ id: i, logit: logit }
	}
	mut selector := &Sampler{
		options:    SamplerOptions{ top_k: 10, temperature: temperature }
		candidates: candidates
		draw:       draw
	}
	selector.apply_top_k()
	if options.sampling == .greedy {
		selector.normalize()!
		return DraftSample{ id: greedy, confident: selector.candidates[0].probability >= options.min_probability }
	}
	selector.apply_temperature()!
	id := if temperature <= 0 { selector.select_greedy()! } else { selector.select_distribution()! }
	draw = selector.draw
	return DraftSample{
		id:            id
		confident:     selector.candidates[0].probability >= options.min_probability
		probabilities: selector.candidates.filter(it.probability > 0).map(DraftProbability{
			id:          it.id
			probability: it.probability
		})
	}
}

// step drafts with top-10 proposals and checks them with the target
// sampler. Both caches follow the emitted target tokens. If verification
// fails, the target, draft, sampler and grammar stay at the previous prefix.
pub fn (mut draft DraftContext) step(mut target Context, mut sampler Sampler, options DraftStepOptions) !DraftResult {
	if draft.closed || voidptr(draft.target) != voidptr(target) {
		return error('draft context does not belong to this target sequence')
	}
	if options.max_output_tokens < 0 {
		return error('draft output token limit cannot be negative')
	}
	remaining := target.capacity - target.position
	if remaining < 1 {
		return error('the target context has no room for another token')
	}
	if !draft.active() {
		return target.verify_draft([], mut sampler, grammar: options.grammar)
	}
	if draft.context.position != target.position {
		return error('target and draft context positions differ')
	}

	target_checkpoint := target.draft_checkpoint()!
	draft_checkpoint := draft.context.draft_checkpoint()!
	mut grammar := options.grammar
	grammar_checkpoint := grammar.draft_checkpoint()
	mut committed := false
	defer {
		if !committed {
			target.rewind_draft(target_checkpoint)
			draft.context.rewind_draft(draft_checkpoint)
			if !isnil(grammar) {
				grammar.rewind_draft(grammar_checkpoint)
			}
		}
	}
	mut limit := math.min(draft.options.max_tokens, remaining - 1)
	limit = math.min(limit, draft.context.capacity - draft.context.position - 1)
	if options.max_output_tokens > 0 {
		limit = math.min(limit, options.max_output_tokens - 1)
	}
	mut proposal := []int{}
	mut post_token := [][]f32{}
	mut probabilities := [][]DraftProbability{}
	probabilistic := draft.options.sampling == .probabilistic
	seed := sampler.seed
	mut proposal_draw := draft.proposal_draw
	if probabilistic && (draft.proposal_seed or { seed ^ u32(1) }) != seed {
		proposal_draw.seed(seed ^ u32(0x85ebca6b))
	}
	for _ in 0 .. math.max(0, limit) {
		logits := if post_token.len == 0 { draft_checkpoint.logits } else { post_token.last() }
		// Clip before sampling so q assigns its full mass to target IDs.
		count := if probabilistic {
			math.min(logits.len, target.model.tokenizer.tokens.len)
		} else {
			logits.len
		}
		candidate := draft_candidate(logits[..count], draft.options, sampler.options.temperature,
			mut proposal_draw)!
		id := candidate.id
		if !candidate.confident || id >= target.model.tokenizer.tokens.len {
			break
		}
		proposal << id
		if probabilistic {
			probabilities << candidate.probabilities
		}
		post_token << draft.context.decode([id])!
		if target.model.tokenizer.is_end(id) || draft.context.model.tokenizer.is_end(id) {
			break
		}
	}
	if proposal.len < draft.options.min_tokens {
		draft.context.rewind_draft(draft_checkpoint)
		proposal.clear()
		post_token.clear()
		probabilities.clear()
	}
	mut trial := sampler.draft_trial()
	result := target.verify_draft_tokens(proposal, probabilities, target_checkpoint, mut trial,
		mut grammar)!
	if result.accepted < proposal.len {
		prefix_logits := if result.accepted == 0 {
			draft_checkpoint.logits
		} else {
			post_token[result.accepted - 1]
		}
		draft.context.retain_draft_prefix(draft_checkpoint, proposal[..result.accepted],
			prefix_logits)!
	}
	if !result.ended {
		draft.advance([result.tokens.last()])!
	}
	sampler = *trial
	if probabilistic {
		draft.proposal_draw = proposal_draw
		draft.proposal_seed = seed
	}
	committed = true
	return result
}
