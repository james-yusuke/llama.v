module engine

pub struct DraftResult {
pub:
	tokens   []int
	proposed int
	accepted int
	ended    bool
}

@[params]
pub struct DraftVerificationOptions {
pub:
	grammar       &Grammar = unsafe { nil }
	probabilities [][]DraftProbability
}

struct DraftCheckpoint {
	position  int
	logits    []f32
	recurrent []LayerState
}

struct DraftGrammarCheckpoint {
	frontier GrammarPrefix
	triggers GrammarTriggers
	nodes    int
}

fn (grammar &Grammar) draft_checkpoint() DraftGrammarCheckpoint {
	if isnil(grammar) {
		return DraftGrammarCheckpoint{}
	}
	return DraftGrammarCheckpoint{
		frontier: grammar.frontier
		triggers: GrammarTriggers{
			...grammar.triggers
			pieces: grammar.triggers.pieces.clone()
		}
		nodes:    grammar.nodes.len
	}
}

fn (mut grammar Grammar) rewind_draft(checkpoint DraftGrammarCheckpoint) {
	grammar.rollback(checkpoint.nodes)
	grammar.frontier = checkpoint.frontier
	grammar.triggers = checkpoint.triggers
}

fn (context &Context) draft_checkpoint() !DraftCheckpoint {
	logits := context.logits()!
	mut recurrent := []LayerState{cap: context.cache.recurrent.len}
	for layer in context.cache.recurrent {
		recurrent << LayerState{ history: layer.history.clone(), memory: layer.memory.clone() }
	}
	return DraftCheckpoint{ position: context.position, logits: logits, recurrent: recurrent }
}

fn (mut context Context) rewind_draft(checkpoint DraftCheckpoint) {
	// The draft only wrote KV rows beyond this position. Recurrent state
	// consumes history in place and must be restored before replay.
	context.position = checkpoint.position
	context.last_logits = checkpoint.logits
	context.cache.rollback.clear()
	for i, state in checkpoint.recurrent {
		copy(mut context.cache.recurrent[i].history, state.history)
		copy(mut context.cache.recurrent[i].memory, state.memory)
	}
	context.failed = false
}

fn (mut context Context) retain_draft_prefix(checkpoint DraftCheckpoint, prefix []int, logits []f32) ! {
	position := checkpoint.position + prefix.len
	if context.cache.rollback.contains(position) {
		context.restore_recurrent_before(position)!
		context.position = position
		context.last_logits = logits
		return
	}
	context.rewind_draft(checkpoint)
	if prefix.len == 0 {
		return
	}
	_, recurrent_elements := context.model.config.cache_elements()
	if recurrent_elements > 0 {
		context.decode(prefix)!
	} else {
		context.position = position
		context.last_logits = logits
	}
}

fn (sampler &Sampler) draft_trial() &Sampler {
	return &Sampler{
		...sampler
		history:     sampler.history.clone()
		dry_history: sampler.dry_history.clone()
		counts:      sampler.counts.clone()
		candidates:  []SampleCandidate{cap: sampler.candidates.len}
	}
}

// verify_draft evaluates proposed tokens and checks them against the target
// sampler. It commits the matching prefix and a target replacement or bonus
// token. End tokens stop verification and stay out of the KV cache.
// Callers prefill the context and seed the sampler history before the first
// verification. The context needs room for the draft and one extra token.
pub fn (mut context Context) verify_draft(draft []int, mut sampler Sampler, options DraftVerificationOptions) !DraftResult {
	validate_draft_probabilities(draft, options.probabilities)!
	if draft.len >= context.capacity - context.position {
		return error('draft and target token exceed the remaining context')
	}
	checkpoint := context.draft_checkpoint()!
	mut grammar := options.grammar
	grammar_checkpoint := grammar.draft_checkpoint()
	mut committed := false
	defer {
		if !committed {
			context.rewind_draft(checkpoint)
			if !isnil(grammar) {
				grammar.rewind_draft(grammar_checkpoint)
			}
		}
	}
	mut trial := sampler.draft_trial()
	result := context.verify_draft_tokens(draft, options.probabilities, checkpoint, mut trial,
		mut grammar)!
	sampler = *trial
	committed = true
	return result
}

fn (mut context Context) verify_draft_tokens(draft []int, probabilities [][]DraftProbability, checkpoint DraftCheckpoint, mut sampler Sampler, mut grammar Grammar) !DraftResult {
	frames := if draft.len == 0 {
		[]BatchLogits{}
	} else {
		context.decode_batch(draft, []bool{len: draft.len, init: true})!
	}
	mut accepted := 0
	mut ended := false
	mut tokens := []int{cap: draft.len + 1}
	for i in 0 .. draft.len + 1 {
		logits := if i == 0 { checkpoint.logits } else { frames[i - 1].logits }
		previous_mu := sampler.mirostat_mu
		fallback := if !isnil(grammar) {
			mut candidates := logits.clone()
			grammar.apply(mut candidates)!
			sampler.sample(candidates)!
		} else {
			sampler.sample(logits)!
		}
		id, matched := if i < draft.len && probabilities.len > 0 {
			sampler.reject_draft_token(draft[i], probabilities[i], fallback)
		} else {
			fallback, i < draft.len && fallback == draft[i]
		}
		if sampler.options.mirostat != 0 && id != fallback {
			sampler.mirostat_mu = previous_mu
			sampler.observe_mirostat(id)
		}
		if !isnil(grammar) {
			grammar.accept(id)!
		}
		sampler.accept(id)
		tokens << id
		ended = context.model.tokenizer.is_end(id)
		if ended || !matched {
			break
		}
		accepted++
	}

	if accepted < draft.len {
		logits := if accepted > 0 { frames[accepted - 1].logits } else { checkpoint.logits }
		context.retain_draft_prefix(checkpoint, draft[..accepted], logits)!
	}
	if !ended {
		context.decode([tokens.last()])!
	}
	return DraftResult{ tokens: tokens, proposed: draft.len, accepted: accepted, ended: ended }
}
