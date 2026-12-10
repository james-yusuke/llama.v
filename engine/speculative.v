module engine

pub struct DraftResult {
pub:
	tokens   []int
	accepted int
	ended    bool
}

struct DraftCheckpoint {
	position  int
	logits    []f32
	recurrent []LayerState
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
	for i, state in checkpoint.recurrent {
		copy(mut context.cache.recurrent[i].history, state.history)
		copy(mut context.cache.recurrent[i].memory, state.memory)
	}
	context.failed = false
}

fn (sampler &Sampler) draft_trial() &Sampler {
	return &Sampler{
		...sampler
		history:    sampler.history.clone()
		counts:     sampler.counts.clone()
		candidates: []SampleCandidate{cap: sampler.candidates.len}
	}
}

// verify_draft evaluates proposed tokens and checks them against the target
// sampler. It commits the matching prefix and a target replacement or bonus
// token. End tokens stop verification and stay out of the KV cache.
// Callers prefill the context and seed the sampler history before the first
// verification. The context needs room for the draft and one extra token.
pub fn (mut context Context) verify_draft(draft []int, mut sampler Sampler) !DraftResult {
	if draft.len >= context.capacity - context.position {
		return error('draft and target token exceed the remaining context')
	}
	checkpoint := context.draft_checkpoint()!
	mut committed := false
	defer {
		if !committed {
			context.rewind_draft(checkpoint)
		}
	}
	frames := if draft.len == 0 {
		[]BatchLogits{}
	} else {
		context.decode_batch(draft, []bool{len: draft.len, init: true})!
	}
	mut trial := sampler.draft_trial()
	mut accepted := 0
	mut ended := false
	mut tokens := []int{cap: draft.len + 1}
	for i in 0 .. draft.len + 1 {
		logits := if i == 0 { checkpoint.logits } else { frames[i - 1].logits }
		id := trial.sample(logits)!
		trial.accept(id)
		tokens << id
		ended = context.model.tokenizer.is_end(id)
		if ended || i == draft.len || id != draft[i] {
			break
		}
		accepted++
	}

	if accepted < draft.len {
		context.rewind_draft(checkpoint)
		_, recurrent_elements := context.model.config.cache_elements()
		if accepted > 0 {
			if recurrent_elements > 0 {
				context.decode(draft[..accepted])!
			} else {
				context.position += accepted
				context.last_logits = frames[accepted - 1].logits
			}
		}
	}
	if !ended {
		context.decode([tokens.last()])!
	}
	sampler = *trial
	committed = true
	return DraftResult{ tokens: tokens, accepted: accepted, ended: ended }
}
