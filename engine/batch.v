module engine

pub struct BatchToken {
pub:
	sequence_id int
	token_id    int
	output      bool
}

pub struct SequenceLogits {
pub:
	sequence_id int
	position    int
	logits      []f32
}

// A BatchContext holds independent sequence caches on one projection backend.
@[heap; noinit]
pub struct BatchContext {
mut:
	backend   &ProjectorHandle
	model     &Model
	sequences map[int]&Context
	closed    bool
}

pub fn (mut model Model) new_batch_context(sequence_positions map[int]int, options ContextOptions) !&BatchContext {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.closed {
		return error('model is closed')
	}
	if sequence_positions.len == 0 {
		return error('a batch context needs at least one sequence')
	}
	attention, recurrent := model.config.cache_elements()
	mut remaining := model.options.max_cache_bytes
	for sequence, positions in sequence_positions {
		if positions < 1 || positions > model.config.context {
			return error('sequence ${sequence} capacity must be between 1 and ${model.config.context}')
		}
		bytes := u64(2 * attention * positions + recurrent) * sizeof(f32)
		if bytes > remaining || i64(positions) > model.config.max_cache_positions(remaining) {
			return error('batch sequence caches exceed the context cache budget')
		}
		remaining -= bytes
	}
	mut backend := model.new_projector_handle(options)!
	mut sequences := map[int]&Context{}
	for sequence, positions in sequence_positions {
		cache := new_cache(model.config, positions, model.options.max_cache_bytes) or {
			backend.close()
			return err
		}
		sequences[sequence] = &Context{
			capacity: positions
			model:    model
			cache:    cache
			backend:  backend
		}
	}
	model.live_contexts += sequences.len
	return &BatchContext{ backend: backend, model: model, sequences: sequences }
}

// set_loras switches the adapters for future tokens in every batch sequence.
pub fn (mut batch BatchContext) set_loras(selection []LoraSelection) ! {
	if batch.closed {
		return error('batch context is closed')
	}
	batch.backend.loras = batch.model.resolve_loras(selection)!
}

fn (batch &BatchContext) sequence(id int) !&Context {
	if batch.closed {
		return error('batch context is closed')
	}
	return batch.sequences[id] or { error('unknown sequence ID ${id}') }
}

// Decode interleaved tokens in input order and return the requested logits in that order.
pub fn (mut batch BatchContext) decode(tokens []BatchToken) ![]SequenceLogits {
	if tokens.len == 0 {
		return error('batch is empty')
	}
	mut pending := map[int]int{}
	for token in tokens {
		sequence := batch.sequence(token.sequence_id)!
		if sequence.failed {
			return error('reset sequence ${token.sequence_id} after a failed decode')
		}
		if token.token_id < 0 || token.token_id >= sequence.model.tokenizer.tokens.len {
			return error('token ID ${token.token_id} is outside the model vocabulary')
		}
		pending[token.sequence_id]++
		if pending[token.sequence_id] > sequence.capacity - sequence.position {
			return error('batch exceeds the remaining positions for sequence ${token.sequence_id}')
		}
		if i64(sequence.next_token_position()) + pending[token.sequence_id] > sequence.token_position_limit() {
			return error('batch exceeds the position limit for sequence ${token.sequence_id}')
		}
	}
	batch.flush_key_shifts()
	mut outputs := []SequenceLogits{}
	for token in tokens {
		mut sequence := batch.sequence(token.sequence_id)!
		position := sequence.next_token_position()
		pending[token.sequence_id]--
		logits := sequence.decode_token(token.token_id, token.output, pending[token.sequence_id] == 0)!
		if token.output {
			outputs << SequenceLogits{ sequence_id: token.sequence_id, position: position, logits: logits }
		}
	}
	return outputs
}

pub fn (mut batch BatchContext) reset_sequence(id int) ! {
	mut sequence := batch.sequence(id)!
	sequence.reset()!
}

// Copy the populated prefix and recurrent state into another sequence slot.
pub fn (mut batch BatchContext) copy_sequence(source_id int, destination_id int) ! {
	source := batch.sequence(source_id)!
	mut destination := batch.sequence(destination_id)!
	if source_id == destination_id {
		return
	}
	if source.failed {
		return error('reset sequence ${source_id} after a failed decode')
	}
	if source.position > destination.capacity {
		return error('source prefix exceeds the destination sequence capacity')
	}
	rope := batch.model.config.phi3_rope
	if source.position > 0 && rope.context_dependent()
		&& rope.uses_long_factors(source.capacity) != rope.uses_long_factors(destination.capacity) {
		return error('cannot copy a prefix across different Phi-3 RoPE modes')
	}
	source_arrays := source.snapshot_cache(source.position)
	mut destination_arrays := destination.snapshot_cache(source.position)
	for i, mut values in destination_arrays {
		copy(mut values, source_arrays[i])
	}
	destination.last_logits = source.last_logits.clone()
	destination.position = source.position
	destination.rope_offset = source.rope_offset
	destination.cache.set_cells(source.cache.cells.clone(), source.cache.shift_pending)
	destination.failed = false
}

pub fn (batch &BatchContext) sequence_logits(id int) ![]f32 {
	sequence := batch.sequence(id)!
	return sequence.logits()
}

pub fn (mut batch BatchContext) save_sequence(id int) ![]u8 {
	mut sequence := batch.sequence(id)!
	return sequence.save_state()
}

pub fn (mut batch BatchContext) restore_sequence(id int, data []u8) ! {
	mut sequence := batch.sequence(id)!
	sequence.restore_state(data)!
}

pub fn (mut batch BatchContext) close() {
	if batch.closed {
		return
	}
	batch.backend.close()
	for _, mut sequence in batch.sequences {
		sequence.close()
	}
	batch.closed = true
}
