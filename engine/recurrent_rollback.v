module engine

import math

struct RecurrentRollback {
	slots  int
	stride int
mut:
	base  []f32
	steps []f32
	first int = -1
	count int
	slot  int = -1
}

fn (c Config) rollback_elements(slots int) (i64, i64) {
	_, recurrent := c.cache_elements()
	if slots == 0 || recurrent == 0 {
		return 0, 0
	}
	if c.delta.interval > 0 {
		layers := c.layers - c.layers / c.delta.interval
		return recurrent, i64(layers) * c.delta.rollback_width()
	}
	return 0, recurrent
}

fn (c Config) rollback_bytes(slots int, positions int) u64 {
	slots_limit := math.min(slots, positions - 1)
	base, stride := c.rollback_elements(slots_limit)
	return u64(base + stride * slots_limit) * sizeof(f32)
}

fn (mut rollback RecurrentRollback) clear() {
	rollback.first = -1
	rollback.count = 0
	rollback.slot = -1
}

fn (mut context Context) begin_recurrent_chunk(tokens int) {
	if context.cache.rollback.slots == 0 {
		return
	}
	context.cache.rollback.clear()
	// The first token is the oldest state that can be retained from this chunk.
	if tokens >= 2 && tokens - 1 <= context.cache.rollback.slots {
		context.cache.rollback.first = context.next_token_position() + 1
	}
}

fn (cache &KvCache) store_recurrent(mut data []f32) {
	mut start := 0
	for layer in cache.recurrent {
		middle := start + layer.history.len
		end := middle + layer.memory.len
		mut history := unsafe { data[start..middle] }
		mut memory := unsafe { data[middle..end] }
		copy(mut history, layer.history)
		copy(mut memory, layer.memory)
		start = end
	}
}

fn (mut cache KvCache) load_recurrent(data []f32) {
	mut start := 0
	for mut layer in cache.recurrent {
		middle := start + layer.history.len
		end := middle + layer.memory.len
		copy(mut layer.history, unsafe { data[start..middle] })
		copy(mut layer.memory, unsafe { data[middle..end] })
		start = end
	}
}

fn (mut cache KvCache) record_recurrent_before(position int) {
	cache.rollback.slot = -1
	if cache.rollback.first < 0 || position < cache.rollback.first {
		return
	}
	slot := position - cache.rollback.first
	if slot >= cache.rollback.slots {
		return
	}
	cache.rollback.slot = slot
	if cache.rollback.base.len > 0 {
		if slot == 0 {
			mut base := unsafe { cache.rollback.base }
			cache.store_recurrent(mut base)
		}
	} else {
		start := slot * cache.rollback.stride
		mut step := unsafe { cache.rollback.steps[start..start + cache.rollback.stride] }
		cache.store_recurrent(mut step)
	}
}

fn (rollback &RecurrentRollback) contains(position int) bool {
	return rollback.first >= 0 && position >= rollback.first
		&& position - rollback.first < rollback.count
}

fn (mut context Context) restore_recurrent_before(position int) ! {
	if !context.cache.rollback.contains(position) {
		return error('recurrent rollback needs a snapshot from the latest decode chunk')
	}
	steps := position - context.cache.rollback.first
	stride := context.cache.rollback.stride
	if context.cache.rollback.base.len > 0 {
		base := unsafe { context.cache.rollback.base }
		context.cache.load_recurrent(base)
		context.replay_delta_inputs(steps)
	} else {
		start := steps * stride
		step := unsafe { context.cache.rollback.steps[start..start + stride] }
		context.cache.load_recurrent(step)
	}
	context.cache.rollback.clear()
}

fn (mut context Context) replay_delta_inputs(steps int) {
	c := context.model.config.delta
	width := c.rollback_width()
	mixed_len := c.channels()
	alpha_end := mixed_len + c.value_heads
	mut mixed := []f32{len: mixed_len}
	for step in 0 .. steps {
		mut offset := step * context.cache.rollback.stride
		for i, layer in context.model.layers {
			if c.recurrent(i) {
				input := unsafe { context.cache.rollback.steps[offset..offset + width] }
				copy(mut mixed, unsafe { input[..mixed_len] })
				layer.delta.advance_recurrence(mut mixed, unsafe { input[mixed_len..alpha_end] },
					unsafe { input[alpha_end..] }, c, context.model.config.epsilon,
					mut context.cache.recurrent[i])
				offset += width
			}
		}
	}
}

// Remove a suffix from the latest eligible decode, preserving the recurrent state
// before the removed tokens. The next decode produces new logits.
pub fn (mut context Context) rollback_recurrent(tokens int) ! {
	if context.closed || context.failed {
		return error('recurrent rollback needs an open context after successful decoding')
	}
	if tokens < 1 || tokens >= context.position {
		return error('recurrent rollback must remove a nonempty suffix and keep at least one token')
	}
	position := context.position - tokens
	context.restore_recurrent_before(position)!
	context.position = position
	context.last_logits = []f32{}
}
