module engine

import math

@[heap]
struct SharedKvCache {
	capacity      int
	rope_capacity int
mut:
	keys          []f32
	values        []f32
	cells         []CacheCell
	owners        []int
	free          []int
	next          int
	shift_pending bool
}

fn new_shared_kv_cache(attention i64, recurrent i64, capacity int, rope_capacity int, max_bytes u64) !&SharedKvCache {
	if recurrent != 0 || attention == 0 {
		return error('a shared KV cache requires an attention-only model')
	}
	if capacity < 1 || i64(capacity) > i64(max_int) / attention
		|| u64(capacity) > max_bytes / (u64(attention) * 2 * sizeof(f32)) {
		return error('shared KV cells exceed the context cache budget or have invalid capacity')
	}
	elements := int(attention * capacity)
	return &SharedKvCache{
		capacity:      capacity
		rope_capacity: rope_capacity
		keys:          []f32{len: elements}
		values:        []f32{len: elements}
		cells:         []CacheCell{len: capacity}
		owners:        []int{len: capacity}
	}
}

fn (cache &SharedKvCache) available() int {
	return cache.capacity - cache.next + cache.free.len
}

// Callers reserve enough space for the entire operation before allocating rows.
fn (mut cache SharedKvCache) allocate(cell CacheCell) int {
	mut slot := cache.next
	if cache.free.len > 0 {
		slot = cache.free.pop()
	} else {
		cache.next++
	}
	cache.cells[slot] = cell
	cache.owners[slot] = 1
	return slot
}

fn (mut cache SharedKvCache) release(slot int) {
	cache.owners[slot]--
	if cache.owners[slot] == 0 {
		cache.free << slot
	}
}

fn (mut cache KvCache) retain_shared_row(slot int) {
	cache.shared.owners[slot]++
	cache.shared_rows << slot
	cache.next_position = math.max(cache.next_position, cache.shared.cells[slot].position + 1)
}

fn (mut cache KvCache) release_shared_rows() {
	for slot in cache.shared_rows {
		cache.shared.release(slot)
	}
	cache.shared_rows.clear()
	cache.next_position = 0
}

fn (mut batch BatchContext) decode_shared_token(token BatchToken, mut primary Context, mut pending map[int]int) ![]f32 {
	position := primary.next_token_position()
	slot := batch.shared.allocate(CacheCell{ position: position })
	primary.cache.shared_rows << slot
	mut need_logits := token.output
	for id in token.shared_with {
		pending[id]--
		need_logits = need_logits || pending[id] == 0
	}
	logits := primary.decode_token(token.token_id, need_logits, pending[token.sequence_id] == 0) or {
		primary.cache.shared_rows.pop()
		batch.shared.release(slot)
		return err
	}
	primary.cache.next_position = position + 1
	for id in token.shared_with {
		mut sequence := batch.sequence(id)!
		sequence.cache.retain_shared_row(slot)
		sequence.position++
		if pending[id] == 0 {
			sequence.last_logits = logits.clone()
		}
	}
	return logits
}

// Add the destination to each source cell in [start, end) without copying KV.
// Existing destination cells remain visible. Negative bounds open the range.
pub fn (mut batch BatchContext) share_sequence_range(source_id int, destination_id int, start int, end int) ! {
	source := batch.sequence(source_id)!
	mut destination := batch.sequence(destination_id)!
	if isnil(batch.shared) {
		return error('sharing a cache range requires a shared batch context')
	}
	if source_id == destination_id {
		return
	}
	source.check_cache_edit()!
	destination.check_cache_edit()!
	mut present := map[int]bool{}
	for slot in destination.cache.shared_rows {
		present[slot] = true
	}
	mut added := []int{}
	for slot in source.cache.shared_rows {
		position := batch.shared.cells[slot].position
		if !present[slot] && cache_position_in_range(position, start, end) {
			added << slot
		}
	}
	if added.len > destination.capacity - destination.position {
		return error('shared cache range exceeds the destination sequence capacity')
	}
	for slot in added {
		destination.cache.retain_shared_row(slot)
	}
	destination.position += added.len
}

// Remove only this sequence's membership unless a shifted position was evicted.
fn (mut context Context) remove_shared_rows(start int, end int) {
	mut retained := 0
	mut next_position := 0
	for slot in context.cache.shared_rows {
		position := context.cache.shared.cells[slot].position
		if position < 0 || cache_position_in_range(position, start, end) {
			context.cache.shared.release(slot)
		} else {
			context.cache.shared_rows[retained] = slot
			retained++
			next_position = math.max(next_position, position + 1)
		}
	}
	context.cache.shared_rows.trim(retained)
	context.cache.next_position = next_position
	context.position = retained
	if retained == 0 {
		context.last_logits = []f32{}
		context.rope_offset = 0
	}
}

fn (mut context Context) allocate_snapshot_rows(count int, cells []CacheCell, pending bool) ! {
	mut available := context.cache.shared.available()
	for slot in context.cache.shared_rows {
		available += int(context.cache.shared.owners[slot] == 1)
	}
	if count > available {
		return error('sequence snapshot exceeds the available shared KV cells')
	}
	context.cache.release_shared_rows()
	for row in 0 .. count {
		cell := if cells.len > 0 { cells[row] } else { CacheCell{ position: row } }
		context.cache.shared_rows << context.cache.shared.allocate(cell)
		context.cache.next_position = math.max(context.cache.next_position, cell.position + 1)
	}
	context.cache.shared.shift_pending = context.cache.shared.shift_pending || pending
}

fn (mut batch BatchContext) change_shared_positions(sequence &Context, start int, end int, delta int, divisor int) ! {
	mut changes := map[int]CacheCell{}
	for slot in sequence.cache.shared_rows {
		cell := batch.shared.cells[slot]
		if cache_position_in_range(cell.position, start, end) {
			changes[slot] = move_cache_cell(cell, delta, divisor, sequence.token_position_limit())!
		}
	}
	if changes.len == 0 {
		return
	}
	for slot, cell in changes {
		batch.shared.cells[slot] = cell
	}
	batch.shared.shift_pending = true
	for _, mut member in batch.sequences {
		// This empty range only prunes cells shifted below zero and refreshes the next position.
		member.remove_shared_rows(0, 0)
	}
}

fn (mut batch BatchContext) flush_shared_key_shifts() {
	if !batch.shared.shift_pending {
		return
	}
	stride := batch.shared.capacity
	rope_capacity := batch.shared.rope_capacity
	for slot in 0 .. batch.shared.next {
		if batch.shared.owners[slot] > 0 {
			batch.model.rotate_cached_key_row(mut batch.shared.keys, slot, stride, rope_capacity,
				batch.shared.cells[slot].shift)
			batch.shared.cells[slot].shift = 0
		}
	}
	batch.shared.shift_pending = false
}
