module engine

import encoding.binary
import math
import runtime
import sync

// Keep each worker chunk large enough to amortize TaskGroup spawn and join overhead,
// and cap worker count to avoid oversubscribing memory-bandwidth-bound matvecs.
const min_elements_per_worker = i64(524_288)
const max_projection_workers = 8

struct LinearQuantBlock {
	scale   f32
	bias    f32
	high    u32
	nibbles int
}

@[direct_array_access; inline]
fn linear_quant_block(data []u8, start int, kind WeightKind) LinearQuantBlock {
	scale := half_to_float(binary.little_endian_u16_at(data, start))
	if kind == .q4_1 {
		return LinearQuantBlock{
			scale:   scale
			bias:    half_to_float(binary.little_endian_u16_at(data, start + 2))
			nibbles: start + 4
		}
	}
	signed := kind == .q5_0
	high_offset := start + if signed { 2 } else { 4 }
	return LinearQuantBlock{
		scale:   scale
		bias:    if signed {
			-16 * scale
		} else {
			half_to_float(binary.little_endian_u16_at(data, start + 2))
		}
		high:    binary.little_endian_u32_at(data, high_offset)
		nibbles: high_offset + 4
	}
}

@[direct_array_access; inline]
fn (block LinearQuantBlock) weight(data []u8, lane int) f32 {
	packed := data[block.nibbles + lane % 16]
	low := u32((packed >> (4 * (lane / 16))) & 15)
	value := low | (((block.high >> lane) & 1) << 4)
	return block.scale * f32(value) + block.bias
}

// K-quants store eight groups of 32 values in each 256-value block.
@[direct_array_access]
fn decode_quant_block(data []u8, start int, kind WeightKind, mut output []f32, dest int) {
	if kind.block_elements() == quant_block_size {
		block := linear_quant_block(data, start, kind)
		for lane in 0 .. quant_block_size {
			output[dest + lane] = block.weight(data, lane)
		}
		return
	}
	if kind == .q6_k {
		scale := half_to_float(binary.little_endian_u16_at(data, start + 208))
		for group in 0 .. 8 {
			half := group / 4
			low := start + half * 64 + (group % 2) * 32
			high := start + 128 + half * 32
			shift := 4 * (group % 4 / 2)
			high_shift := 2 * (group % 4)
			for lane in 0 .. 32 {
				local_scale := f32(i8(data[start + 192 + group * 2 + lane / 16])) * scale
				value := int((data[low + lane] >> shift) & 15) | (int((data[high + lane] >> high_shift) & 3) << 4)
				output[dest + group * 32 + lane] = local_scale * f32(value - 32)
			}
		}
		return
	}
	scale := half_to_float(binary.little_endian_u16_at(data, start))
	minimum := half_to_float(binary.little_endian_u16_at(data, start + 2))
	low := start + if kind == .q5_k { 48 } else { 16 }
	for group in 0 .. 8 {
		local_scale, local_min := if group < 4 {
			data[start + 4 + group] & 63, data[start + 8 + group] & 63
		} else {
			packed := data[start + 8 + group]
			sc := (packed & 15) | ((data[start + group] >> 6) << 4)
			mn := (packed >> 4) | ((data[start + 4 + group] >> 6) << 4)
			sc, mn
		}
		for lane in 0 .. 32 {
			packed := data[low + (group / 2) * 32 + lane]
			mut value := (packed >> (4 * (group % 2))) & 15
			if kind == .q5_k {
				value |= ((data[start + 16 + lane] >> group) & 1) << 4
			}
			output[dest + group * 32 + lane] = scale * f32(local_scale) * f32(value) - minimum * f32(local_min)
		}
	}
}

@[direct_array_access]
fn dot_quant_block(data []u8, start int, kind WeightKind, input []f32, col int) f32 {
	mut sum := f32(0)
	if kind.block_elements() == quant_block_size {
		block := linear_quant_block(data, start, kind)
		for lane in 0 .. quant_block_size {
			sum += block.weight(data, lane) * input[col + lane]
		}
		return sum
	}
	if kind == .q6_k {
		scale := half_to_float(binary.little_endian_u16_at(data, start + 208))
		for group in 0 .. 8 {
			half := group / 4
			low := start + half * 64 + (group % 2) * 32
			high := start + 128 + half * 32
			shift := 4 * (group % 4 / 2)
			high_shift := 2 * (group % 4)
			in_base := col + group * 32
			scale_lo := f32(i8(data[start + 192 + group * 2])) * scale
			scale_hi := f32(i8(data[start + 192 + group * 2 + 1])) * scale
			for lane in 0 .. 16 {
				value := int((data[low + lane] >> shift) & 15) | (int((data[high + lane] >> high_shift) & 3) << 4)
				sum += (scale_lo * f32(value - 32)) * input[in_base + lane]
			}
			for lane in 16 .. 32 {
				value := int((data[low + lane] >> shift) & 15) | (int((data[high + lane] >> high_shift) & 3) << 4)
				sum += (scale_hi * f32(value - 32)) * input[in_base + lane]
			}
		}
		return sum
	}
	scale := half_to_float(binary.little_endian_u16_at(data, start))
	minimum := half_to_float(binary.little_endian_u16_at(data, start + 2))
	low := start + if kind == .q5_k { 48 } else { 16 }
	for group in 0 .. 8 {
		local_scale, local_min := if group < 4 {
			data[start + 4 + group] & 63, data[start + 8 + group] & 63
		} else {
			packed := data[start + 8 + group]
			sc := (packed & 15) | ((data[start + group] >> 6) << 4)
			mn := (packed >> 4) | ((data[start + 4 + group] >> 6) << 4)
			sc, mn
		}
		d_scale := scale * f32(local_scale)
		d_min := minimum * f32(local_min)
		low_base := low + (group / 2) * 32
		shift := 4 * (group % 2)
		in_base := col + group * 32
		if kind == .q5_k {
			for lane in 0 .. 32 {
				packed := data[low_base + lane]
				value := ((packed >> shift) & 15) | (((data[start + 16 + lane] >> group) & 1) << 4)
				sum += (d_scale * f32(value) - d_min) * input[in_base + lane]
			}
		} else {
			for lane in 0 .. 32 {
				packed := data[low_base + lane]
				value := (packed >> shift) & 15
				sum += (d_scale * f32(value) - d_min) * input[in_base + lane]
			}
		}
	}
	return sum
}

@[direct_array_access]
fn project_quant_blocks_range(data []u8, kind WeightKind, input []f32, out_ptr &f32, row_start int, row_end int) {
	width := kind.block_elements()
	stride := kind.block_bytes()
	row_bytes := (input.len / width) * stride
	mut offset := row_start * row_bytes
	for row in row_start .. row_end {
		mut sum := f32(0)
		for col := 0; col < input.len; col += width {
			sum += dot_quant_block(data, offset, kind, input, col)
			offset += stride
		}
		unsafe {
			out_ptr[row] = sum
		}
	}
}

// The loader verifies that each row has complete blocks. The projector checks
// the input width before calling these kernels.
@[direct_array_access]
fn project_q8_0_range(data []u8, input []f32, out_ptr &f32, row_start int, row_end int) {
	row_bytes := (input.len / quant_block_size) * q8_block_bytes
	mut block := row_start * row_bytes
	for row in row_start .. row_end {
		mut sum := f32(0)
		for col := 0; col < input.len; col += quant_block_size {
			scale := half_to_float(binary.little_endian_u16_at(data, block))
			mut dot := f32(0)
			for j in 0 .. quant_block_size {
				dot += f32(i8(data[block + 2 + j])) * input[col + j]
			}
			sum += scale * dot
			block += q8_block_bytes
		}
		unsafe {
			out_ptr[row] = sum
		}
	}
}

@[direct_array_access]
fn project_q4_0_range(data []u8, input []f32, out_ptr &f32, row_start int, row_end int) {
	row_bytes := (input.len / quant_block_size) * q4_block_bytes
	mut block := row_start * row_bytes
	for row in row_start .. row_end {
		mut sum := f32(0)
		for col := 0; col < input.len; col += quant_block_size {
			scale := half_to_float(binary.little_endian_u16_at(data, block))
			mut low := f32(0)
			mut high := f32(0)
			for j in 0 .. quant_block_size / 2 {
				value := data[block + 2 + j]
				low += f32(int(value & 15) - 8) * input[col + j]
				high += f32(int(value >> 4) - 8) * input[col + quant_block_size / 2 + j]
			}
			sum += scale * (low + high)
			block += q4_block_bytes
		}
		unsafe {
			out_ptr[row] = sum
		}
	}
}

fn project_quantized_range(data []u8, kind WeightKind, input []f32, out_ptr &f32, row_start int, row_end int) {
	match kind {
		.q4_0 { project_q4_0_range(data, input, out_ptr, row_start, row_end) }
		.q8_0 { project_q8_0_range(data, input, out_ptr, row_start, row_end) }
		else { project_quant_blocks_range(data, kind, input, out_ptr, row_start, row_end) }
	}
}

fn projection_workers(rows int, cols int) int {
	if rows < 4 || cols <= 0 {
		return 1
	}
	by_work := int((i64(rows) * i64(cols)) / min_elements_per_worker)
	if by_work < 2 {
		return 1
	}
	cpus := runtime.nr_cpus()
	return math.min(math.min(cpus, max_projection_workers), math.min(by_work, rows))
}

fn project_quantized(data []u8, kind WeightKind, input []f32, mut output []f32) ! {
	project_quantized_with_workers(data, kind, input, mut output, projection_workers(output.len,
		input.len))!
}

fn project_quantized_with_workers(data []u8, kind WeightKind, input []f32, mut output []f32, requested_workers int) ! {
	rows := output.len
	if rows == 0 {
		return
	}
	out_ptr := unsafe { &f32(output.data) }
	workers := math.min(requested_workers, rows)
	if workers <= 1 {
		project_quantized_range(data, kind, input, out_ptr, 0, rows)
		return
	}
	// Each worker owns a disjoint row stripe and writes only to out_ptr[row_start..row_end].
	sync.with_task_group[bool](fn [data, kind, input, out_ptr, rows, workers] (mut group sync.TaskGroup[bool]) ! {
		for worker in 0 .. workers {
			row_start := worker * rows / workers
			row_end := (worker + 1) * rows / workers
			if row_start == row_end {
				continue
			}
			group.spawn(fn [data, kind, input, out_ptr, row_start, row_end] () !bool {
				project_quantized_range(data, kind, input, out_ptr, row_start, row_end)
				return true
			})!
		}
	})!
}

// The pinned CPU K-quantized matvec rounds activations to Q8_K. Expand the
// rounded values for the shared F32-input CPU and GPU kernels.
fn projection_activations(kind WeightKind, input []f32) []f32 {
	if kind !in [.q4_k, .q5_k, .q6_k] || input.len % kind.block_elements() != 0 {
		return input
	}
	width := kind.block_elements()
	mut rounded := []f32{len: input.len}
	for start := 0; start < input.len; start += width {
		mut peak := f32(0)
		for i in start .. start + width {
			value := input[i]
			if math.is_nan(value) || math.is_inf(value, 0) {
				return input
			}
			if math.abs(value) > math.abs(peak) {
				peak = value
			}
		}
		if peak == 0 {
			continue
		}
		inverse := f32(-127) / peak
		if math.is_inf(inverse, 0) {
			return input
		}
		scale := 1 / inverse
		for i in start .. start + width {
			quant := math.round_to_even(f32(inverse * input[i]))
			rounded[i] = f32(math.min(127, quant)) * scale
		}
	}
	return rounded
}
