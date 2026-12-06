module main

import encoding.binary
import math
import vsl.vulkan
import vtl

// Vulkan 1.0 guarantees at least this much range per storage buffer.
const packed_buffer_limit = 128 * 1024 * 1024
const packed_rows_per_group = 8
const packed_shader = $embed_file('shaders/quantized_matvec.spv')

fn (mut backend GpuProjector) init_packed_pipeline() ! {
	device := backend.anchor.data.data.device
	bytes := unsafe { packed_shader.data().vbytes(packed_shader.len) }
	mut words := []u32{len: bytes.len / 4}
	for i in 0 .. words.len {
		words[i] = binary.little_endian_u32_at(bytes, i * 4)
	}
	shape := device.buffer(vulkan.DeviceSize(3 * sizeof(u32)))!
	pipeline := device.create_pipeline(words, 'main') or {
		shape.release()
		return err
	}
	backend.packed_shape = shape
	backend.packed_pipeline = pipeline
}

fn upload_packed_matrix(device &vulkan.Device, packed []u8, bytes_per_buffer int) ![]&vulkan.GpuBuffer {
	mut buffers := []&vulkan.GpuBuffer{}
	mut complete := false
	defer {
		if !complete {
			for buffer in buffers {
				buffer.release()
			}
		}
	}
	for start := 0; start < packed.len; start += bytes_per_buffer {
		end := math.min(start + bytes_per_buffer, packed.len)
		data := packed[start..end]
		// The shader reads uint words. Pad only the final word in each buffer.
		aligned_size := (data.len + 3) & ~3
		buffer := device.buffer(vulkan.DeviceSize(aligned_size))!
		buffers << buffer
		if aligned_size == data.len {
			buffer.load(data)!
		} else {
			mut padded := []u8{len: aligned_size}
			copy(mut padded, data)
			buffer.load(padded)!
		}
	}
	complete = true
	return buffers
}

fn (mut backend GpuProjector) project_packed(weight &WeightMatrix, input &vtl.VulkanTensor[f32]) ![]f32 {
	if isnil(backend.packed_pipeline) {
		backend.init_packed_pipeline()!
	}
	device := backend.anchor.data.data.device
	block_bytes := weight.kind.block_bytes()
	blocks_per_row := weight.cols / weight.kind.block_elements()
	row_bytes := blocks_per_row * block_bytes
	rows_per_buffer := math.min(packed_buffer_limit / row_bytes, weight.rows)
	key := u64(voidptr(weight))
	weights := backend.packed_weights[key] or {
		buffers := upload_packed_matrix(device, weight.packed, rows_per_buffer * row_bytes)!
		backend.packed_weights[key] = buffers
		buffers
	}
	pipeline := backend.packed_pipeline
	pipeline.update_buffer(1, input.data.data)!
	pipeline.update_buffer(3, backend.packed_shape)!
	mut result := []f32{len: weight.rows}
	for i, buffer in weights {
		start := i * rows_per_buffer
		rows := math.min(rows_per_buffer, weight.rows - start)
		output := backend.output_buffer(rows)!
		shape := [u32(rows), u32(blocks_per_row), u32(block_bytes)]
		backend.packed_shape.load(unsafe { shape.data.vbytes(3 * int(sizeof(u32))) })!
		pipeline.update_buffer(0, buffer)!
		pipeline.update_buffer(2, output.data.data)!
		groups := (rows + packed_rows_per_group - 1) / packed_rows_per_group
		vulkan.dispatch_sync(device, pipeline, u32(groups) * vulkan.workgroup_size_x, 1, 1)!
		mut bytes := unsafe { voidptr(&result[start]).vbytes(rows * int(sizeof(f32))) }
		output.data.data.store(mut bytes)!
	}
	return result
}
