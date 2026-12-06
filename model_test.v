module main

import os

fn test_rope_pairs_within_each_head() {
	mut interleaved := [f32(1), 2, 3, 4, 5, 6, 7, 8]
	mut split_half := interleaved.clone()
	cosine := [f32(0), 1]
	sine := [f32(1), 0]
	rotate(mut interleaved, 4, .interleaved, cosine, sine)
	rotate(mut split_half, 4, .split_half, cosine, sine)
	assert interleaved == [f32(-2), 1, 3, 4, -6, 5, 7, 8]
	assert split_half == [f32(-3), 2, 1, 4, -7, 6, 5, 8]
}

fn test_bundled_model_matches_llama_cpp_greedy_generation() ! {
	mut mapping := os.mmap_open(os.join_path(@VMODROOT, 'models', 'stories260K.gguf'), .read_only)!
	defer {
		mapping.close()
	}
	g := read_gguf(unsafe { mapping.bytes() })!
	model := load_model(&g, false)!
	prompt := model.tokenizer.encode('Once upon a time', 16)!
	steps := 8
	context := prompt.len + steps - 1
	mut cache := new_cache(model.config, context)!
	mut backend := Projector(CpuProjector{})
	mut logits := []f32{}
	for position, id in prompt {
		logits = model.forward(id, position, context, position == prompt.len - 1, mut cache, mut backend)!
	}
	mut completion := ''
	for i in 0 .. steps {
		id := sample(mut logits, 0)!
		assert !model.tokenizer.is_end(id)
		completion += model.tokenizer.piece(id)
		if i + 1 < steps {
			logits = model.forward(id, prompt.len + i, context, true, mut cache, mut backend)!
		}
	}
	assert completion == ', there was a little girl'
}

fn test_weight_budget_keeps_quantized_matrices_packed_on_vulkan() ! {
	// Each matrix can be decoded individually, but both exceed the F32 budget together.
	count := f32_weight_byte_limit / 8 + 2 * quant_block_size
	matrix := TensorInfo{
		shape: [quant_block_size, count / (2 * quant_block_size), 2]
		count: count
		kind:  .q8_0
		size:  count / quant_block_size * q8_block_bytes
	}
	g := Gguf{
		tensors: {
			'first':  matrix
			'second': matrix
		}
	}
	g.check_weight_budget(false)!
	g.check_weight_budget(true)!
}

fn test_vulkan_weight_budget_counts_packed_bytes_and_f16_expansion() ! {
	count := f32_weight_byte_limit / 4
	dense := TensorInfo{ shape: [32, count / 32], count: count, kind: .fp16, size: count * 2 }
	packed := TensorInfo{ shape: [32, 1, 2], count: 64, kind: .q4_0, size: 2 * q4_block_bytes }
	g := Gguf{
		tensors: {
			'dense':  dense
			'packed': packed
		}
	}
	g.check_weight_budget(false)!
	mut rejected := false
	g.check_weight_budget(true) or {
		assert err.msg().contains('Vulkan weight data exceeds')
		rejected = true
	}
	assert rejected
}
