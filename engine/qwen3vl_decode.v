module engine

fn (mut context Context) decode_qwen3vl_image(embedding MediaEmbedding, need_logits bool) ![]f32 {
	base := context.position - context.rope_offset
	dim := context.model.config.dim
	mut output := []f32{}
	for i, row in embedding.rows {
		y, x := i / embedding.grid.width, i % embedding.grid.width
		rotary_position := MropePosition{ axes: [base, base + y, base + x, 0]! }
		final := need_logits && i + 1 == embedding.rows.len
		mut hidden := row[..dim].clone()
		// The pinned 2D causal mask admits a row-major prefix of this image.
		encoded := context.model.forward_hidden(mut hidden, context.position, context.capacity,
			final, mut context.cache, mut context.backend,
			rope:      rotary_position
			deepstack: row[dim..]
		) or {
			context.failed = true
			return err
		}
		if final {
			output = context.model.project_logits(encoded, mut context.backend) or {
				context.failed = true
				return err
			}
		}
		context.position++
	}
	context.rope_offset += embedding.rope_offset()
	context.last_logits = output.clone()
	return output
}
