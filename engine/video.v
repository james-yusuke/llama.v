module engine

import math

@[params]
pub struct VideoOptions {
pub:
	fps                   f32 = 4
	timestamp_interval_ms i64 = 5000
}

// VideoEmbedding holds projected frames from one sampled video in playback order.
@[noinit]
pub struct VideoEmbedding {
	frames  []ImageEmbedding
	options VideoOptions
	rows    int
}

// new_video_embedding uses the rate of the supplied frames to place timestamp labels.
// A non-positive timestamp interval disables the labels.
pub fn new_video_embedding(frames []ImageEmbedding, options VideoOptions) !VideoEmbedding {
	if frames.len == 0 || options.fps <= 0 || math.is_nan(options.fps) || math.is_inf(options.fps, 0) {
		return error('video requires projected frames and a positive finite frame rate')
	}
	mut rows := 0
	for frame in frames {
		if frame.row_count() == 0 || frame.row_count() > max_int - rows || frame.grid.width != 0
			|| frame.grid.height != 0 {
			return error('video requires nonempty Gemma 4 vision frame embeddings')
		}
		rows += frame.row_count()
	}
	if options.timestamp_interval_ms > 0
		&& f64(video_elapsed_ms(frames.len - 1, options.fps)) / 60000 >= f64(max_int) {
		return error('video duration cannot be represented as timestamps')
	}
	return VideoEmbedding{ frames: frames.clone(), options: options, rows: rows }
}

pub fn (video &VideoEmbedding) frame_count() int {
	return video.frames.len
}

pub fn (video &VideoEmbedding) row_count() int {
	return video.rows
}

// frame_rows returns a copy of the projected rows for one sampled frame.
pub fn (video &VideoEmbedding) frame_rows(frame int) ![][]f32 {
	if frame < 0 || frame >= video.frames.len {
		return error('video frame index is outside the sampled sequence')
	}
	return video.frames[frame].rows()
}

fn video_elapsed_ms(frame int, fps f32) f32 {
	return f32(frame) / fps * 1000
}

fn video_timestamp(elapsed_ms f32) string {
	elapsed := elapsed_ms / 1000
	minutes := int(elapsed / 60)
	seconds := elapsed - f32(minutes) * 60
	centiseconds := int(math.round_to_even(f64(seconds) * 100))
	return '[${minutes}m${centiseconds / 100}.${centiseconds % 100:02}s]'
}

fn (model &Model) append_prompt_video(mut prompt MediaPrompt, video VideoEmbedding, labels MediaDelimiters, limit int) ! {
	model.append_prompt_text(mut prompt, 'Video:', limit)!
	mut next_timestamp_ms := f32(0)
	for index, frame in video.frames {
		model.append_prompt_embedding(mut prompt, MediaEmbedding{ rows: frame.rows, kind: .image },
			labels, limit)!
		if video.options.timestamp_interval_ms > 0 {
			elapsed_ms := video_elapsed_ms(index, video.options.fps)
			if elapsed_ms >= next_timestamp_ms {
				model.append_prompt_text(mut prompt, video_timestamp(elapsed_ms), limit)!
				next_timestamp_ms += f32(video.options.timestamp_interval_ms)
			}
		}
	}
}
