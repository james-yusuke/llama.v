module engine

import math

const gemma4_audio_step_frames = gemma4_audio_history * gemma4_audio_frames_per_row

@[params]
pub struct AudioStreamOptions {
pub:
	step_ms int = 320
}

// AudioStreamBatch contains the rows emitted by one step. Eof is set on the
// empty steps after the final batch. Delimiters are separate from the audio.
@[noinit]
pub struct AudioStreamBatch {
pub:
	audio       AudioEmbedding
	begin_token ?int
	end_token   ?int
	eof         bool
mut:
	begin_row []f32
	end_row   []f32
}

pub fn (batch &AudioStreamBatch) row_count() int {
	return batch.audio.row_count() + int(batch.begin_row.len > 0) + int(batch.end_row.len > 0)
}

// rows returns owned decoder input rows in order, including any delimiters.
pub fn (batch &AudioStreamBatch) rows() [][]f32 {
	mut rows := [][]f32{cap: batch.row_count()}
	if batch.begin_row.len != 0 {
		rows << batch.begin_row.clone()
	}
	rows << batch.audio.rows()
	if batch.end_row.len != 0 {
		rows << batch.end_row.clone()
	}
	return rows
}

// AudioStream projects mono 16 kHz PCM incrementally. The caller owns it and
// calls push, flush and step serially. Each stream has its own encoder state.
@[heap; noinit]
pub struct AudioStream {
	encoder    Gemma4Audio
	delimiters MediaDelimiters
	begin_row  []f32
	end_row    []f32
	step_size  int
mut:
	projector &AudioProjector
	state     Gemma4AudioState
	pcm       []f32
	pcm_start i64
	seg_start i64
	frames    int
	encoded   i64
	flushing  bool
	ending    bool
	started   bool
	drained   bool
}

// open_audio_stream creates a stream for an EmbeddingGemma 2 or causal Gemma 4 model.
// The stream owns its projector and can outlive the text model. Call close when done.
pub fn (mut model Model) open_audio_stream(path string, options AudioStreamOptions) !&AudioStream {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.closed || (model.arch != 'gemma-embedding2' && !model.causal_gemma4_media()) {
		return error('streaming audio requires an open EmbeddingGemma 2 or causal Gemma 4 model')
	}
	delimiters := model.media_delimiters(.audio)!
	mut projector := model.open_audio_projector_locked(path)!
	encoder := projector.encoder
	if encoder is Gemma4Audio {
		step_frames := math.max(gemma4_audio_frames_per_row, options.step_ms / 10)
		step_size := ((step_frames + gemma4_audio_step_frames - 1) / gemma4_audio_step_frames) * gemma4_audio_step_frames
		return &AudioStream{
			encoder:    encoder
			delimiters: delimiters
			begin_row:  model.embedding.row(delimiters.begin)
			end_row:    model.embedding.row(delimiters.end)
			step_size:  step_size
			projector:  projector
			state:      encoder.new_state()
		}
	}
	projector.close()
	return error('streaming audio requires a Gemma 4 audio projector')
}

// push queues finite mono 16 kHz PCM. Call step periodically to release PCM
// that is no longer needed by the spectrogram.
pub fn (mut stream AudioStream) push(samples []f32) ! {
	if stream.projector.closed || stream.ending {
		return error('audio stream is closed or finished')
	}
	if samples.len > max_int - stream.pcm.len
		|| i64(samples.len) > max_i64 - stream.pcm_start - stream.pcm.len {
		return error('audio stream sample count exceeds the supported range')
	}
	if samples.any(math.is_nan(it) || math.is_inf(it, 0)) {
		return error('audio samples must be finite')
	}
	stream.pcm << samples
}

// flush schedules all available rows for the next step. When end is true,
// a partial row can be emitted and no more PCM may be pushed. The return value
// is the number of audio rows through this flush, excluding the delimiters.
pub fn (mut stream AudioStream) flush(end bool) !i64 {
	if stream.projector.closed || stream.ending {
		return error('audio stream is closed or finished')
	}
	stream.flushing = true
	stream.ending = end
	samples := stream.pcm_start + stream.pcm.len
	full_rows := (samples / gemma4_audio_segment) * gemma4_audio_segment_rows(gemma4_audio_segment)
	tail := int(samples % gemma4_audio_segment)
	return full_rows + if end {
		gemma4_audio_segment_rows(tail)
	} else {
		gemma4_audio_stream_frames(tail) / gemma4_audio_frames_per_row
	}
}

// encoded_rows returns the number of audio rows emitted so far, without delimiters.
pub fn (stream &AudioStream) encoded_rows() i64 {
	return stream.encoded
}

// step emits the available rows. A regular step aligns work to whole attention
// blocks. A flush can emit smaller batches, and 30-second segments reset state.
pub fn (mut stream AudioStream) step() !AudioStreamBatch {
	if stream.projector.closed {
		return error('audio stream is closed')
	}
	if stream.drained {
		return AudioStreamBatch{ eof: true }
	}
	// Stage the state changes so a failed projection leaves the queued PCM retryable.
	mut state := Gemma4AudioState{
		conv_rows: stream.state.conv_rows.clone()
		layers:    stream.state.layers.clone()
	}
	mut segment := stream.seg_start
	mut frames := stream.frames
	mut rows := [][]f32{}
	samples := stream.pcm_start + stream.pcm.len
	for {
		length := int(math.min(samples - segment, i64(gemma4_audio_segment)))
		full := length == gemma4_audio_segment
		complete := full || stream.ending
		available := if complete {
			gemma4_audio_frames(length)
		} else {
			gemma4_audio_stream_frames(length)
		}
		mut count := available - frames
		if !complete {
			unit := if stream.flushing { gemma4_audio_frames_per_row } else { stream.step_size }
			count -= count % unit
		}
		if count > 0 {
			// Frame windows never read from the preceding 30-second segment.
			window := segment + i64(frames * gemma4_audio_hop - gemma4_audio_window / 2)
			first := math.max(segment, window)
			from := int(first - stream.pcm_start)
			end := int(segment + length - stream.pcm_start)
			rows << stream.encoder.encode_frames(stream.pcm[from..end], count, int(window - first),
				mut state, mut stream.projector.backend)!
			frames += count
		}
		if !full {
			break
		}
		segment += gemma4_audio_segment
		frames = 0
		state = stream.encoder.new_state()
	}
	stream.state = state
	stream.seg_start = segment
	stream.frames = frames
	keep := if stream.ending {
		samples
	} else {
		segment + math.max(0, frames * gemma4_audio_hop - gemma4_audio_window / 2)
	}
	if keep > stream.pcm_start {
		stream.pcm = stream.pcm[int(keep - stream.pcm_start)..].clone()
		stream.pcm_start = keep
	}
	begin := !stream.started && (rows.len > 0 || stream.ending)
	stream.started = stream.started || begin
	stream.drained = stream.ending
	stream.flushing = false
	stream.encoded += rows.len
	return AudioStreamBatch{
		audio:       AudioEmbedding{ rows: rows }
		begin_token: if begin { ?int(stream.delimiters.begin) } else { none }
		end_token:   if stream.ending { ?int(stream.delimiters.end) } else { none }
		begin_row:   if begin { stream.begin_row } else { []f32{} }
		end_row:     if stream.ending { stream.end_row } else { []f32{} }
	}
}

pub fn (mut stream AudioStream) close() {
	stream.projector.close()
	stream.pcm = []
	stream.state = Gemma4AudioState{}
}

// An unfinished segment can only emit frames with a complete right window.
fn gemma4_audio_stream_frames(samples int) int {
	return math.max(0, (samples - 1) / gemma4_audio_hop)
}
