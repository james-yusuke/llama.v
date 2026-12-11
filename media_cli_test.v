module main

import crypto.sha256
import encoding.binary
import engine
import json2
import math
import os
import rand

struct MediaScore {
	id    int
	logit f32
}

struct MediaFrame {
	next   int
	scores []MediaScore
}

struct MediaChunkReference {
	tokens         []int
	rows           int
	width          int
	embedding_file string
	sha256         string
}

struct MediaCase {
	name               string
	prompt             string
	context            int
	positions          int
	images             []string
	clips              []string
	media              []string
	video_fps          f32
	video_timestamp_ms i64
	audio              string
	chunks             []MediaChunkReference
	eog                []int
	vocabulary_size    int
	frames             []MediaFrame
	embedding          []f32
}

struct MediaReference {
	reference    string
	sha256       map[string]string
	cases        []MediaCase
	video_sha256 string
}

fn test_image_flags_require_their_pair() ! {
	for flags in [['--image', 'cat.png'], ['--mmproj', 'mmproj.gguf']] {
		if _ := parse_options(['-m', 'gemma3.gguf', ...flags]) {
			assert false, 'accepted an incomplete image configuration'
		}
	}
	opts := parse_options(['-m', 'gemma3.gguf', '--mmproj', 'mmproj.gguf', '--image', 'cat.png',
		'--image', 'truck.png'])!
	assert opts.media == [MediaFile{ kind: .image, path: 'cat.png' },
		MediaFile{ kind: .image, path: 'truck.png' }]
	image_embedding := parse_options(['-m', 'embeddinggemma-2.gguf', '--embedding', '--mmproj',
		'mmproj.gguf', '--image', 'cat.png'])!
	assert image_embedding.embedding && image_embedding.media == [
		MediaFile{ kind: .image, path: 'cat.png' },
	]
}

fn test_embedding_media_flags_preserve_order_and_fill_missing_markers() ! {
	opts := parse_options(['-m', 'embeddinggemma-2.gguf', '--audio', 'first.wav', '--mmproj',
		'mmproj.gguf', '--image', 'cat.png', '--embedding', '--audio', 'second.wav'])!
	assert opts.embedding
	assert opts.media == [
		MediaFile{ kind: .audio, path: 'first.wav' },
		MediaFile{ kind: .image, path: 'cat.png' },
		MediaFile{ kind: .audio, path: 'second.wav' },
	]
	assert prompt_with_media_markers('caption', opts.media.len) == '<__media__><__media__><__media__>caption'
	text := '<__media__> beside <__media__> and <__media__>'
	assert prompt_with_media_markers(text, opts.media.len) == text
}

fn test_audio_stream_flag_requires_audio_and_a_supported_model() ! {
	base := ['-m', 'embeddinggemma-2.gguf', '--mmproj', 'mmproj.gguf', '--audio-stream']
	if _ := parse_options([...base, '--embedding', '--image', 'cat.png']) {
		assert false, 'accepted streaming without audio'
	}
	streaming := parse_options([...base, '--audio', 'speech.wav'])!
	streaming.validate_media_model('gemma4')!
	if _ := streaming.validate_media_model('qwen3vl') {
		assert false, 'accepted streaming with a non-streaming model'
	}
	assert parse_options([...base, '--embedding', '--audio', 'speech.wav'])!.audio_stream
}

fn test_video_options_and_display_geometry() ! {
	opts := parse_options(['-m', 'e.gguf', '--embedding', '--mmproj', 'p.gguf', '--video', 'clip.mkv',
		'--audio', 'speech.wav', '--video-fps', '2.5', '--video-timestamp-interval-ms', '0',
		'--video-ffmpeg-bin-dir', 'tools'])!
	assert opts.media == [MediaFile{ kind: .video, path: 'clip.mkv' },
		MediaFile{ kind: .audio, path: 'speech.wav' }]
	assert opts.video_options == CliVideoOptions{ fps: 2.5, timestamp_interval_ms: 0, bin_dir: 'tools' }
	for args in [
		['-m', 'e.gguf', '--video', 'clip.mkv'],
		['-m', 'e.gguf', '--embedding', '--mmproj', 'p.gguf', '--video', 'clip.mkv', '--video-fps',
			'NaN'],
	] {
		if _ := parse_options(args) {
			assert false, 'accepted an invalid video configuration'
		}
	}
	video := parse_options(['-m', 'g.gguf', '--mmproj', 'p.gguf', '--video', 'clip.mkv'])!
	video.validate_media_model('gemma4')!
	if _ := video.validate_media_model('qwen3vl') {
		assert false, 'accepted video with a model without video support'
	}
	stream := VideoStream{
		width:               64
		height:              48
		sample_aspect_ratio: '3:2'
		r_frame_rate:        '24000/1001'
		side_data_list:      [VideoStreamSideData{ rotation: -90 }]
	}
	format := stream.frame_format(4)!
	assert format.width == 48 && format.height == 96
	assert format.filter == 'fps=4.000000,scale=48:96'
	native := stream.frame_format(0)!
	assert math.abs(native.fps - f32(24000.0 / 1001.0)) < 0.00001
	tie := stream.frame_format(0.0078125)!
	assert tie.filter == 'fps=0.007812,scale=48:96'
}

fn vision_pattern(width int, height int) engine.RgbImage {
	mut pixels := []u8{cap: width * height * 3}
	for y in 0 .. height {
		for x in 0 .. width {
			for channel in 0 .. 3 {
				pixels << u8((x * 23 + y * 41 + channel * 71) % 256)
			}
		}
	}
	return engine.RgbImage{ width: width, height: height, pixels: pixels }
}

struct MediaProjectionError {
	maximum   f32
	rms_ratio f32
}

fn compare_media_rows(reference_directory string, rows [][]f32, chunk MediaChunkReference) !MediaProjectionError {
	path := os.join_path(reference_directory, chunk.embedding_file)
	expected := os.read_bytes(path)!
	assert sha256.sum(expected).hex() == chunk.sha256
	assert rows.len == chunk.rows
	assert expected.len == chunk.rows * chunk.width * 4
	mut maximum := f32(0)
	mut squared_error := f64(0)
	mut squared_reference := f64(0)
	for i, row in rows {
		assert row.len == chunk.width
		for j, value in row {
			index := (i * chunk.width + j) * 4
			reference := math.f32_from_bits(binary.little_endian_u32_at(expected, index))
			error := f64(value) - reference
			maximum = math.max(maximum, f32(math.abs(error)))
			squared_error += error * error
			squared_reference += f64(reference) * reference
		}
	}
	return MediaProjectionError{
		maximum:   maximum
		rms_ratio: f32(math.sqrt(squared_error / math.max(squared_reference, 1e-30)))
	}
}

struct ImageReferenceConfig {
	model_directory string
	backend_name    string
	fixture         string
	model           string
	projector       string
	pattern_width   int
	pattern_height  int
	projection_tol  f32
	rms_ratio_tol   f32 = 1
	logit_tol       f32
	last_token_tie  f32
}

fn test_tinygemma3_image_inference_matches_pinned_reference() ! {
	check_image_reference(ImageReferenceConfig{
		model_directory: os.getenv('LLAMA_V_VISION_MODELS')
		backend_name:    os.getenv('LLAMA_V_VISION_BACKEND')
		fixture:         'vision.json'
		model:           'tinygemma3-Q8_0.gguf'
		projector:       'mmproj-tinygemma3.gguf'
		pattern_width:   19
		pattern_height:  13
		projection_tol:  0.03
		logit_tol:       0.15
	})!
}

fn test_qwen3vl_images_match_pinned_reference() ! {
	check_image_reference(ImageReferenceConfig{
		model_directory: os.getenv('LLAMA_V_QWEN3VL_MODELS')
		backend_name:    os.getenv('LLAMA_V_QWEN3VL_BACKEND')
		fixture:         'qwen3vl-vision.json'
		model:           'Qwen3VL-2B-Instruct-Q4_K_M.gguf'
		projector:       'mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf'
		pattern_width:   192
		pattern_height:  128
		projection_tol:  2.0
		rms_ratio_tol:   0.085
		logit_tol:       2.7
		last_token_tie:  0.5
	})!
}

fn test_embeddinggemma2_images_match_pinned_reference() ! {
	model_directory := os.getenv('LLAMA_V_EMBEDDING_GEMMA2_VISION_MODELS')
	if model_directory == '' {
		return
	}
	backend := engine.parse_backend(os.getenv_opt('LLAMA_V_EMBEDDING_GEMMA2_VISION_BACKEND') or { 'cpu' })!
	references := os.join_path(@VMODROOT, 'tests', 'reference')
	fixture := json2.decode[MediaReference](os.read_file(os.join_path(references,
		'embeddinggemma2-vision.json'))!)!
	assert fixture.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	for file, digest in fixture.sha256 {
		assert digest_media_file(os.join_path(model_directory, file))! == digest
	}
	mut model := engine.open_model(os.join_path(model_directory, 'embeddinggemma-2-Q8_0.gguf'),
		backend: backend
	)!
	defer { model.close() or { panic(err) } }
	mut projector := model.open_image_projector(os.join_path(model_directory,
		'mmproj-embeddinggemma-2-Q8_0.gguf'))!
	defer { projector.close() }
	mut images := map[string]engine.ImageEmbedding{}
	for spec in fixture.cases {
		mut project_error := f32(0)
		mut prepared_images := []engine.ImageEmbedding{cap: spec.images.len}
		for name in spec.images {
			if name !in images {
				image := if name == 'gemma4-pattern.ppm' {
					vision_pattern(53, 31)
				} else {
					load_cli_image(os.join_path(model_directory, name))!
				}
				images[name] = projector.encode(image)!
			}
			prepared_images << images[name]
		}
		mut image_index := 0
		mut reference_tokens := []int{}
		for chunk in spec.chunks {
			if chunk.rows == 0 {
				reference_tokens << chunk.tokens
			} else {
				difference := compare_media_rows(references, prepared_images[image_index].rows(), chunk)!
				project_error = math.max(project_error, difference.rms_ratio)
				image_index++
			}
		}
		prompt := model.prepare_image_prompt(spec.prompt, prepared_images, spec.context)!
		assert prompt.tokens() == reference_tokens
		assert prompt.position_count() == spec.positions && prompt.token_count() == spec.positions
		assert_media_eog(mut model, spec)
		if _ := model.prepare_image_prompt(spec.prompt, prepared_images, prompt.token_count() - 1) {
			assert false, 'accepted an image prompt beyond its position limit'
		}
		actual := model.embed_image_prompt(prompt)!
		assert actual.len == 1 && actual[0].len == 768 && spec.embedding.len == 768
		pooled_error := relative_embedding_error(actual[0], spec.embedding)
		eprintln('${spec.name} ${backend}: projection relative L2 ${project_error}, pooled relative L2 ${pooled_error}')
		assert project_error <= 0.10
		assert pooled_error <= 0.05
	}
}

fn relative_embedding_error(actual []f32, expected []f32) f64 {
	mut error_squared := f64(0)
	mut expected_squared := f64(0)
	for i, value in expected {
		delta := f64(actual[i]) - value
		error_squared += delta * delta
		expected_squared += f64(value) * value
	}
	return math.sqrt(error_squared / expected_squared)
}

struct AudioStreamStepReference {
	rows    int
	encoded i64
	flushed i64
}

struct AudioStreamCaseReference {
	name        string
	samples     int
	packet      int
	pause       int
	step_ms     int
	width       int
	begin       int
	end         int
	first_row   int
	rows_file   string
	rows_sha256 string
	steps       []AudioStreamStepReference
}

struct AudioStreamReference {
	reference string
	sha256    map[string]string
	cases     []AudioStreamCaseReference
}

fn test_embeddinggemma2_audio_stream_matches_pinned_reference() ! {
	model_directory := os.getenv('LLAMA_V_EMBEDDING_GEMMA2_AUDIO_STREAM_MODELS')
	if model_directory == '' {
		return
	}
	backend := engine.parse_backend(os.getenv_opt('LLAMA_V_EMBEDDING_GEMMA2_AUDIO_STREAM_BACKEND') or { 'cpu' })!
	check_audio_stream_reference(model_directory, backend, 'embeddinggemma2-audio-stream.json',
		'embeddinggemma-2-Q8_0.gguf', 'mmproj-embeddinggemma-2-Q8_0.gguf')!
}

fn test_gemma4_e2b_audio_stream_matches_pinned_reference() ! {
	model_directory := os.getenv('LLAMA_V_GEMMA4_MEDIA_MODELS')
	if model_directory == '' {
		return
	}
	backend := engine.parse_backend(os.getenv_opt('LLAMA_V_GEMMA4_MEDIA_BACKEND') or { 'cpu' })!
	check_audio_stream_reference(model_directory, backend, 'gemma4-e2b-audio-stream.json',
		'gemma-4-E2B-it-Q4_0.gguf', 'mmproj-gemma-4-E2B-it-Q8_0.gguf')!
}

fn check_audio_stream_reference(model_directory string, backend engine.Backend, reference_file string, model_file string, projector_file string) ! {
	references := os.join_path(@VMODROOT, 'tests', 'reference')
	fixture := json2.decode[AudioStreamReference](os.read_file(os.join_path(references, reference_file))!)!
	assert fixture.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	for name, hash in fixture.sha256 {
		assert digest_media_file(os.join_path(model_directory, name))! == hash
	}
	mut model := engine.open_model(os.join_path(model_directory, model_file), backend: backend)!
	defer { model.close() or { panic(err) } }
	pcm := load_cli_audio(os.join_path(model_directory, 'jfk.wav'))!
	projector_path := os.join_path(model_directory, projector_file)
	for spec in fixture.cases {
		mut stream := model.open_audio_stream(projector_path, step_ms: spec.step_ms)!
		check_audio_stream(mut stream, spec, pcm, references, backend) or {
			stream.close()
			return err
		}
		stream.close()
	}
}

fn check_audio_stream(mut stream engine.AudioStream, spec AudioStreamCaseReference, pcm []f32, references string, backend engine.Backend) ! {
	if _ := stream.push([f32(math.inf(1))]) {
		assert false, 'accepted non-finite PCM'
	}
	mut selected := [][]f32{}
	mut flushed := i64(0)
	mut seen := 0
	mut begin_count := 0
	mut end_count := 0
	for i, expected in spec.steps {
		last_push := spec.steps.len - 2
		if i < last_push {
			start := i * spec.packet
			length := math.min(spec.packet, spec.samples - start)
			part := []f32{len: length, init: pcm[(start + index) % pcm.len]}
			stream.push(part)!
			if i == spec.pause {
				flushed = stream.flush(false)!
			}
		} else if i == last_push {
			flushed = stream.flush(true)!
			if _ := stream.push([f32(0)]) {
				assert false, 'accepted input after the final flush'
			}
			if _ := stream.flush(false) {
				assert false, 'reopened a finished audio stream'
			}
		}
		output := stream.step()!
		assert output.eof == (expected.rows == -1)
		assert output.row_count() == math.max(0, expected.rows)
		assert stream.encoded_rows() == expected.encoded
		assert flushed == expected.flushed
		if token := output.begin_token {
			assert token == spec.begin && seen == 0
			begin_count++
		}
		if token := output.end_token {
			assert token == spec.end && i == last_push
			end_count++
		}
		if seen + output.row_count() > spec.first_row {
			rows := output.rows()
			selected << rows[math.max(0, spec.first_row - seen)..]
		}
		seen += output.row_count()
	}
	assert begin_count == 1 && end_count == 1
	eof := stream.step()!
	assert eof.eof
	assert selected.len == seen - spec.first_row
	difference := compare_media_rows(references, selected, MediaChunkReference{
		rows:           selected.len
		width:          spec.width
		embedding_file: spec.rows_file
		sha256:         spec.rows_sha256
	})!
	eprintln('stream ${spec.name} ${backend}: relative L2 ${difference.rms_ratio}')
	assert difference.rms_ratio <= if spec.samples == 0 { f32(0) } else { f32(0.10) }
}

fn test_embeddinggemma2_audio_matches_pinned_reference() ! {
	model_directory := os.getenv('LLAMA_V_EMBEDDING_GEMMA2_AUDIO_MODELS')
	if model_directory == '' {
		return
	}
	backend := engine.parse_backend(os.getenv_opt('LLAMA_V_EMBEDDING_GEMMA2_AUDIO_BACKEND') or { 'cpu' })!
	references := os.join_path(@VMODROOT, 'tests', 'reference')
	fixture := json2.decode[MediaReference](os.read_file(os.join_path(references,
		'embeddinggemma2-audio.json'))!)!
	assert fixture.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	for file, digest in fixture.sha256 {
		assert digest_media_file(os.join_path(model_directory, file))! == digest
	}
	mut model := engine.open_model(os.join_path(model_directory, 'embeddinggemma-2-Q8_0.gguf'),
		backend: backend
	)!
	defer { model.close() or { panic(err) } }
	mut projector := model.open_audio_projector(os.join_path(model_directory,
		'mmproj-embeddinggemma-2-Q8_0.gguf'))!
	defer { projector.close() }
	mut clips := map[string]engine.AudioEmbedding{}
	for spec in fixture.cases {
		mut project_error := f32(0)
		mut prepared := []engine.AudioEmbedding{cap: spec.clips.len}
		for name in spec.clips {
			if name !in clips {
				pcm := if name == 'gemma4-pattern.wav' {
					[]f32{len: 11921, init: f32((index * 293) % 16001 - 8000 + (index * 859) % 12001 - 6000) / 32768}
				} else {
					load_cli_audio(os.join_path(model_directory, name))!
				}
				clips[name] = projector.encode(pcm, spec.context)!
			}
			prepared << clips[name]
		}
		mut input := 0
		mut expected_tokens := []int{}
		for chunk in spec.chunks {
			if chunk.rows == 0 {
				expected_tokens << chunk.tokens
			} else {
				difference := compare_media_rows(references, prepared[input].rows(), chunk)!
				project_error = math.max(project_error, difference.rms_ratio)
				input++
			}
		}
		prompt := model.prepare_audio_prompt(spec.prompt, prepared, spec.context)!
		assert prompt.tokens() == expected_tokens
		assert prompt.token_count() == spec.positions
		assert_media_eog(mut model, spec)
		if _ := model.prepare_audio_prompt(spec.prompt, prepared, prompt.token_count() - 1) {
			assert false, 'accepted an audio prompt beyond its context limit'
		}
		actual := model.embed_audio_prompt(prompt)!
		assert actual.len == 1 && actual[0].len == 768 && spec.embedding.len == 768
		pooled_error := relative_embedding_error(actual[0], spec.embedding)
		eprintln('${spec.name} ${backend}: projection relative L2 ${project_error}, pooled relative L2 ${pooled_error}')
		assert project_error <= 0.10
		assert pooled_error <= 0.06
	}
}

fn test_embeddinggemma2_mixed_media_matches_pinned_reference() ! {
	model_directory := os.getenv('LLAMA_V_EMBEDDING_GEMMA2_MIXED_MODELS')
	if model_directory == '' {
		return
	}
	backend := engine.parse_backend(os.getenv_opt('LLAMA_V_EMBEDDING_GEMMA2_MIXED_BACKEND') or { 'cpu' })!
	references := os.join_path(@VMODROOT, 'tests', 'reference')
	fixture := json2.decode[MediaReference](os.read_file(os.join_path(references,
		'embeddinggemma2-mixed.json'))!)!
	assert fixture.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	for file, digest in fixture.sha256 {
		assert digest_media_file(os.join_path(model_directory, file))! == digest
	}
	mut model := engine.open_model(os.join_path(model_directory, 'embeddinggemma-2-Q8_0.gguf'),
		backend: backend
	)!
	defer { model.close() or { panic(err) } }
	projector := os.join_path(model_directory, 'mmproj-embeddinggemma-2-Q8_0.gguf')
	first := fixture.cases[0]
	files := first.media.map(MediaFile{
		kind: if it.ends_with('.png') { .image } else { .audio }
		path: os.join_path(model_directory, it)
	})
	projected := project_cli_media(mut model, projector, files, first.context, CliVideoOptions{})!
	assert projected.len == 2 && projected[0] is engine.ImageEmbedding
	assert projected[1] is engine.AudioEmbedding
	if _ := prepare_cli_embedding_prompt(mut model, engine.media_marker, projector, files,
		first.context, CliVideoOptions{}) {
		assert false, 'accepted a mixed prompt with a missing marker'
	}
	mut inputs := map[string]engine.MediaInput{}
	for i, name in first.media {
		inputs[name] = projected[i]
	}
	for spec in fixture.cases {
		mut ordered := []engine.MediaInput{cap: spec.media.len}
		for name in spec.media {
			ordered << (inputs[name] or { return error('missing projected fixture ${name}') })
		}
		mut input := 0
		mut expected_tokens := []int{}
		mut projection_error := f32(0)
		for chunk in spec.chunks {
			if chunk.rows == 0 {
				expected_tokens << chunk.tokens
			} else {
				media := ordered[input]
				rows := match media {
					engine.ImageEmbedding { media.rows() }
					engine.AudioEmbedding { media.rows() }
					engine.VideoEmbedding { return error('unexpected video in mixed fixture') }
				}
				diff := compare_media_rows(references, rows, chunk)!
				projection_error = math.max(projection_error, diff.rms_ratio)
				input++
			}
		}
		assert input == spec.media.len
		prompt := model.prepare_media_prompt(spec.prompt, ordered, spec.context)!
		assert prompt.tokens() == expected_tokens
		assert prompt.token_count() == spec.positions && prompt.position_count() == spec.positions
		assert_media_eog(mut model, spec)
		if _ := model.prepare_media_prompt(spec.prompt, ordered, prompt.token_count() - 1) {
			assert false, 'accepted a mixed prompt beyond its context limit'
		}
		actual := model.embed_media_prompt(prompt)!
		assert actual.len == 1 && actual[0].len == 768 && spec.embedding.len == 768
		pooled_error := relative_embedding_error(actual[0], spec.embedding)
		eprintln('${spec.name} ${backend}: projection relative L2 ${projection_error}, pooled relative L2 ${pooled_error}')
		assert projection_error <= 0.10
		assert pooled_error <= 0.06
	}
}

fn video_test_data() []u8 {
	mut data := 'YUV4MPEG2 W64 H48 F4:1 Ip A1:1 C444\n'.bytes()
	for frame in 0 .. 4 {
		data << 'FRAME\n'.bytes()
		for plane in 0 .. 3 {
			for y in 0 .. 48 {
				for x in 0 .. 64 {
					data << u8((x * 3 + y * 5 + frame * 37 + plane * 43) % 196 + 30)
				}
			}
		}
	}
	return data
}

fn test_gemma4_e2b_multimodal_matches_pinned_reference() ! {
	model_dir := os.getenv('LLAMA_V_GEMMA4_MEDIA_MODELS')
	if model_dir == '' {
		return
	}
	backend := engine.parse_backend(os.getenv_opt('LLAMA_V_GEMMA4_MEDIA_BACKEND') or { 'cpu' })!
	references := os.join_path(@VMODROOT, 'tests', 'reference')
	fixture := json2.decode[MediaReference](os.read_file(os.join_path(references,
		'gemma4-e2b-media.json'))!)!
	assert fixture.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	for name, hash in fixture.sha256 {
		assert digest_media_file(os.join_path(model_dir, name))! == hash
	}
	work := os.join_path(os.temp_dir(), 'llama-v-gemma4-${rand.uuid_v4()}')
	os.mkdir(work)!
	defer { os.rmdir_all(work) or {} }
	pcm := load_cli_audio(os.join_path(model_dir, 'jfk.wav'))!
	speech := os.join_path(work, 'gemma4-speech.wav')
	write_pcm16_fixture(speech, pcm[..32001])!
	video := os.join_path(work, 'gemma4-pattern.y4m')
	video_data := video_test_data()
	assert sha256.sum(video_data).hex() == fixture.video_sha256
	os.write_file_array(video, video_data)!
	files := {
		'91_cat.png':         MediaFile{ kind: .image, path: os.join_path(model_dir, '91_cat.png') }
		'gemma4-speech.wav':  MediaFile{ kind: .audio, path: speech }
		'gemma4-pattern.y4m': MediaFile{ kind: .video, path: video }
	}
	mut model := engine.open_model(os.join_path(model_dir, 'gemma-4-E2B-it-Q4_0.gguf'),
		backend: backend
	)!
	defer { model.close() or { panic(err) } }
	mmproj := os.join_path(model_dir, 'mmproj-gemma-4-E2B-it-Q8_0.gguf')
	for spec in fixture.cases {
		mut ordered := []MediaFile{cap: spec.media.len}
		for name in spec.media {
			ordered << (files[name] or { return error('unknown reference input ${name}') })
		}
		projected := project_cli_media(mut model, mmproj, ordered, spec.context, CliVideoOptions{})!
		check_gemma4_media_case(mut model, projected, spec, references, backend)!
	}
}

fn write_pcm16_fixture(path string, samples []f32) ! {
	mut data := []u8{len: 44 + samples.len * 2}
	copy(mut data[..4], 'RIFF'.bytes())
	copy(mut data[8..16], 'WAVEfmt '.bytes())
	copy(mut data[36..40], 'data'.bytes())
	binary.little_endian_put_u32_at(mut data, u32(data.len - 8), 4)
	binary.little_endian_put_u32_at(mut data, 16, 16)
	binary.little_endian_put_u32_at(mut data, 0x00010001, 20)
	binary.little_endian_put_u32_at(mut data, 16000, 24)
	binary.little_endian_put_u32_at(mut data, 32000, 28)
	binary.little_endian_put_u32_at(mut data, 0x00100002, 32)
	binary.little_endian_put_u32_at(mut data, u32(samples.len * 2), 40)
	for i, sample in samples {
		value := u16(i16(sample * 32768))
		data[44 + i * 2] = u8(value)
		data[45 + i * 2] = u8(value >> 8)
	}
	os.write_file_array(path, data)!
}

fn check_gemma4_media_case(mut model engine.Model, inputs []engine.MediaInput, spec MediaCase, references string, backend engine.Backend) ! {
	mut rows := [][][]f32{}
	for input in inputs {
		match input {
			engine.ImageEmbedding { rows << input.rows() }
			engine.AudioEmbedding { rows << input.rows() }
			engine.VideoEmbedding {
				for frame in 0 .. input.frame_count() {
					rows << input.frame_rows(frame)!
				}
			}
		}
	}
	mut text_tokens := []int{}
	mut current := 0
	mut projection_error := f32(0)
	for chunk in spec.chunks {
		if chunk.rows == 0 {
			text_tokens << chunk.tokens
		} else {
			assert current < rows.len
			difference := compare_media_rows(references, rows[current], chunk)!
			projection_error = math.max(projection_error, difference.rms_ratio)
			current++
		}
	}
	assert current == rows.len
	prompt := model.prepare_media_prompt(spec.prompt, inputs, spec.context)!
	assert prompt.tokens() == text_tokens
	assert prompt.token_count() == spec.positions && prompt.position_count() == spec.positions
	assert_media_eog(mut model, spec)
	if _ := model.prepare_media_prompt(spec.prompt, inputs, spec.positions - 1) {
		assert false, 'accepted media beyond the context limit'
	}
	mut context := model.new_context(spec.context)!
	defer { context.close() }
	mut logits := context.decode_media_prompt(prompt, [])!
	if backend == .cpu && spec.name == 'mixed' {
		assert_media_snapshot(mut model, mut context, spec.context, spec.frames[0].next)!
	}
	logit_error, matches := compare_media_logits(mut context, mut logits, spec.frames)!
	eprintln('Gemma 4 ${spec.name} ${backend}: projection relative L2 ${projection_error}, max logit error ${logit_error}, ${matches}/${spec.frames.len} greedy IDs')
	assert projection_error < 0.08
	assert logit_error < 1.25
	assert matches == spec.frames.len
}

fn test_embeddinggemma2_video_matches_pinned_reference() ! {
	model_directory := os.getenv('LLAMA_V_EMBEDDING_GEMMA2_VIDEO_MODELS')
	if model_directory == '' {
		return
	}
	backend := engine.parse_backend(os.getenv_opt('LLAMA_V_EMBEDDING_GEMMA2_VIDEO_BACKEND') or { 'cpu' })!
	references := os.join_path(@VMODROOT, 'tests', 'reference')
	fixture := json2.decode[MediaReference](os.read_file(os.join_path(references,
		'embeddinggemma2-video.json'))!)!
	assert fixture.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	for file, digest in fixture.sha256 {
		assert digest_media_file(os.join_path(model_directory, file))! == digest
	}
	data := video_test_data()
	assert sha256.sum(data).hex() == fixture.video_sha256
	path := os.join_path(os.temp_dir(), 'llama-v-test-${rand.uuid_v4()}.y4m')
	os.write_file_array(path, data)!
	defer { os.rm(path) or {} }
	mut model := engine.open_model(os.join_path(model_directory, 'embeddinggemma-2-Q8_0.gguf'),
		backend: backend
	)!
	defer { model.close() or { panic(err) } }
	mmproj := os.join_path(model_directory, 'mmproj-embeddinggemma-2-Q8_0.gguf')
	files := [MediaFile{ kind: .video, path: path }]
	if _ := project_cli_media(mut model, mmproj, files, 100, CliVideoOptions{}) {
		assert false, 'accepted a video with too many sampled frames'
	}
	for spec in fixture.cases {
		projected := project_cli_media(mut model, mmproj, files, spec.context,
			CliVideoOptions{ fps: spec.video_fps, timestamp_interval_ms: spec.video_timestamp_ms })!
		assert projected.len == 1
		input := projected[0]
		if input !is engine.VideoEmbedding {
			return error('expected projected video frames')
		}
		mut index := 0
		mut expected_tokens := []int{}
		mut projection_error := f32(0)
		for chunk in spec.chunks {
			if chunk.rows == 0 {
				expected_tokens << chunk.tokens
			} else {
				diff := compare_media_rows(references, input.frame_rows(index)!, chunk)!
				projection_error = math.max(projection_error, diff.rms_ratio)
				index++
			}
		}
		assert index == input.frame_count()
		prompt := model.prepare_media_prompt(spec.prompt, projected, spec.context)!
		assert prompt.tokens() == expected_tokens
		assert prompt.token_count() == spec.positions && prompt.position_count() == spec.positions
		assert_media_eog(mut model, spec)
		if _ := model.prepare_media_prompt(spec.prompt, projected, prompt.token_count() - 1) {
			assert false, 'accepted a video prompt beyond its context limit'
		}
		actual := model.embed_media_prompt(prompt)!
		assert actual.len == 1 && actual[0].len == 768 && spec.embedding.len == 768
		pooled_error := relative_embedding_error(actual[0], spec.embedding)
		eprintln('${spec.name} ${backend}: projection relative L2 ${projection_error}, pooled relative L2 ${pooled_error}')
		assert projection_error <= 0.10
		assert pooled_error <= 0.06
	}
}

fn check_image_reference(config ImageReferenceConfig) ! {
	model_directory := config.model_directory
	if model_directory == '' {
		return
	}
	reference_directory := os.join_path(@VMODROOT, 'tests', 'reference')
	fixture := json2.decode[MediaReference](os.read_file(os.join_path(reference_directory,
		config.fixture))!)!
	assert fixture.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	for file, digest in fixture.sha256 {
		assert digest_media_file(os.join_path(model_directory, file))! == digest
	}
	backend_name := config.backend_name
	backend := if backend_name == '' {
		engine.Backend.cpu
	} else {
		engine.parse_backend(backend_name)!
	}
	mut model := engine.open_model(os.join_path(model_directory, config.model),
		backend: backend
	)!
	defer { model.close() or { panic(err) } }
	mut vision := model.open_image_projector(os.join_path(model_directory, config.projector))!
	defer { vision.close() }
	for spec in fixture.cases {
		mut embeddings := []engine.ImageEmbedding{}
		for name in spec.images {
			image := if name == 'pattern.ppm' {
				vision_pattern(config.pattern_width, config.pattern_height)
			} else {
				load_cli_image(os.join_path(model_directory, name))!
			}
			embeddings << vision.encode(image)!
		}
		mut image_index := 0
		mut reference_tokens := []int{}
		mut embedding_error := f32(0)
		mut rms_ratio := f32(0)
		mut projected_rows := 0
		for chunk in spec.chunks {
			if chunk.rows > 0 {
				difference := compare_media_rows(reference_directory, embeddings[image_index].rows(),
					chunk)!
				embedding_error = math.max(embedding_error, difference.maximum)
				rms_ratio = math.max(rms_ratio, difference.rms_ratio)
				projected_rows += chunk.rows
				image_index++
			} else {
				reference_tokens << chunk.tokens
			}
		}
		prepared := model.prepare_image_prompt(spec.prompt, embeddings, spec.context)!
		assert prepared.tokens() == reference_tokens
		assert prepared.token_count() == reference_tokens.len + projected_rows
		assert prepared.position_count() == spec.positions
		if _ := model.prepare_image_prompt(spec.prompt, embeddings, prepared.token_count() - 1) {
			assert false, 'accepted an image prompt exceeding the KV capacity'
		}
		assert_media_eog(mut model, spec)
		mut context := model.new_context(spec.context)!
		defer { context.close() }
		mut logits := context.decode_image_prompt(prepared, [])!
		if backend == .cpu {
			assert_media_snapshot(mut model, mut context, spec.context, spec.frames[0].next)!
		}
		tie_margin := if spec.images.len > 1 { config.last_token_tie } else { f32(0) }
		logit_error, matches := compare_media_logits(mut context, mut logits, spec.frames,
			last_token_tie: tie_margin
		)!
		eprintln('${config.fixture} ${spec.name}: projection error ${embedding_error}, relative RMS ${rms_ratio}, logit error ${logit_error}, ${matches}/${spec.frames.len} greedy IDs')
		assert embedding_error < config.projection_tol
		assert rms_ratio < config.rms_ratio_tol
		assert logit_error < config.logit_tol
		assert matches + int(tie_margin > 0) >= spec.frames.len
	}
}

fn assert_media_eog(mut model engine.Model, spec MediaCase) {
	mut expected_eog := []int{}
	for id in 0 .. spec.vocabulary_size {
		if model.is_end(id) {
			expected_eog << id
		}
	}
	assert expected_eog == spec.eog
}

@[params]
struct MediaLogitComparison {
	last_token_tie f32
}

fn compare_media_logits(mut context engine.Context, mut logits []f32, frames []MediaFrame, options MediaLogitComparison) !(f32, int) {
	mut logit_error := f32(0)
	mut matches := 0
	for i, frame in frames {
		next := engine.sample(mut logits, 0)!
		if next != frame.next {
			eprintln('step ${i + 1}: expected ${frame.next} (${logits[frame.next]}), got ${next} (${logits[next]})')
			if options.last_token_tie > 0 {
				assert i + 1 == frames.len
				assert next == frame.scores[1].id
				assert frame.scores[0].logit - frame.scores[1].logit < options.last_token_tie
				assert logits[next] - logits[frame.next] < options.last_token_tie
			}
		}
		matches += int(next == frame.next)
		for score in frame.scores {
			logit_error = math.max(logit_error, f32(math.abs(logits[score.id] - score.logit)))
		}
		if i + 1 < frames.len {
			logits = context.decode([frame.next])!
		}
	}
	return logit_error, matches
}

fn assert_media_snapshot(mut model engine.Model, mut context engine.Context, capacity int, next int) ! {
	snapshot := context.save_state()!
	mut restored := model.new_context(capacity)!
	defer { restored.close() }
	restored.restore_state(snapshot)!
	assert restored.logits()! == context.logits()!
	resumed := restored.decode([next])!
	uninterrupted := context.decode([next])!
	assert resumed == uninterrupted
	context.restore_state(snapshot)!
}

fn test_audio_flags_and_default_prompt() ! {
	if _ := parse_options(['-m', 'qwen3-asr.gguf', '--audio', 'speech.wav']) {
		assert false, 'accepted audio without a projector'
	}
	mixed := parse_options(['-m', 'g.gguf', '--mmproj', 'p.gguf', '--audio', 'speech.wav', '--image',
		'cat.png'])!
	mixed.validate_media_model('gemma4')!
	if _ := mixed.validate_media_model('qwen3vl') {
		assert false, 'accepted mixed media with a single-modality model'
	}
	assert gemma4_media_prompt_text('Before <__media__> after', 1) == '<|turn>user\nBefore <__media__> after<turn|>\n<|turn>model\n<|channel>thought\n<channel|>'
	assert gemma4_media_prompt_text('<|turn>user\n<__media__>', 1) == '<|turn>user\n<__media__>'
	opts := parse_options(['-m', 'qwen3-asr.gguf', '--mmproj', 'mmproj.gguf', '--audio', 'first.wav',
		'--audio', 'second.wav'])!
	assert opts.media == [MediaFile{ kind: .audio, path: 'first.wav' },
		MediaFile{ kind: .audio, path: 'second.wav' }]
	embedding := parse_options(['-m', 'embeddinggemma-2.gguf', '--embedding', '--mmproj', 'mmproj.gguf',
		'--audio', 'speech.wav'])!
	assert embedding.embedding && embedding.media == [
		MediaFile{ kind: .audio, path: 'speech.wav' },
	]
	assert audio_prompt_text('', 1) == '<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<__media__><|im_end|>\n<|im_start|>assistant\n'
	assert audio_prompt_text('Speaker names', 2).contains('<|im_start|>system\nSpeaker names<|im_end|>')
	assert audio_prompt_text('<__media__> custom', 1) == '<__media__> custom'
}

fn digest_media_file(path string) !string {
	mut file := os.open(path)!
	defer { file.close() }
	mut buffer := []u8{len: 1024 * 1024}
	mut digest := sha256.new()
	for {
		count := file.read(mut buffer) or {
			if err is os.Eof {
				break
			}
			return err
		}
		digest.write(buffer[..count])!
	}
	return digest.sum([]u8{}).hex()
}

fn test_qwen3_asr_audio_matches_pinned_reference() ! {
	model_directory := os.getenv('LLAMA_V_ASR_MODELS')
	if model_directory != '' {
		check_asr_reference(model_directory, 'audio.json', false)!
	}
}

fn test_qwen3_asr_resampled_audio_matches_pinned_reference() ! {
	model_directory := os.getenv('LLAMA_V_ASR_RESAMPLED_MODELS')
	if model_directory != '' {
		check_asr_reference(model_directory, 'audio-resampled.json', false)!
	}
}

fn test_qwen3_asr_flac_matches_pinned_reference() ! {
	model_directory := os.getenv('LLAMA_V_ASR_FLAC_MODELS')
	if model_directory != '' {
		check_asr_reference(model_directory, 'audio-resampled.json', true)!
	}
}

fn test_qwen3_asr_adpcm_matches_pinned_reference() ! {
	model_directory := os.getenv('LLAMA_V_ASR_ADPCM_MODELS')
	if model_directory != '' {
		check_asr_reference(model_directory, 'audio-adpcm.json', false)!
	}
}

fn test_qwen3_asr_mp3_matches_pinned_reference() ! {
	model_directory := os.getenv('LLAMA_V_ASR_MP3_MODELS')
	if model_directory != '' {
		check_asr_reference(model_directory, 'audio-mp3.json', false)!
	}
}

fn test_qwen3_asr_mpeg_layers_one_and_two_match_pinned_reference() ! {
	model_directory := os.getenv('LLAMA_V_ASR_MPEG_MODELS')
	if model_directory != '' {
		check_asr_reference(model_directory, 'audio-mpeg.json', false)!
	}
}

fn check_asr_reference(model_directory string, fixture_name string, flac bool) ! {
	reference_directory := os.join_path(@VMODROOT, 'tests', 'reference')
	fixture := json2.decode[MediaReference](os.read_file(os.join_path(reference_directory,
		fixture_name))!)!
	assert fixture.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	for file, digest in fixture.sha256 {
		assert digest_media_file(os.join_path(model_directory, file))! == digest
	}
	backend_name := os.getenv('LLAMA_V_ASR_BACKEND')
	backend := if backend_name == '' {
		engine.Backend.cpu
	} else {
		engine.parse_backend(backend_name)!
	}
	mut model := engine.open_model(os.join_path(model_directory, 'Qwen3-ASR-0.6B-Q8_0.gguf'),
		backend: backend
	)!
	defer { model.close() or { panic(err) } }
	for spec in fixture.cases {
		check_asr_clip(mut model, model_directory, reference_directory, spec, backend, flac)!
	}
}

fn check_asr_clip(mut model engine.Model, model_directory string, reference_directory string, spec MediaCase, backend engine.Backend, flac bool) ! {
	assert spec.prompt == audio_prompt_text('', 1)
	audio_path := os.join_path(model_directory, spec.audio)
	pcm := if flac {
		decoded := load_cli_audio(audio_path.all_before_last('.') + '.flac')!
		assert decoded == load_cli_audio(audio_path)!
		decoded
	} else {
		load_cli_audio(audio_path)!
	}
	mut projector := model.open_audio_projector(os.join_path(model_directory, 'mmproj-Qwen3-ASR-0.6B-Q8_0.gguf'))!
	defer { projector.close() }
	mut projected_rows := 0
	for chunk in spec.chunks {
		projected_rows += chunk.rows
	}
	assert projected_rows > 0
	if _ := projector.encode(pcm, projected_rows - 1) {
		assert false, 'accepted an insufficient context budget'
	}
	audio := projector.encode(pcm, spec.context)!
	projector.close()
	rows := audio.rows()
	mut reference_tokens := []int{}
	mut offset := 0
	mut embedding_error := f32(0)
	for chunk in spec.chunks {
		if chunk.rows > 0 {
			end := offset + chunk.rows
			difference := compare_media_rows(reference_directory, rows[offset..end], chunk)!
			embedding_error = math.max(embedding_error, difference.maximum)
			offset = end
		} else {
			reference_tokens << chunk.tokens
		}
	}
	assert offset == audio.row_count()
	if _ := model.prepare_audio_prompt(spec.prompt, [audio], spec.positions - 1) {
		assert false, 'accepted an audio prompt larger than its context'
	}
	prepared := model.prepare_audio_prompt(spec.prompt, [audio], spec.context)!
	assert prepared.tokens() == reference_tokens
	assert prepared.token_count() == spec.positions
	two_clips := model.prepare_audio_prompt(audio_prompt_text('', 2), [audio, audio],
		2 * spec.context)!
	assert two_clips.token_count() == prepared.token_count() + audio.row_count() + 2
	assert_media_eog(mut model, spec)

	mut context := model.new_context(spec.context)!
	defer { context.close() }
	mut logits := context.decode_audio_prompt(prepared, [])!
	if backend == .cpu {
		assert_media_snapshot(mut model, mut context, spec.context, spec.frames[0].next)!
	}
	logit_error, matches := compare_media_logits(mut context, mut logits, spec.frames)!
	eprintln('${spec.name}: projection error ${embedding_error}, logit error ${logit_error}, ${matches}/${spec.frames.len} greedy IDs')
	// The 48 kHz case has a larger sampled-logit difference on Apple M4 OpenCL.
	logit_limit := if backend == .opencl && spec.name == 'jfk-48k' {
		f32(1.6)
	} else {
		f32(1.1)
	}
	// Pinned PCM replay alone reaches 0.06834 for the stereo MP3 fixture.
	projection_limit := if spec.name == 'jfk-48k-mp3' { f32(0.075) } else { f32(0.04) }
	assert embedding_error < projection_limit
	assert logit_error < logit_limit
	assert matches == spec.frames.len
	mut transcript := ''
	for frame in spec.frames {
		if model.is_end(frame.next) {
			break
		}
		transcript += model.token_piece(frame.next)
	}
	assert transcript == 'language English<asr_text>And so, my fellow Americans, ask not what your country can do for you; ask what you can do for your country.'
	ended := model.is_end(spec.frames.last().next)
	assert ended
}
