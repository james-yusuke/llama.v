module main

import engine
import json2
import math
import os
import rand
import strconv

struct CliVideoOptions {
mut:
	fps                   f32 = 4
	timestamp_interval_ms i64 = 5000
	bin_dir               string
}

struct VideoProbe {
	streams []VideoStream
}

struct VideoStream {
	width               int
	height              int
	sample_aspect_ratio string
	r_frame_rate        string
	side_data_list      []VideoStreamSideData
}

struct VideoStreamSideData {
	rotation int
}

struct VideoFrameFormat {
	width  int
	height int
	fps    f32
	filter string
}

fn video_tool_path(executable string, bin_dir string) !string {
	path := if bin_dir == '' { executable } else { os.join_path(os.real_path(bin_dir), executable) }
	return os.find_abs_path_of_executable(path) or {
		return error('video input requires ${executable}. Install FFmpeg or set --video-ffmpeg-bin-dir')
	}
}

fn run_video_tool(executable string, args []string) !string {
	result := os.exec([executable, ...args])
	if result.exit_code != 0 {
		details := result.output[..math.min(result.output.len, 16 * 1024)].trim_space()
		return error('${os.file_name(executable)} exited with code ${result.exit_code}: ${details}')
	}
	if result.output.len > 128 * 1024 {
		return error('video tool output exceeds the metadata budget')
	}
	return result.output
}

fn video_ratio(text string, separator string) f64 {
	parts := text.split(separator)
	if parts.len != 2 {
		return 0
	}
	numerator := strconv.atof64(parts[0]) or { return 0 }
	denominator := strconv.atof64(parts[1]) or { return 0 }
	return if denominator > 0 { numerator / denominator } else { 0 }
}

fn (stream VideoStream) frame_format(requested_fps f32) !VideoFrameFormat {
	if stream.width < 1 || stream.height < 1 || u64(stream.width) * u64(stream.height) > 32 * 1024 * 1024 {
		return error('video dimensions are empty or exceed the RGB pixel budget')
	}
	source_fps := f32(video_ratio(stream.r_frame_rate, '/'))
	fps := if requested_fps > 0 { requested_fps } else { source_fps }
	if source_fps <= 0 || math.is_nan(source_fps) || math.is_inf(source_fps, 0)
		|| fps <= 0 || math.is_nan(fps) || math.is_inf(fps, 0) {
		return error('video has an invalid frame rate')
	}
	ratio := video_ratio(stream.sample_aspect_ratio, ':')
	mut width := if ratio >= 0.1 && ratio <= 10 {
		int(math.round_to_even(f64(stream.width) * ratio))
	} else {
		stream.width
	}
	mut height := stream.height
	scale := width != stream.width
	if stream.side_data_list.any(math.abs(it.rotation % 180) == 90) {
		width, height = height, width
	}
	if width < 1 || height < 1 || u64(width) * u64(height) > 32 * 1024 * 1024 {
		return error('displayed video dimensions exceed the RGB pixel budget')
	}
	filter_rate := math.round_to_even(f64(fps) * 1000000) / 1000000
	mut filter := 'fps=${filter_rate:.6f}'
	if scale {
		filter += ',scale=${width}:${height}'
	}
	return VideoFrameFormat{ width: width, height: height, fps: fps, filter: filter }
}

fn project_cli_video(mut projector engine.VisionProjector, filename string, context int, options CliVideoOptions) !engine.VideoEmbedding {
	if !os.is_file(filename) {
		return error('video input must be a local file: ${filename}')
	}
	path := os.real_path(filename)
	ffprobe := video_tool_path('ffprobe', options.bin_dir)!
	ffmpeg := video_tool_path('ffmpeg', options.bin_dir)!
	metadata := run_video_tool(ffprobe, ['-v', 'error', '-protocol_whitelist', 'file', '-select_streams',
		'v:0', '-show_entries',
		'stream=width,height,sample_aspect_ratio,r_frame_rate:stream_side_data=rotation', '-of',
		'json', '-i', path])!
	probe := json2.decode[VideoProbe](metadata)!
	if probe.streams.len == 0 {
		return error('video input has no video stream')
	}
	format := probe.streams[0].frame_format(options.fps)!
	rows := projector.video_frame_token_count(format.width, format.height)!
	max_frames := context / (rows + 2)
	if max_frames <= 0 {
		return error('a video frame exceeds the remaining context positions')
	}
	scratch := os.join_path(os.temp_dir(), 'llama-v-video-${rand.uuid_v4()}')
	os.mkdir(scratch, mode: 0o700)!
	raw := os.join_path(scratch, 'frames.rgb')
	defer {
		os.rm(raw) or {}
		os.rmdir(scratch) or {}
	}
	// Use a bounded file for binary RGB output on all platforms.
	run_video_tool(ffmpeg, ['-nostdin', '-v', 'error', '-protocol_whitelist', 'file', '-i', path,
		'-map', '0:v:0', '-vf', format.filter, '-frames:v', '${max_frames + 1}', '-f', 'rawvideo',
		'-pix_fmt', 'rgb24', raw])!
	frame_bytes := format.width * format.height * 3
	raw_bytes := os.file_size(raw)
	if raw_bytes % u64(frame_bytes) != 0 || raw_bytes == 0 {
		return error('FFmpeg produced no complete video frames')
	}
	count := raw_bytes / u64(frame_bytes)
	if count > u64(max_frames) {
		return error('sampled video exceeds remaining context positions')
	}
	mut file := os.open(raw)!
	defer { file.close() }
	mut frames := []engine.ImageEmbedding{cap: int(count)}
	mut pixels := []u8{len: frame_bytes}
	for _ in 0 .. int(count) {
		if file.read(mut pixels)! != frame_bytes {
			return error('incomplete decoded video frame')
		}
		frames << projector.encode(engine.RgbImage{ width: format.width, height: format.height, pixels: pixels })!
	}
	return engine.new_video_embedding(frames,
		fps:                   format.fps
		timestamp_interval_ms: options.timestamp_interval_ms
	)
}
