module main

import encoding.binary
import math
import os
import vtl

const model_byte_limit = 256 * 1024 * 1024
const f32_weight_byte_limit = 768 * 1024 * 1024

type Metadata = []f32 | []i32 | []string | SkippedMetadata | bool | f32 | string | u32

struct SkippedMetadata {}

struct Reader {
	data []u8
mut:
	pos int
}

struct TensorInfo {
	shape  []int
	kind   u32
	offset u64
	size   int
}

struct Gguf {
	data    []u8
	meta    map[string]Metadata
	tensors map[string]TensorInfo
	start   int
}

fn (mut r Reader) take(n u64) ![]u8 {
	if n > u64(r.data.len - r.pos) {
		return error('truncated GGUF at byte ${r.pos}')
	}
	start := r.pos
	r.pos += int(n)
	return r.data[start..r.pos]
}

fn (mut r Reader) uint32() !u32 {
	return binary.little_endian_u32(r.take(4)!)
}

fn (mut r Reader) uint64() !u64 {
	return binary.little_endian_u64(r.take(8)!)
}

fn (mut r Reader) string() !string {
	size := r.uint64()!
	return r.take(size)!.bytestr()
}

fn metadata_width(kind u32) !u64 {
	return match kind {
		0, 1, 7 { u64(1) }
		2, 3 { u64(2) }
		4, 5, 6 { u64(4) }
		10, 11, 12 { u64(8) }
		else { error('unsupported GGUF metadata type ${kind}') }
	}
}

fn (mut r Reader) metadata(key string) !Metadata {
	kind := r.uint32()!
	match kind {
		4 { return r.uint32()! }
		6 { return math.f32_from_bits(r.uint32()!) }
		7 { return r.take(1)![0] != 0 }
		8 { return r.string()! }
		9 {
			item_kind := r.uint32()!
			count := r.uint64()!
			width := if item_kind == 8 { u64(8) } else { metadata_width(item_kind)! }
			if count > u64(r.data.len - r.pos) / width {
				return error('truncated GGUF array ${key}')
			}
			match key {
				'tokenizer.ggml.tokens', 'tokenizer.ggml.merges' {
					if item_kind != 8 || count > 262144 {
						return error('invalid GGUF array: ${key}')
					}
					mut tokens := []string{cap: int(count)}
					for _ in 0 .. int(count) {
						tokens << r.string()!
					}
					return tokens
				}
				'tokenizer.ggml.scores' {
					if item_kind != 6 || count > 262144 {
						return error('invalid tokenizer scores')
					}
					mut scores := []f32{len: int(count)}
					for i in 0 .. scores.len {
						scores[i] = math.f32_from_bits(r.uint32()!)
					}
					return scores
				}
				'tokenizer.ggml.token_type' {
					if item_kind != 5 || count > 262144 {
						return error('invalid tokenizer token types')
					}
					mut types := []i32{len: int(count)}
					for i in 0 .. types.len {
						types[i] = i32(r.uint32()!)
					}
					return types
				}
				else {
					if item_kind == 8 {
						for _ in 0 .. int(count) {
							size := r.uint64()!
							r.take(size)!
						}
					} else {
						r.take(count * width)!
					}
				}
			}
		}
		else {
			r.take(metadata_width(kind)!)!
		}
	}
	return SkippedMetadata{}
}

fn (g &Gguf) value[T](key string) !T {
	value := g.meta[key] or { return error('missing GGUF metadata: ${key}') }
	if value is T {
		return value
	}
	return error('invalid GGUF metadata type: ${key}')
}

fn (g &Gguf) optional[T](key string, fallback T) !T {
	if key in g.meta {
		return g.value[T](key)
	}
	return fallback
}

fn read_gguf(path string) !Gguf {
	if !os.is_file(path) {
		return error('model file not found: ${path}')
	}
	if os.file_size(path) > model_byte_limit {
		return error('GGUF file exceeds the 256 MiB limit')
	}
	mut r := Reader{ data: os.read_bytes(path)! }
	if r.take(4)!.bytestr() != 'GGUF' || r.uint32()! != 3 {
		return error('expected a little-endian GGUF v3 file')
	}
	tensor_count := r.uint64()!
	meta_count := r.uint64()!
	if tensor_count == 0 || tensor_count > 4096 || meta_count > 4096 {
		return error('invalid GGUF tensor or metadata count')
	}
	mut meta := map[string]Metadata{}
	for _ in 0 .. int(meta_count) {
		key := r.string()!
		if key in meta {
			return error('duplicate GGUF metadata: ${key}')
		}
		meta[key] = r.metadata(key)!
	}
	mut g := Gguf{ meta: meta }
	if g.value[string]('general.architecture')! != 'llama' {
		return error('only the llama architecture is supported')
	}
	if g.optional[u32]('split.count', 1)! != 1 {
		return error('split GGUF files are not supported')
	}
	alignment := g.optional[u32]('general.alignment', 32)!
	if alignment < 8 || alignment > 1048576 || alignment & (alignment - 1) != 0 {
		return error('invalid GGUF alignment')
	}
	mut tensors := map[string]TensorInfo{}
	mut expanded_bytes := u64(0)
	for _ in 0 .. int(tensor_count) {
		name := r.string()!
		if name in tensors {
			return error('duplicate GGUF tensor: ${name}')
		}
		dimensions := r.uint32()!
		if dimensions < 1 || dimensions > 2 {
			return error('unsupported shape for tensor ${name}')
		}
		mut shape := []int{cap: int(dimensions)}
		mut count := u64(1)
		for _ in 0 .. int(dimensions) {
			dimension := r.uint64()!
			if dimension == 0 || dimension > u64(f32_weight_byte_limit / 4) / count {
				return error('invalid dimensions for tensor ${name}')
			}
			count *= dimension
			shape << int(dimension)
		}
		expanded_bytes += count * 4
		if expanded_bytes > f32_weight_byte_limit {
			return error('decoded F32 weights exceed the 768 MiB limit')
		}
		kind := r.uint32()!
		offset := r.uint64()!
		if offset % alignment != 0 {
			return error('invalid offset alignment for tensor ${name}')
		}
		size := match kind {
			0 { int(count) * 4 } // F32
			1 { int(count) * 2 } // F16
			2, 8 {
				if shape[0] % 32 != 0 {
					return error('invalid quantized row width for tensor ${name}')
				}
				int(count / 32) * if kind == 2 { 18 } else { 34 }
			}
			else { return error('unsupported GGML type ${kind} for tensor ${name}') }
		}
		tensors[name] = TensorInfo{ shape: shape, kind: kind, offset: offset, size: size }
	}
	align := int(alignment)
	start := (r.pos + align - 1) / align * align
	if start > r.data.len {
		return error('truncated GGUF tensor padding')
	}
	mut ranges := tensors.values()
	ranges.sort(a.offset < b.offset)
	mut end := u64(0)
	for info in ranges {
		bytes_left := u64(r.data.len - start)
		if info.offset < end || info.offset > bytes_left || u64(info.size) > bytes_left - info.offset {
			return error('invalid GGUF tensor data range at offset ${info.offset}')
		}
		end = info.offset + u64(info.size)
	}
	g = Gguf{ data: r.data, meta: meta, tensors: tensors, start: start }
	return g
}

// GGUF places the innermost dimension first. VTL uses [rows, columns].
fn (g &Gguf) tensor(name string, rows int, cols int) !&vtl.Tensor[f32] {
	info := g.tensors[name] or { return error('missing tensor ${name}') }
	expected := if rows == 0 { [cols] } else { [cols, rows] }
	if info.shape != expected {
		return error('invalid shape for ${name}: expected ${expected}, got ${info.shape}')
	}
	start := g.start + int(info.offset)
	data := g.data[start..start + info.size]
	shape := if rows == 0 { [cols] } else { [rows, cols] }
	mut tensor := vtl.zeros[f32](shape)
	decode_weights(data, info.kind, mut tensor.data.data)
	return tensor
}

fn half_to_float(bits u16) f32 {
	sign := u32(bits & 0x8000) << 16
	exp := u32(bits >> 10) & 31
	mantissa := u32(bits & 1023)
	return match exp {
		0 {
			// Binary16 subnormals are mantissa * 2^-24.
			magnitude := f32(mantissa) * f32(1.0 / 16777216.0)
			math.f32_from_bits(math.f32_bits(magnitude) | sign)
		}
		31 { math.f32_from_bits(sign | 0x7f800000 | (mantissa << 13)) }
		else { math.f32_from_bits(sign | ((exp + 112) << 23) | (mantissa << 13)) }
	}
}

fn decode_weights(data []u8, kind u32, mut out []f32) {
	match kind {
		0 {
			for i in 0 .. out.len {
				out[i] = math.f32_from_bits(binary.little_endian_u32_at(data, i * 4))
			}
		}
		1 {
			for i in 0 .. out.len {
				out[i] = half_to_float(binary.little_endian_u16_at(data, i * 2))
			}
		}
		2 {
			for block in 0 .. out.len / 32 {
				base := block * 18
				scale := half_to_float(binary.little_endian_u16_at(data, base))
				for i in 0 .. 16 {
					packed := data[base + 2 + i]
					out[block * 32 + i] = scale * f32(int(packed & 15) - 8)
					out[block * 32 + 16 + i] = scale * f32(int(packed >> 4) - 8)
				}
			}
		}
		8 {
			for block in 0 .. out.len / 32 {
				base := block * 34
				scale := half_to_float(binary.little_endian_u16_at(data, base))
				for i in 0 .. 32 {
					out[block * 32 + i] = scale * f32(i8(data[base + 2 + i]))
				}
			}
		}
		else {}
	}
}
