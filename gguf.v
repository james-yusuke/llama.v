module main

import encoding.binary
import math

const model_byte_limit = 768 * 1024 * 1024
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
	kind   WeightKind
	offset u64
	size   int
	count  int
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

fn read_gguf(data []u8) !Gguf {
	if data.len > model_byte_limit {
		return error('GGUF file exceeds the 768 MiB limit')
	}
	mut r := Reader{ data: data }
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
	g := Gguf{ meta: meta }
	if g.optional[u32]('split.count', 1)! != 1 {
		return error('split GGUF files are not supported')
	}
	alignment := g.optional[u32]('general.alignment', 32)!
	if alignment < 8 || alignment > 1048576 || alignment & (alignment - 1) != 0 {
		return error('invalid GGUF alignment')
	}
	mut tensors := map[string]TensorInfo{}
	for _ in 0 .. int(tensor_count) {
		name := r.string()!
		if name in tensors {
			return error('duplicate GGUF tensor: ${name}')
		}
		dimensions := r.uint32()!
		if dimensions < 1 || dimensions > 3 {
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
		type_id := r.uint32()!
		kind := match type_id {
			0 { WeightKind.fp32 }
			1 { WeightKind.fp16 }
			2 { WeightKind.q4_0 }
			8 { WeightKind.q8_0 }
			else { return error('unsupported GGML type ${type_id} for tensor ${name}') }
		}
		offset := r.uint64()!
		if offset % alignment != 0 {
			return error('invalid offset alignment for tensor ${name}')
		}
		if kind.is_quantized() && shape[0] % quant_block_size != 0 {
			return error('invalid quantized row width for tensor ${name}')
		}
		blocks := if kind.is_quantized() { int(count / quant_block_size) } else { int(count) }
		size := blocks * kind.block_bytes()
		tensors[name] = TensorInfo{ shape: shape, kind: kind, offset: offset, size: size, count: int(count) }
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
	return Gguf{ data: data, meta: meta, tensors: tensors, start: start }
}

fn (g &Gguf) check_weight_budget(gpu bool) ! {
	mut decoded_bytes := u64(0)
	mut gpu_bytes := u64(0)
	for _, info in g.tensors {
		f32_bytes := u64(info.count) * sizeof(f32)
		if info.shape.len == 1 || !info.kind.is_quantized() {
			decoded_bytes += f32_bytes
		}
		if gpu && info.shape.len > 1 {
			gpu_bytes += if info.kind.is_quantized() { u64(info.size) } else { f32_bytes }
		}
	}
	if decoded_bytes > f32_weight_byte_limit {
		return error('decoded F32 weights exceed the 768 MiB limit')
	}
	if gpu_bytes > u64(model_byte_limit) {
		return error('Vulkan weight data exceeds the 768 MiB limit')
	}
}

// GGUF places the innermost dimension first.
fn (g &Gguf) tensor_info(name string, expected []int) !TensorInfo {
	info := g.tensors[name] or { return error('missing tensor ${name}') }
	if info.shape != expected {
		return error('invalid shape for ${name}: expected ${expected}, got ${info.shape}')
	}
	return info
}

fn (g &Gguf) tensor_bytes(info TensorInfo) []u8 {
	start := g.start + int(info.offset)
	return g.data[start..start + info.size]
}

fn (g &Gguf) vector(name string, cols int) ![]f32 {
	info := g.tensor_info(name, [cols])!
	mut values := []f32{len: cols}
	decode_weights(g.tensor_bytes(info), info.kind, mut values)
	return values
}

fn (g &Gguf) matrix(name string, rows int, cols int) !&WeightMatrix {
	info := g.tensor_info(name, [cols, rows])!
	return matrix_from_weights(g.tensor_bytes(info), info.kind, rows, cols)
}

fn (g &Gguf) expert_matrices(name string, rows int, cols int, count int) ![]&WeightMatrix {
	info := g.tensor_info(name, [cols, rows, count])!
	data := g.tensor_bytes(info)
	stride := data.len / count
	mut matrices := []&WeightMatrix{cap: count}
	for i in 0 .. count {
		matrices << matrix_from_weights(data[i * stride..(i + 1) * stride], info.kind, rows, cols)
	}
	return matrices
}
