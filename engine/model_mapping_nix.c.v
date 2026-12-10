module engine

import os

#include <sys/mman.h>

struct ModelMapping {
	data &u8 = unsafe { nil }
	size u64
}

fn map_model(path string) !ModelMapping {
	size := os.file_size(path)
	if size == 0 || size > model_byte_limit || u64(uint(size)) != size {
		return error('GGUF file size is outside the supported 12 GiB range')
	}
	mut file := os.open(path)!
	defer { file.close() }
	addr := unsafe { C.mmap(nil, uint(size), C.PROT_READ, C.MAP_PRIVATE, file.fd, 0) }
	if addr == voidptr(C.MAP_FAILED) {
		return error('could not map GGUF file ${path}')
	}
	return ModelMapping{ data: unsafe { &u8(addr) }, size: size }
}

fn (mut m ModelMapping) close() {
	unsafe { C.munmap(m.data, uint(m.size)) }
}
