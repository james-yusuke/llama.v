module engine

import os

#include <sys/mman.h>
#include <unistd.h>

fn C.lseek(fd int, offset i64, whence int) i64

struct ModelMapping {
	data &u8 = unsafe { nil }
	size u64
}

fn map_model(path string, remaining u64) !ModelMapping {
	mut file := os.open(path)!
	defer { file.close() }
	file_size := i64(C.lseek(file.fd, 0, C.SEEK_END))
	if file_size <= 0 || u64(uint(file_size)) != u64(file_size) {
		return error('invalid GGUF file size: ${path}')
	}
	size := u64(file_size)
	if size > remaining {
		return error('GGUF file exceeds the remaining model budget of ${remaining} bytes: ${path}')
	}
	addr := unsafe { C.mmap(nil, uint(size), C.PROT_READ, C.MAP_PRIVATE, file.fd, 0) }
	if addr == voidptr(C.MAP_FAILED) {
		return error('could not map GGUF file ${path}')
	}
	return ModelMapping{ data: unsafe { &u8(addr) }, size: size }
}

fn (mut m ModelMapping) close() {
	unsafe { C.munmap(m.data, uint(m.size)) }
}
