module engine

import os

#include <windows.h>

struct ModelMapping {
	data &u8 = unsafe { nil }
	size u64
}

fn map_model(path string) !ModelMapping {
	size := os.file_size(path)
	if size == 0 || size > model_byte_limit || u64(uint(size)) != size {
		return error('GGUF file size is outside the supported 12 GiB range')
	}
	file := C.CreateFileW(path.to_wide(), C.GENERIC_READ, C.FILE_SHARE_READ, unsafe { nil },
		C.OPEN_EXISTING, C.FILE_ATTRIBUTE_NORMAL, unsafe { nil })
	if file == voidptr(-1) {
		return error('could not open GGUF file ${path}')
	}
	defer { C.CloseHandle(file) }
	mapping := C.CreateFileMappingW(file, unsafe { nil }, C.PAGE_READONLY, 0, 0, unsafe { nil })
	if isnil(mapping) {
		return error('could not create mapping for GGUF file ${path}')
	}
	defer { C.CloseHandle(mapping) }
	addr := C.MapViewOfFile(mapping, C.FILE_MAP_READ, 0, 0, uint(size))
	if isnil(addr) {
		return error('could not map GGUF file ${path}')
	}
	return ModelMapping{ data: unsafe { &u8(addr) }, size: size }
}

fn (mut m ModelMapping) close() {
	C.UnmapViewOfFile(m.data)
}
