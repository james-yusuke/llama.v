module engine

#include <windows.h>

fn C.GetFileSizeEx(file voidptr, size voidptr) int

struct ModelMapping {
	data &u8 = unsafe { nil }
	size u64
}

fn map_model(path string, remaining u64) !ModelMapping {
	file := C.CreateFileW(path.to_wide(), C.GENERIC_READ, C.FILE_SHARE_READ, unsafe { nil },
		C.OPEN_EXISTING, C.FILE_ATTRIBUTE_NORMAL, unsafe { nil })
	if file == voidptr(-1) {
		return error('could not open GGUF file ${path}')
	}
	defer { C.CloseHandle(file) }
	mut file_size := i64(0)
	if C.GetFileSizeEx(file, voidptr(&file_size)) == 0 || file_size <= 0
		|| u64(uint(file_size)) != u64(file_size) {
		return error('invalid GGUF file size: ${path}')
	}
	size := u64(file_size)
	if size > remaining {
		return error('GGUF file exceeds the remaining model budget of ${remaining} bytes: ${path}')
	}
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
