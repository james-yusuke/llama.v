module engine

#include <windows.h>

fn C.LoadLibraryExW(&u16, voidptr, u32) voidptr

fn open_gpu_system_library(name string) voidptr {
	return C.LoadLibraryExW(name.to_wide(), unsafe { nil }, C.LOAD_LIBRARY_SEARCH_SYSTEM32)
}
