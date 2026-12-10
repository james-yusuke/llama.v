module engine

import encoding.binary
import io
import os
import os.filelock
import rand

$if windows {
	#include <windows.h>
} $else {
	#include <sys/file.h>
}

fn C.MoveFileExW(&u16, &u16, u32) i32
fn C.GetLastError() u32
fn C.flock(i32, i32) i32
fn C.rename(&char, &char) i32

fn read_ngram_table(path string, allow_missing bool) !NgramTable {
	info := os.stat(path) or {
		if allow_missing && os.is_not_exist(err) {
			return NgramTable{}
		}
		return error('open n-gram cache ${path}: ${err.msg()}')
	}
	if info.get_filetype() != .regular {
		return error('n-gram cache ${path} must be a regular file')
	}
	mut file := os.open(path)!
	defer { file.close() }
	return read_ngram_records(mut file) or {
		return error('invalid n-gram cache ${path}: ${err.msg()}')
	}
}

fn read_ngram_records(mut file os.File) !NgramTable {
	mut table := NgramTable{}
	mut header := []u8{len: ngram_cache_key_bytes + 4}
	mut entry := []u8{len: 8}
	for {
		got := file.read(mut header) or {
			if err is os.Eof {
				break
			}
			return err
		}
		if got < header.len {
			mut rest := unsafe { header[got..] }
			io.read_full(mut file, mut rest) or { return error('truncated record header') }
		}
		mut padding := false
		for i in 0 .. ngram_cache_max_order {
			token := i32(binary.little_endian_u32_at(header, i * 4))
			if token == ngram_cache_empty {
				if i == 0 {
					return error('empty n-gram key')
				}
				padding = true
			} else if token < 0 || padding {
				return error('invalid token in n-gram key')
			}
		}
		key := header[..ngram_cache_key_bytes].bytestr()
		count := i32(binary.little_endian_u32_at(header, ngram_cache_key_bytes))
		if count <= 0 || key in table {
			return error('invalid or repeated n-gram record')
		}
		mut counts := &NgramCounts{}
		for _ in 0 .. count {
			io.read_full(mut file, mut entry) or { return error('truncated token counts') }
			token := i32(binary.little_endian_u32_at(entry, 0))
			hits := i32(binary.little_endian_u32_at(entry, 4))
			if token < 0 || hits <= 0 || token in counts.tokens {
				return error('invalid or repeated n-gram token count')
			}
			counts.tokens[token] = u32(hits)
		}
		table[key] = counts
	}
	return table
}

fn write_ngram_records(mut file os.File, table &NgramTable) !u64 {
	mut header := []u8{len: ngram_cache_key_bytes + 4}
	mut entry := []u8{len: 8}
	mut written := u64(0)
	for key, counts in *table {
		copy(mut header, key.bytes())
		binary.little_endian_put_u32_at(mut header, u32(counts.tokens.len), ngram_cache_key_bytes)
		if file.write(header)! != header.len {
			return error('incomplete n-gram cache write')
		}
		written += u64(header.len)
		for token, hits in counts.tokens {
			binary.little_endian_put_u32_at(mut entry, u32(token), 0)
			binary.little_endian_put_u32_at(mut entry, hits, 4)
			if file.write(entry)! != entry.len {
				return error('incomplete n-gram cache write')
			}
			written += u64(entry.len)
		}
	}
	return written
}

fn replace_ngram_file(source string, destination string) ! {
	$if windows {
		src := source.replace('/', '\\').to_wide()
		dst := destination.replace('/', '\\').to_wide()
		defer {
			unsafe {
				free(voidptr(src))
				free(voidptr(dst))
			}
		}
		// MOVEFILE_REPLACE_EXISTING without MOVEFILE_COPY_ALLOWED.
		if C.MoveFileExW(src, dst, 1) == 0 {
			return os.error_win32(
				code: int(C.GetLastError())
				msg:  'replace n-gram cache ${destination}'
			)
		}
	} $else {
		if C.rename(&char(source.str), &char(destination.str)) != 0 {
			return os.error_posix(msg: 'replace n-gram cache ${destination}')
		}
	}
}

// The lock uses a persistent sidecar inode because the data file is replaced
// atomically. Keep it open for the reload, merge and replace transaction.
fn merge_ngram_file(path string, pending &NgramTable) !NgramTable {
	lock_path := path + '.lock'
	mut sidecar := os.open_file(lock_path, 'ab', 0o600)!
	defer { sidecar.close() }
	$if windows {
		sidecar.close()
		mut guard := filelock.new_file(lock_path)
		guard.acquire()!
		defer { guard.release() }
		return merge_ngram_file_locked(path, pending)
	} $else {
		if C.flock(sidecar.fd, C.LOCK_EX) != 0 {
			return os.error_posix(msg: 'lock n-gram cache ${path}')
		}
		return merge_ngram_file_locked(path, pending)
	}
}

fn merge_ngram_file_locked(path string, pending &NgramTable) !NgramTable {
	mut merged := read_ngram_table(path, true)!
	for key, counts in *pending {
		mut existing := merged[key] or { &NgramCounts{} }
		for token, added in counts.tokens {
			hits := u64(existing.tokens[token] or { u32(0) }) + added
			if hits > u64(max_i32) {
				return error('n-gram cache count exceeds the file format range')
			}
			existing.tokens[token] = u32(hits)
		}
		merged[key] = existing
	}
	temp_path := os.join_path(os.dir(path), '.llama-v-ngram-' + rand.ulid())
	mut file := os.open_file(temp_path, 'wbx', 0o600)!
	defer {
		file.close()
		os.rm(temp_path) or {}
	}
	size := write_ngram_records(mut file, &merged)!
	file.close()
	if (os.stat(temp_path)!).size != size {
		return error('incomplete n-gram cache write')
	}
	replace_ngram_file(temp_path, path)!
	return merged
}
