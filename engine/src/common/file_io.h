// Read-only files by descriptor, on Linux and Windows: positioned reads that several threads may do at once.
#pragma once

#include <cstdint>
#include <string>

namespace q27 {

int open_ro(const std::string& path);  // (a UTF-8 path; negative: it cannot be opened)
void close_fd(int fd);
int64_t file_size(int fd);
// Reads len bytes at off, or throws.
void pread_all(int fd, void* dst, int64_t len, int64_t off);
// Advises the OS to drop a range from the page cache (Linux; a no-op elsewhere).
void drop_cached(int fd, int64_t off, int64_t len);
// A whole (small) file.
std::string slurp(const std::string& path);

}  // namespace q27
