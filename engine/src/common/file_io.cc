#include "file_io.h"

#include <fcntl.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <io.h>
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <sstream>

#include "check.h"
#include "fs.h"

namespace q27 {

#ifdef _WIN32
// pread for a CRT descriptor: a positioned ReadFile on its OS handle (does not move the file pointer
// for other readers; the handle is not opened for overlapped I/O, so the call is synchronous).
static int64_t pread_once(int fd, char* p, int64_t len, int64_t off) {
  OVERLAPPED ov{};
  ov.Offset = DWORD(uint64_t(off));
  ov.OffsetHigh = DWORD(uint64_t(off) >> 32);
  DWORD n = 0;
  if (!ReadFile(HANDLE(_get_osfhandle(fd)), p, DWORD(len), &n, &ov)) return -1;
  return int64_t(n);
}
int open_ro(const std::string& path) {
  return ::_wopen(fs_path(path).c_str(), _O_RDONLY | _O_BINARY | _O_NOINHERIT);
}
void close_fd(int fd) { ::_close(fd); }
void drop_cached(int, int64_t, int64_t) {}  // (Windows: no per-range cache advice)
int64_t file_size(int fd) {
  struct _stat64 s{};
  Q27_CHECK(::_fstat64(fd, &s) == 0, "cannot stat checkpoint");
  return s.st_size;
}
#else
static int64_t pread_once(int fd, char* p, int64_t len, int64_t off) { return ::pread(fd, p, size_t(len), off); }
int open_ro(const std::string& path) { return ::open(path.c_str(), O_RDONLY | O_CLOEXEC); }
void close_fd(int fd) { ::close(fd); }
void drop_cached(int fd, int64_t off, int64_t len) { (void)::posix_fadvise(fd, off, len, POSIX_FADV_DONTNEED); }
int64_t file_size(int fd) {
  struct stat s{};
  Q27_CHECK(::fstat(fd, &s) == 0, "cannot stat checkpoint");
  return s.st_size;
}
#endif

void pread_all(int fd, void* dst, int64_t len, int64_t off) {
  char* p = static_cast<char*>(dst);
  while (len > 0) {
    // Bounded requests: very large single reads are slow on virtiofs / 9p.
    int64_t n = pread_once(fd, p, std::min<int64_t>(len, 64 << 20), off);
    if (n <= 0) fail("pread failed: " + std::string(strerror(errno)));
    p += n;
    off += n;
    len -= n;
  }
}

std::string slurp(const std::string& path) {
  std::ifstream f(fs_path(path), std::ios::binary);
  if (!f) fail("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

}  // namespace q27
