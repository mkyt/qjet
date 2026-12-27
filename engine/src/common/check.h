// Error checks shared by the CPU file readers and the CUDA engine.
#pragma once

#include <stdexcept>
#include <string>

namespace q27 {
// What a failure means to the caller of the C API (engine_api.h): fail() is one the engine cannot go on after
// (kErrLost), these are not.
struct CheckError : std::runtime_error {  // Q27_CHECK: the call's arguments or state (kErrFailed)
  using std::runtime_error::runtime_error;
};
struct HostRamError : std::runtime_error {  // host memory is short (kErrHostRam)
  using std::runtime_error::runtime_error;
};
[[noreturn]] void fail(const std::string& msg);
[[noreturn]] inline void check_failed(const std::string& msg) { throw CheckError(msg); }
}  // namespace q27

#define Q27_CHECK(cond, msg)                                                 \
  do {                                                                       \
    if (!(cond)) ::q27::check_failed(std::string("check failed: ") + (msg)); \
  } while (0)
