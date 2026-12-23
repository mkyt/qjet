"""Exercise the MTP controller with deterministic step costs, without a GPU."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


def test_mtp_width(tmp_path):
    compiler = shutil.which(os.environ.get("CXX", "cl" if os.name == "nt" else "c++"))
    if not compiler:
        pytest.skip("a C++17 compiler is needed")
    src = Path(__file__).resolve().parents[1] / "src" / "models" / "qwen4"
    source = tmp_path / "width.cc"
    source.write_text(r'''
#include <cassert>
#include "mtp_width.h"

int main() {
  q27::qw4::MtpWidth policy;
  assert(policy.choose(0) == 0);
  assert(policy.choose(3) == 1);
  auto run = [&](int cap, bool predictable, float deepest_cost) {
    for (int step = 0; step < 32; ++step) {
      int d = policy.choose(cap);
      assert(d >= 1 && d <= cap && d <= 3);
      int32_t counts[32];
      for (int i = 0; i < 32; i++) counts[i] = predictable ? d + 1 : 1;
      float ms = d == 1 ? 20.f : d == 2 ? 26.f : deepest_cost;
      // Zero marks graph setup. An isolated stall must not skew a warm median.
      policy.record(d, counts, 32, step == 0 ? 0.f : step == 30 ? 1000.f : ms);
    }
    return policy.choose(cap);
  };
  assert(run(3, false, 31) == 1);
  assert(run(3, true, 31) == 3);
  assert(run(3, true, 60) == 2);
  assert(run(3, false, 60) == 1);
  assert(run(2, true, 31) == 2);
  assert(policy.choose(1) == 1);
}
''')
    binary = tmp_path / ("width.exe" if os.name == "nt" else "width")
    if Path(compiler).stem.lower() == "cl":
        args = ["/nologo", "/std:c++17", "/EHsc", f"/I{src}", str(source), f"/Fe{binary}"]
    else:
        args = ["-std=c++17", "-I", str(src), str(source), "-o", str(binary)]
    subprocess.run([compiler, *args], cwd=tmp_path, check=True)
    subprocess.run([str(binary)], cwd=tmp_path, timeout=10, check=True)
