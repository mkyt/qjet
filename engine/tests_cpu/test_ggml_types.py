"""The ggml types of the engine (ggml_block, kernels.h GgType) against Python's one table of them (qjet/ggml.py). No GPU."""

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from qjet import ggml  # noqa: E402

COMMON = ROOT / "engine/src/common"


def test_block_sizes():
    text = (COMMON / "safetensors.cc").read_text(encoding="utf-8").replace("case kGgmlNvfp4:", "case 40:")
    ours = {int(t): (int(n), int(b)) for t, n, b in re.findall(r"case (\d+): return \{(\d+), (\d+)\};", text)}
    assert ours == {t: (n, b) for t, (_, n, b) in ggml.TYPES.items()}


def test_sizes_in_the_engines_layout():
    body = re.search(r"int gg_unit_bytes\(GgType t\) \{(.*?)\n\}", (COMMON / "kernels.h").read_text(encoding="utf-8"), re.S).group(1)
    ours = dict(re.findall(r"case GgType::k(\w+): return (\d+);", body))
    for t in ggml.ENGINE_TYPES - {0}:
        name = next(k for k in ours if k.replace("_", "") == ggml.type_name(t).replace("_", ""))
        assert ggml.tiled_size(t, 256) == int(ours[name]), name


def test_types_of_the_kernels():
    body = re.search(r"enum class GgType : int \{(.*?)\};", (COMMON / "kernels.h").read_text(encoding="utf-8"), re.S).group(1)
    kernels = {int(v): name for name, v in re.findall(r"k(\w+) = (\d+)", body)}
    assert kernels.pop(200) == "NVFP4"  # (the engine's rows of ggml's NVFP4, type 40)
    assert kernels.keys() == ggml.ENGINE_TYPES - {0, 40}
    assert all(name.replace("_", "") == ggml.type_name(t).replace("_", "") for t, name in kernels.items())
