"""The contract between the engine libraries and Python: engine/src/common/engine_api.h against q27lib.py's signatures, and
the built libraries (when there are any) against both. No GPU."""

import ctypes
import pathlib
import re
import sys

import pytest

ENGINE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE / "python"))
import q27lib  # noqa: E402

SCALARS = {"int": ctypes.c_int, "int32_t": ctypes.c_int, "int64_t": ctypes.c_int64, "uint64_t": ctypes.c_uint64, "float": ctypes.c_float}


def header():
    """{function: (required, argument types, return type)} of engine_api.h, as ctypes."""
    text = re.sub(r"//.*|^\s*#.*", "", (ENGINE / "src/common/engine_api.h").read_text(encoding="utf-8"), flags=re.M)

    def ctype(t):
        return ctypes.c_void_p if "*" in t else None if t.strip() == "void" else SCALARS[t.split()[0]]

    out = {}
    for kind, ret, name, args in re.findall(r"QJET_(REQUIRED|OPTIONAL)\(([\w *]+),\s*(q27_\w+),\s*\((.*?)\)\)", text, re.S):
        out[name] = kind == "REQUIRED", [ctype(a) for a in args.split(",") if a.strip()], ctype(ret)
    return out


def plain(t):
    return ctypes.c_void_p if t is ctypes.c_char_p else t


def test_python_signatures_match_the_header():
    api = header()
    assert len(api) > 60
    ours = {n: ([plain(a) for a in args], plain(res)) for n, (args, res) in q27lib.SIGNATURES.items() if n.startswith("q27_")}
    assert ours.keys() == api.keys()
    assert not [n for n, (_, args, ret) in api.items() if ours[n] != (args, ret)]
    assert q27lib.OPTIONAL == {n for n, (required, *_) in api.items() if not required}


@pytest.mark.parametrize("name", sorted(set(q27lib.MODEL_LIBS.values())))
def test_built_library_has_every_required_function(name):
    path = pathlib.Path(q27lib.library_path()).parent / q27lib._file_name(name)
    if not path.exists():
        pytest.skip(f"{path} is not built")
    assert q27lib.missing(path) == []


@pytest.mark.parametrize("code, error", [(-1, "EngineError"), (-2, "KvFull"), (-4, "RuntimeError"), (-5, "HostRamError")])
def test_errors_by_code(monkeypatch, code, error):
    fake = type("Lib", (), {"q27_last_error": staticmethod(lambda: b"why")})
    monkeypatch.setattr(q27lib, "lib", lambda model_dir=None: fake)
    with pytest.raises(RuntimeError, match="q27_x: why") as e:
        q27lib.Engine._check(None, code, "q27_x")
    assert type(e.value).__name__ == error
    # What ends the engine process is what is neither the request's fault nor a full pool (worker.Scheduler._guarded).
    assert isinstance(e.value, (q27lib.EngineError, q27lib.KvFull)) == (code != -4)


def test_info_is_parsed_by_key(monkeypatch):
    text = "vocab\t248320\nimage_input\trgb\ncounts_drafts\t0\nlane_cost\t0.122500\n"
    monkeypatch.setattr(q27lib.Engine, "_text", lambda self, fn: text)
    info = q27lib.Engine.info(object.__new__(q27lib.Engine))
    assert info == {"vocab": 248320, "image_input": "rgb", "counts_drafts": False, "lane_cost": 0.1225}
