"""Qwen4's row gathers (qw4::gg_rows, libqwen4): the token embedding (any block type, F16, BF16) and the n-gram table
(IQ4_NL, Q5_0, Q5_1, Q8_0, F16, BF16) against the reference decoders (reference/qwen27b/gguf.py)."""

import ctypes
import os

import pytest
import torch

import q27lib
from qwen27b.gguf import TYPE_IDS, dequantize
from test_gguf import random_rows

dev = "cuda"

def qwen4_lib():
    path = q27lib.env("QJET_LIB")
    if path and not os.path.isdir(path):
        path = os.path.dirname(path)
    path = os.path.join(path or q27lib._DEFAULT_DIR, q27lib._file_name("qwen4"))
    if not os.path.exists(path):
        pytest.skip(f"no {path}")
    lib = ctypes.CDLL(path)
    P, I, I64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    lib.q4t_gg_rows.argtypes, lib.q4t_gg_rows.restype = [I, P, I64, P, I, I, P], I
    lib.q27_last_error.restype = ctypes.c_char_p
    return lib


@pytest.mark.parametrize("name,K", [("IQ4_NL", 2048), ("Q5_K", 2048), ("Q6_K", 2048), ("Q8_0", 2048),
                                    ("Q4_K", 2048), ("IQ4_XS", 2048), ("IQ3_S", 2048), ("Q2_K", 2048), ("BF16", 2048),
                                    ("IQ4_NL", 128), ("Q5_0", 128), ("Q5_1", 128), ("Q8_0", 128), ("F16", 128),
                                    ("BF16", 128)])
def test_gg_rows_matches_reference(name, K):
    lib = qwen4_lib()
    V, n = 300, 77
    raw = random_rows(name, V, K, seed=TYPE_IDS[name] + K)
    ids = torch.randint(0, V, (n,), dtype=torch.int32)
    want = dequantize(raw[ids.long()], name)
    src, ids_d = raw.to(dev), ids.to(dev)
    out = torch.full((n, K), float("nan"), device=dev)
    torch.cuda.synchronize()
    rc = lib.q4t_gg_rows(TYPE_IDS[name], src.data_ptr(), raw.shape[1], ids_d.data_ptr(), n, K, out.data_ptr())
    assert rc == 0, lib.q27_last_error().decode()
    got = out.cpu()
    if name == "IQ4_NL":  # (the decode the engine always had: bit for bit)
        assert torch.equal(got, want)
    else:  # (the order of the multiplies may differ from the reference's in the last bit)
        torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-7)


def test_gg_rows_refuses_other_shapes():
    lib = qwen4_lib()
    raw = torch.zeros(4, 18 * 4, dtype=torch.uint8, device=dev)
    ids = torch.zeros(1, dtype=torch.int32, device=dev)
    out = torch.empty(1, 128, device=dev)
    assert lib.q4t_gg_rows(TYPE_IDS["Q4_K"], raw.data_ptr(), 72, ids.data_ptr(), 1, 128, out.data_ptr()) != 0
    assert lib.q4t_gg_rows(TYPE_IDS["IQ4_NL"], raw.data_ptr(), 64, ids.data_ptr(), 1, 128, out.data_ptr()) != 0
