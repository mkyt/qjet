"""NemoChonk's image preprocessing (engine/src/models/nemochonk/vision.cc) against cv2.INTER_AREA's definition on float pixels.
The tower is compared with reference/nemochonk/vision.py by hand (it needs the checkpoint)."""

import ctypes
import math
import os

import numpy as np
import pytest
import q27lib

MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


@pytest.fixture(scope="module")
def nc():
    path = q27lib.env("QJET_LIB")
    if path and not os.path.isdir(path):
        path = os.path.dirname(path)
    path = os.path.join(path or q27lib._DEFAULT_DIR, q27lib._file_name("nemochonk"))
    if not os.path.exists(path):
        pytest.skip(f"no {path}")
    lib = ctypes.CDLL(path)
    lib.nct_image_patches.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 4 + [ctypes.c_void_p] * 2
    return lib


def axis(src, dst, area):
    """[dst][src] weights of one axis."""
    w, inv = np.zeros((dst, src)), dst / src
    scale = 1.0 / inv
    for d in range(dst):
        if area:
            a, b = d * scale, min(d * scale + scale, src)
            for s in range(math.floor(a), min(math.ceil(b), src)):
                w[d, s] = max(0.0, min(b, s + 1) - max(a, s))
            w[d] /= w[d].sum()
        else:
            s = math.floor(d * scale)
            f = (d + 1) - (s + 1) * inv
            f = 0.0 if f <= 0 or s >= src - 1 else f - math.floor(f)
            w[d, min(s, src - 1)] += 1 - f
            if f:
                w[d, s + 1] += f
    return w


@pytest.mark.parametrize("h,w,H,W", [(97, 301, 112, 308), (170, 230, 84, 112), (100, 60, 56, 84), (56, 84, 56, 84), (1, 5, 28, 28)])
def test_patches(nc, h, w, H, W):
    img = np.random.default_rng(h * w).integers(0, 256, (h, w, 3), dtype=np.uint8)
    out = np.zeros((H // 14 * (W // 14), 592), np.uint16)
    norm = (ctypes.c_float * 6)(*MEAN, *STD)
    assert nc.nct_image_patches(img.ctypes.data, h, w, H, W, norm, out.ctypes.data) == 0
    got = (out.astype(np.uint32) << 16).view(np.float32)
    area = h >= H and w >= W
    x = np.einsum("yh,xw,hwc->cyx", axis(h, H, area), axis(w, W, area), img.astype(np.float64)) / 255
    x = (x - np.array(MEAN)[:, None, None]) / np.array(STD)[:, None, None]
    want = x.reshape(3, H // 14, 14, W // 14, 14).transpose(1, 3, 0, 2, 4).reshape(len(got), 588)
    assert not got[:, 588:].any()
    assert np.abs(got[:, :588] - want).max() < 1 / 128  # (BF16 near 2)
