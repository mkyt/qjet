"""imageproc.py without transformers: the banded resize is PIL's single resize call, pixel for pixel."""

import io
import pathlib
import random
import sys

import pytest
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import imageproc  # noqa: E402

rng = random.Random(0)
SIZES = [((w, h), (rw, rh)) for w, h, rw, rh in
         [(4032, 3024, 2336, 1760), (3840, 2160, 2720, 1536), (100, 150, 224, 320), (640, 480, 640, 224),
          (37, 900, 32, 896), (5, 3, 64, 32)]]
SIZES += [((rng.randint(8, 900), rng.randint(8, 900)), (rng.randint(8, 700), rng.randint(8, 700))) for _ in range(40)]


@pytest.mark.parametrize("size, out", SIZES)
def test_banded_resize_is_one_resize(size, out):
    img = Image.frombytes("RGB", size, rng.randbytes(size[0] * size[1] * 3))
    assert imageproc.resize(img, out).tobytes() == img.resize(out, Image.BICUBIC).tobytes()


def encoded(img, **kw):
    buf = io.BytesIO()
    img.save(buf, "PNG", **kw)
    return buf.getvalue()


def test_rgb_decodes_and_resizes():
    img = Image.frombytes("RGB", (300, 200), rng.randbytes(300 * 200 * 3))
    assert imageproc.rgb(encoded(img), (300, 200)) == img.tobytes()
    assert imageproc.rgb(encoded(img), (96, 64)) == img.resize((96, 64), Image.BICUBIC).tobytes()


def test_rgb_puts_transparency_on_white():
    img = Image.frombytes("RGBA", (300, 200), rng.randbytes(300 * 200 * 4))
    white = Image.new("RGB", img.size, "white")
    white.paste(img, mask=img.getchannel("A"))
    assert imageproc.rgb(encoded(img), (300, 200)) == white.tobytes()
    assert imageproc.rgb(encoded(img), (96, 64)) == white.resize((96, 64), Image.BICUBIC).tobytes()


def test_rgb_transparent_modes():
    w = (255, 255, 255)
    rgba = Image.new("RGBA", (2, 1), (200, 10, 10, 0))  # (the color under the transparent pixel must not show)
    rgba.putpixel((1, 0), (10, 200, 10, 255))
    la = Image.new("LA", (2, 1), (77, 0))
    la.putpixel((1, 0), (77, 255))
    p = Image.new("P", (2, 1), 0)
    p.putpalette([200, 10, 10, 10, 200, 10])
    p.putpixel((1, 0), 1)
    rgb = p.convert("RGB")
    for data, opaque in ((encoded(rgba), (10, 200, 10)), (encoded(la), (77, 77, 77)),
                         (encoded(p, transparency=0), (10, 200, 10)),
                         (encoded(rgb, transparency=(200, 10, 10)), (10, 200, 10))):
        assert imageproc.rgb(data, (2, 1)) == bytes(w + opaque)
    assert imageproc.rgb(encoded(p), (2, 1)) == rgb.tobytes()  # (no transparency: as before)


@pytest.mark.parametrize("size, out", SIZES[:12])
def test_banded_lanczos_is_one_resize(size, out):
    img = Image.frombytes("RGB", size, rng.randbytes(size[0] * size[1] * 3))
    assert imageproc.resize(img, out, "lanczos").tobytes() == img.resize(out, Image.LANCZOS).tobytes()


def _glimmer_size_transformers(height, width, factor, max_tokens):
    """transformers' muse_glimmer smart_resize, verbatim (image_processing_muse_glimmer.py)."""
    import itertools
    import math

    ih, iw = height / factor, width / factor
    ratio = iw / ih if ih > 0 else 1.0
    if ih * iw > max_tokens:
        ih = (max_tokens / ratio) ** 0.5
        iw = ih * ratio
    candidates = list(set(itertools.product([math.floor(ih), math.ceil(ih)], [math.floor(iw), math.ceil(iw)])))
    candidates = [(a, b) for a, b in candidates if a >= 1 and b >= 1 and a * b <= max_tokens]
    if not candidates:
        candidates = [(max(1, round(ih)), max(1, round(iw)))]
    a, b = min(candidates, key=lambda grid: abs(grid[0] / grid[1] - height / width))
    return a * factor, b * factor


@pytest.mark.parametrize("h, w", [(1024, 1024), (400, 640), (3024, 4032), (2160, 3840), (10, 10), (28, 5000),
                                  (5000, 30), (1, 1)] + [(rng.randint(1, 6000), rng.randint(1, 6000)) for _ in range(200)])
def test_glimmer_size_is_transformers(h, w):
    assert imageproc.glimmer_size(h, w, 28, 4096) == _glimmer_size_transformers(h, w, 28, 4096)


def test_glimmer_known_grids():
    # (grids the processor gave: a square image ties 36 x 36 and 37 x 37, transformers takes 37)
    assert imageproc.glimmer_size(1024, 1024, 28, 4096) == (1036, 1036)
    assert imageproc.glimmer_size(400, 640, 28, 4096) == (392, 616)
