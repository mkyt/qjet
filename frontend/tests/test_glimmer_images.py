"""Muse Glimmer's images in the server's prompt: each image part's <|patch|> becomes <|image_start|>, a token per 2 x 2
patches, <|image_end|> (transformers' MuseGlimmerProcessor.replace_image_token), with the grid of its processor."""

import base64
import io
import pathlib
import sys

import pytest
from PIL import Image

sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1]), str(pathlib.Path(__file__).resolve().parents[2] / "reference")]

import server  # noqa: E402
from tokenizer import Tokenizer  # noqa: E402


@pytest.fixture(scope="module")
def model():
    from qwen27b.paths import GLIMMER, snapshot

    try:
        return snapshot(*GLIMMER)
    except FileNotFoundError as e:
        pytest.skip(str(e))


def _png(w, h):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (10, 20, 30)).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_image_expands_to_start_rows_end(model):
    tok = Tokenizer(model)
    pads = server.pads_of(tok)
    patch, _, start, end = pads
    assert None not in pads
    imgs = server.Images(model, 4194304)
    assert imgs.glimmer
    url = _png(640, 400)
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                         {"type": "text", "text": "What is this?"}]}]
    ids = tok.prompt_ids(msgs)
    assert ids.count(patch) == 1
    out, spans, srcs, videos = imgs.prepare(ids, server.Images.collect(msgs), pads, tok.encode)
    assert spans == [(ids.index(patch) + 1, 14, 22)]  # (616 x 392: 44 x 28 patches)
    s0 = spans[0][0]
    n = 14 * 22
    assert out[s0 - 1] == start and out[s0 + n] == end
    assert all(t >= 202048 for t in out[s0:s0 + n])
    assert len(out) == len(ids) + n + 1
    assert srcs[0][2] == (616, 392) and srcs[0][3] == (127.5,) * 6 and srcs[0][4] == "lanczos"
    assert videos == []
