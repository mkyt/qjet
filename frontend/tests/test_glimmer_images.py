"""Muse Glimmer's images in the server's prompt: each image part's <|patch|> becomes <|image_start|>, a token per 2 x 2
patches, <|image_end|> (transformers' MuseGlimmerProcessor.replace_image_token), with the grid of its processor."""

import base64
import io
import pathlib
import sys

import pytest
from PIL import Image

sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1]), str(pathlib.Path(__file__).resolve().parents[2])]

import models  # noqa: E402
import server  # noqa: E402
from tokenizer import Tokenizer  # noqa: E402

GLIMMER = models.of("muse_glimmer")


@pytest.fixture(scope="module")
def model():
    from qjet.checkpoints import GLIMMER
    from qjet.paths import snapshot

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
    pads = GLIMMER.pads(tok)
    patch, _, start, end = pads[:4]
    assert None not in pads
    imgs = server.Images(model, 4194304, model=GLIMMER)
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


def _vllm_indices(total, avg_fps, sampling_fps, max_frames, t=2):
    """vLLM's _sample_video_indices (muse_glimmer.py)."""
    import torch

    n = int(total * sampling_fps / avg_fps)
    n = min(max(t, n), max_frames, total)
    n = max(t, (n // t) * t)
    return torch.linspace(0, total - 1, n, dtype=torch.float64).long().tolist()


@pytest.mark.parametrize("total, fps", [(270, 30.0), (1, 25.0), (3, 30.0), (100, 24.0), (36000, 29.97), (601, 2.0),
                                        (7, 0.5), (9999, 60.0)])
def test_video_plan_frames(model, total, fps):
    import videoproc

    v = GLIMMER.video_processor(model)
    assert isinstance(v, videoproc.GlimmerVideoProcessor) and v.pool == 2
    plan = v.plan(total, fps, 1920, 1080)
    assert list(plan.indices) == _vllm_indices(total, fps, 2.0, 600)
    assert plan.times == tuple(plan.indices[k] / fps for k in range(0, len(plan.indices), 2))
    pairs, gh, gw = plan.grid
    assert pairs == len(plan.indices) // 2 and plan.size == (gw * 14, gh * 14) and plan.resample == 1
    assert gh % 4 == 0 and gw % 4 == 0 and gh * gw // 16 <= 256


def test_video_plan_size(model):
    import imageproc

    v = GLIMMER.video_processor(model)
    for w, h in ((1920, 1080), (1080, 1920), (640, 480), (320, 240), (100, 3000)):
        plan = v.plan(10, 2.0, w, h)
        assert plan.size[::-1] == imageproc.glimmer_size(h, w, 56, 256)  # (height, width)
    assert v.plan(10, 2.0, 1920, 1080).size == (1176, 672)  # (21 x 12 tokens of 56 x 56 pixels: 252 a pair)


def test_video_prompt(model, monkeypatch):
    """<|vid_start|> Time: t.ts <|video|>-rows <|vid_frame_separator|> ... <|vid_end|>, the pairs' spans."""
    import videoproc

    tok = Tokenizer(model)
    pads = GLIMMER.pads(tok)
    assert len(pads) == 7 and None not in pads
    imgs = server.Images(model, 4194304, model=GLIMMER)
    monkeypatch.setattr(imgs, "load", lambda url, kind="image": (b"video", (10, 2.0, 640, 360)))
    msgs = [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "x"}}, {"type": "text", "text": "Hi"}]}]
    ids = tok.prompt_ids(msgs)
    out, spans, srcs, videos = imgs.prepare(ids, server.Images.collect(msgs), pads, tok.encode)
    plan = videos[0][1]
    assert isinstance(imgs.video, videoproc.GlimmerVideoProcessor) and plan.grid[0] == 5
    k = ids.index(pads[1])
    assert out[:k] == ids[:k] and out[k] == pads[4]
    pos = k + 1
    for g, (start, gh, gw) in enumerate(spans):
        stamp = tok.encode(f"Time: {plan.times[g]:.1f}s")
        assert out[pos:pos + len(stamp)] == stamp and start == pos + len(stamp)
        assert (gh, gw) == (plan.grid[1] // 4, plan.grid[2] // 4)
        assert all(t >= 202048 for t in out[start:start + gh * gw])
        pos = start + gh * gw
        assert out[pos] == (pads[5] if g < len(spans) - 1 else pads[6])
        pos += 1
        assert srcs[g] == ("video", 0, g, (127.5,) * 6)
    assert out[pos:] == ids[k + 1:]
