"""The checkpoint's image processor without transformers / PyTorch, as transformers 5.18 `Qwen2VLImageProcessorPil`
does it: smart_resize to multiples of patch * merge and the PIL bicubic resize here; the rest (rescale + normalize,
patches in 2x2 merge-block order, each repeated over the temporal patch) on the device from the resized image's
bytes (q27_mm_encode_rgb; reference/qwen27b/vision.py `patchify` is the same on the CPU). The grids are those of the
default torchvision backend too; its resize rounds differently by at most 1 in 255 on a few pixels.
frontend/tests/test_tokenizer.py compares them where transformers is installed.

The grid needs only the image's size, which PIL reads from the header: the server tokenizes with it, and the
engine process decodes and resizes (rgb) only the images it has to encode (not those in a cached prefix).
"""

import array
import io
import itertools
import json
import math
import pathlib
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

RESIZE_STRIPS = 8  # threads of a resize (PIL releases the GIL); the result is that of one resize call
_pool = None


def smart_resize(height, width, factor, min_pixels, max_pixels):
    """(height, width) divisible by factor, with min_pixels..max_pixels pixels and about the same aspect ratio."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


class ImageProcessor:
    """preprocessor_config.json of a model directory."""

    def __init__(self, path):
        c = json.loads((pathlib.Path(path) / "preprocessor_config.json").read_text(encoding="utf-8"))
        self.patch, self.merge, self.temporal = c["patch_size"], c["merge_size"], c["temporal_patch_size"]
        self.min_pixels = c["size"]["shortest_edge"]
        # (transformers fuses rescale into normalize: (x - mean / rescale) / (std / rescale), in float32)
        rescale = c.get("rescale_factor", 1 / 255)
        mean = [_f32(_f32(v) * _f32(1.0 / rescale)) for v in c["image_mean"]]
        std = [_f32(_f32(v) * _f32(1.0 / rescale)) for v in c["image_std"]]
        self.norm = tuple(mean + std)

    def size(self, size, max_pixels):
        """The resized (width, height) of an image of `size` (width, height)."""
        w, h = size
        rh, rw = smart_resize(h, w, self.patch * self.merge, self.min_pixels, max_pixels)
        return rw, rh

    def grid(self, size):
        """The (1, gh, gw) patch grid of a resized (width, height)."""
        return 1, size[1] // self.patch, size[0] // self.patch


class GlimmerImageProcessor:
    """Muse Glimmer's processor_config.json "image_processor" (transformers' MuseGlimmerImageProcessor): the patch grid
    in multiples of patch * merge closest to the image's aspect ratio with at most max_image_tokens merged tokens
    (glimmer_size), a Lanczos resize, (v / 255 - 0.5) / 0.5. The server expands each image's `<|patch|>` to
    `<|image_start|>`, a token per 2 x 2 patches, `<|image_end|>` (MuseGlimmerProcessor.replace_image_token)."""

    resample = "lanczos"

    def __init__(self, path):
        c = json.loads((pathlib.Path(path) / "processor_config.json").read_text(encoding="utf-8"))["image_processor"]
        self.patch, self.merge, self.temporal = c["patch_size"], c["merge_size"], c["temporal_patch_size"]
        self.max_image_tokens = c.get("max_image_tokens", 4096)
        rescale = c.get("rescale_factor", 1 / 255)
        mean = [_f32(_f32(v) * _f32(1.0 / rescale)) for v in c["image_mean"]]
        std = [_f32(_f32(v) * _f32(1.0 / rescale)) for v in c["image_std"]]
        self.norm = tuple(mean + std)

    def size(self, size, max_pixels):
        """The resized (width, height) of an image of `size` (width, height); max_pixels (IMAGE_MAX_PIXELS) lowers
        the checkpoint's token cap."""
        w, h = size
        f = self.patch * self.merge
        rh, rw = glimmer_size(h, w, f, min(self.max_image_tokens, max(1, max_pixels // (f * f))))
        return rw, rh

    def grid(self, size):
        return 1, size[1] // self.patch, size[0] // self.patch


def glimmer_size(height, width, factor, max_tokens):
    """transformers' muse_glimmer smart_resize: (height, width) in multiples of factor, the grid of floor / ceil
    candidates with at most max_tokens cells whose aspect ratio is closest to the image's."""
    ih, iw = height / factor, width / factor
    ratio = iw / ih if ih > 0 else 1.0
    if ih * iw > max_tokens:
        ih = (max_tokens / ratio) ** 0.5
        iw = ih * ratio
    # (the candidates in the order of transformers' list(set(itertools.product(...))), CPython's set of int tuples:
    # its min takes the first of a tie, e.g. 36 x 36 and 37 x 37 of a square image)
    cands = [(a, b) for a, b in set(itertools.product([math.floor(ih), math.ceil(ih)], [math.floor(iw), math.ceil(iw)]))
             if a >= 1 and b >= 1 and a * b <= max_tokens]
    if not cands:
        cands = [(max(1, round(ih)), max(1, round(iw)))]
    a, b = min(cands, key=lambda g: abs(g[0] / g[1] - height / width))
    return a * factor, b * factor


class NemoChonkImageProcessor:
    """mistral_common 2.0's image encoder: at most max_image_size pixels a side, then as many cells of patch * merge pixels
    as cover the image. The engine resizes the image itself (cv2.INTER_AREA on float pixels, which PIL has not), so the
    source has no size. An image's tokens are its cells and one more per line ([IMG_BREAK], [IMG_END] after the last)."""

    def __init__(self, path):
        c = json.loads((pathlib.Path(path) / "preprocessor_config.json").read_text(encoding="utf-8"))
        self.cell, self.max_side = c["patch_size"] * c["merge_size"], c["max_image_size"]
        self.norm = tuple(_f32(v) for v in c["image_mean"] + c["image_std"])

    def cells(self, size, max_pixels):
        """(rows, columns) of cells of an image of `size` (width, height); max_pixels (IMAGE_MAX_PIXELS) shrinks it more."""
        w, h = size
        r = max(h / self.max_side, w / self.max_side)
        if w * h / max(r, 1) ** 2 > max_pixels:
            r = math.sqrt(w * h / max_pixels)
        if r > 1:
            w, h = max(round(w / r), 1), max(round(h / r), 1)
        return (h - 1) // self.cell + 1, (w - 1) // self.cell + 1


def processor(path):
    """The image processor of a model directory: Muse Glimmer's (processor_config.json), NemoChonk's or Qwen's."""
    f = pathlib.Path(path) / "processor_config.json"
    if f.is_file() and json.loads(f.read_text(encoding="utf-8")).get("processor_class") == "MuseGlimmerProcessor":
        return GlimmerImageProcessor(path)
    f = pathlib.Path(path) / "preprocessor_config.json"
    if f.is_file() and json.loads(f.read_text(encoding="utf-8")).get("image_processor_type") == "NemoChonkImageProcessor":
        return NemoChonkImageProcessor(path)
    return ImageProcessor(path)


def rgb_as_is(raw):
    """The image's [height][width][3] uint8 bytes and its (width, height), not resized (NemoChonk)."""
    img = to_rgb(Image.open(io.BytesIO(raw)))
    return img.tobytes(), img.size


def rgb(raw, size, resample="bicubic"):
    """The resized image's [height][width][3] uint8 bytes, from the encoded image `raw` and the resized size
    (resample: bicubic, Qwen's, or lanczos, Muse Glimmer's)."""
    img = to_rgb(Image.open(io.BytesIO(raw)))
    return (resize(img, size, resample) if img.size != tuple(size) else img).tobytes()


def to_rgb(img):
    """img in RGB, transparency on white (as vLLM, and transformers since 5.22; 5.18 drops it). convert("RGB") alone only
    drops the alpha channel, which shows whatever colors an encoder left under the transparent pixels."""
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:  # (info: the tRNS chunk of P, L and RGB PNGs)
        img = img.convert("RGBA")
        white = Image.new("RGB", img.size, (255, 255, 255))
        white.paste(img, mask=img.getchannel("A"))
        return white
    return img.convert("RGB")


def resize(img, size, resample="bicubic"):
    """img.resize(size, BICUBIC or LANCZOS), the same pixels, on RESIZE_STRIPS threads (PIL releases the GIL). PIL resizes
    in two passes, horizontal then vertical, with a uint8 image in between: the horizontal pass runs here on bands
    of rows and the vertical one on bands of columns, each a resize along one axis whose length is the whole
    image's, so its filter coefficients are those of the single call. (Bands of output rows through resize's box
    would not be: the box shifts the filter centers by a rounding error.)"""
    global _pool
    w, h = img.size
    rw, rh = size
    if _pool is None:
        _pool = ThreadPoolExecutor(RESIZE_STRIPS, thread_name_prefix="resize")
    flt = Image.LANCZOS if resample == "lanczos" else Image.BICUBIC
    if rw != w:
        img = _bands(img, h, lambda b, n: b.resize((rw, n), flt), rows=True)
    if rh != h:
        img = _bands(img, rw, lambda b, n: b.resize((n, rh), flt), rows=False)
    return img


def _bands(img, length, f, rows):
    """f(band, its length) over bands of rows (rows) or columns of img, pasted together."""
    n = min(RESIZE_STRIPS, length)
    cuts = [length * i // n for i in range(n + 1)]
    W, H = img.size
    boxes = [(0, a, W, b) if rows else (a, 0, b, H) for a, b in zip(cuts, cuts[1:])]
    parts = list(_pool.map(lambda k: f(img.crop(boxes[k]), cuts[k + 1] - cuts[k]), range(n)))
    out = Image.new("RGB", (parts[0].width, sum(p.height for p in parts)) if rows else (sum(p.width for p in parts),
                                                                                       parts[0].height))
    for (x, y, _, _), part in zip(boxes, parts):
        out.paste(part, (0, y) if rows else (x, 0))
    return out


def _f32(v):
    """v rounded to float32 (the precision of transformers' and the vision tower's arithmetic)."""
    return array.array("f", [v])[0]
