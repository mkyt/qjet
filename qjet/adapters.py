"""LoRA adapters by name (model.lora, QJET_LORA): the files a value stands for, in a repository's listing or downloaded.
One adapter is ORG/NAME[@REVISION][:WHICH][*SCALE], WHICH a folder, a file or a GGUF's quantization of a repository with
several, or a path: PEFT's folder (adapter_config.json, adapter_model.safetensors) or a GGUF adapter. Several are
separated by commas. The engines read the files (engine/src/common/lora.h)."""

import json
import pathlib
import re

from qjet import gguf_names, ggufmeta, paths

WEIGHTS, CONFIG = "adapter_model.safetensors", "adapter_config.json"
NAME = re.compile(r"([\w.-]+/[\w.-]+)(?:@([\w.-]+))?(?::([^:*]+))?")
SCALE = re.compile(r"\*\s*([-+]?(?:\d+\.?\d*|\.\d+))$")
FORM = "ORG/NAME[@REVISION][:FOLDER or FILE][*SCALE], a PEFT adapter's folder or a .gguf file"


class Adapter:
    """One adapter of a value: repo, revision and which (repo None: path), and its scale's text ("" for 1)."""

    def __init__(self, text):
        self.text = text = text.strip()
        m = SCALE.search(text)
        self.scale = m[1] if m else ""
        name = text[:m.start()].rstrip() if m else text
        self.repo = self.revision = self.which = self.path = None
        m = NAME.fullmatch(name)
        if m and not pathlib.Path(name).exists():
            self.repo, self.revision, self.which = m.groups()
            self.which = self.which and self.which.strip("/")
        elif name and "*" not in name and (pathlib.Path(name).is_absolute() or pathlib.Path(name).exists()):
            self.path = pathlib.Path(name)
        else:
            raise ValueError(f"model.lora: {text!r}: {FORM}")

    def files(self):
        """The adapter's directory or .gguf file, downloaded; FileNotFoundError when it is not."""
        if self.path is None:
            missing = f"model.lora: {self.text} is not downloaded (scripts/download_weights.py with the model's weights)"
            try:
                commit = paths.commit_of(self.repo, self.revision, self.which, "lora")
            except FileNotFoundError:
                raise FileNotFoundError(missing) from None
            snap = paths.HF_HUB / f"models--{self.repo.replace('/', '--')}" / "snapshots" / commit
            names = [f.relative_to(snap).as_posix() for f in snap.rglob("*") if f.is_file()] if snap.is_dir() else []
            try:
                got = pick(names, self.which)
            except gguf_names.NotThere:
                raise FileNotFoundError(missing) from None
            return snap / got[0] if got[0].endswith(".gguf") else (snap / got[0]).parent
        p = self.path
        if p.suffix == ".gguf" and p.is_file():
            return p
        d = p.parent if p.name == WEIGHTS else p
        for f in (WEIGHTS, CONFIG):
            if not (d / f).is_file():
                raise FileNotFoundError(f"model.lora: {self.text}: no {f} there")
        return d


def parse(value):
    """The adapters of a value (a string, or None); ValueError for one that is not written as FORM."""
    return [Adapter(t) for t in (value or "").split(",") if t.strip()]


def found_in(names, which=None):
    """The adapters among a repository's files, by what names each after the colon ("": the one at the root): their
    files, [weights, config] or [a .gguf]. Without `which` not the merged models beside a GGUF adapter."""
    found = {}
    for n in sorted(names):
        p = pathlib.PurePosixPath(n)
        if p.name == WEIGHTS and str(p.with_name(CONFIG)) in names:
            found["" if str(p.parent) == "." else str(p.parent)] = [n, str(p.with_name(CONFIG))]
        elif p.suffix == ".gguf" and "mmproj" not in p.name.lower():
            found[n] = [n]
    if which is None and any("lora" in n.lower() for n in found):
        found = {n: f for n, f in found.items() if not n.endswith(".gguf") or "lora" in n.lower()}
    return found


def pick(names, which=None):
    """The files of the adapter `which` among a repository's: [weights, config] or [a .gguf]. Without `which`: the one at
    the root, else the only one. NotThere when there is none, ValueError when the choice is open."""
    found = found_in(names, which)
    if which is None:
        if "" in found or len(found) == 1:
            return found[""] if "" in found else next(iter(found.values()))
        if found:
            raise ValueError("several adapters, name one after a colon: " + ", ".join(found))
        old = any(pathlib.PurePosixPath(n).name == "adapter_model.bin" for n in names)
        raise gguf_names.NotThere(f"no adapter in the repository ({WEIGHTS} with {CONFIG}, or a .gguf file)"
                                + ("; its adapter_model.bin is not read" if old else ""))
    hits = [k for k in found if which in (k, f"{k}/{WEIGHTS}".lstrip("/"))] \
        or [k for k in found if k.endswith(".gguf") and gguf_names.file_tag(k).lower() == which.lower()]
    if len(hits) != 1:
        raise gguf_names.NotThere(f"no adapter {which!r} in the repository (it has: "
                                f"{', '.join(k or WEIGHTS for k in found) or 'none'})")
    return found[hits[0]]


def check_config(text):
    """None, or why the engines do not take an adapter with this adapter_config.json."""
    c = json.loads(text)
    if c.get("peft_type", "LORA") != "LORA" or "r" not in c or "lora_alpha" not in c:
        return f"not a LoRA adapter (peft_type {c.get('peft_type')})"
    for k, what in (("use_dora", "DoRA"), ("fan_in_fan_out", "fan_in_fan_out"), ("lora_bias", "a LoRA with biases"),
                    ("modules_to_save", "an adapter that replaces whole modules (modules_to_save)")):
        if c.get(k):
            return f"{what} is not supported"
    if c.get("bias", "none") != "none":
        return "an adapter with biases is not supported"
    return None


def check_gguf(kv, family):
    """None, or why a GGUF with this metadata is not an adapter of the model `family`."""
    if kv.get("adapter.type") != "lora":
        return "a GGUF that is not a LoRA adapter"
    arch = kv.get("general.architecture")
    if ggufmeta.ARCHS.get(arch) != family:
        return f"an adapter of another model ({arch})"
    return None


def engine_spec(value):
    """What the engines read from QJET_LORA: the files' paths with their scales, separated by semicolons."""
    return ";".join(f"{a.files()}{'*' + a.scale if a.scale else ''}" for a in parse(value))
