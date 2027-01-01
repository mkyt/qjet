"""The Docker image (Dockerfile, .dockerignore) and the Windows package (package.ps1) name the files of
reference/qwen27b they copy: every module that the server imports must be among them, or it stops at the start there and
nowhere else."""

import ast
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
REF = ROOT / "reference/qwen27b"


def imported(path):
    """The modules of qwen27b that a file imports, at the top or inside a function."""
    out = set()
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.ImportFrom) and n.module == "qwen27b":
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom) and (n.module or "").startswith("qwen27b."):
            out.add(n.module.split(".")[1])
        elif isinstance(n, ast.ImportFrom) and n.level == 1 and path.parent == REF:
            out |= {n.module.split(".")[0]} if n.module else {a.name for a in n.names}
        elif isinstance(n, ast.Import):
            out |= {a.name.split(".")[1] for a in n.names if a.name.startswith("qwen27b.")}
    return {m for m in out if (REF / f"{m}.py").exists()}


def needed():
    todo = [p for d in ("frontend", "engine/python") for p in (ROOT / d).rglob("*.py") if "tests" not in p.parts]
    todo += [ROOT / "scripts/download_weights.py", ROOT / "scripts/windows/start_package.py"]
    mods = set()
    while todo:
        new = imported(todo.pop()) - mods
        mods |= new
        todo += [REF / f"{m}.py" for m in new]
    return mods


def test_the_image_and_the_package_have_every_module():
    mods = needed()
    assert {"paths", "drafters", "ggufmeta"} <= mods
    image, context = (set(re.findall(r"reference/qwen27b/(\w+)\.py", (ROOT / f).read_text(encoding="utf-8")))
                      for f in ("Dockerfile", ".dockerignore"))
    line = next(l for l in (ROOT / "scripts/windows/package.ps1").read_text(encoding="utf-8").splitlines()
                if "reference\\qwen27b\\$f" in l)
    package = set(re.findall(r'"(\w+)\.py"', line))
    assert not mods - image, "missing in the Dockerfile"
    assert not image - context, "missing in .dockerignore"
    assert not mods - package, "missing in package.ps1"
