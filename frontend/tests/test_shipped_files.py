"""The Docker image (Dockerfile, .dockerignore) and the Windows package (package.ps1) have the directories the server
imports from, and what they ship needs none of the PyTorch references (reference/), which they do not have: an import
that is missing there stops the server at its start, and nowhere else."""

import ast
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
SHIPPED = ("frontend", "engine/python", "qjet")
REFERENCE = {p.name if p.is_dir() else p.stem for p in (ROOT / "reference").iterdir() if p.is_dir() or p.suffix == ".py"}


def imported(path):
    """The top-level modules that a file imports, at the top or inside a function."""
    out = set()
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.ImportFrom) and n.module and not n.level:
            out.add(n.module.split(".")[0])
        elif isinstance(n, ast.Import):
            out |= {a.name.split(".")[0] for a in n.names}
    return out


def test_the_image_and_the_package_have_the_directories():
    text = {f: (ROOT / f).read_text(encoding="utf-8") for f in ("Dockerfile", ".dockerignore", "scripts/windows/package.ps1")}
    dirs = next(l for l in text["scripts/windows/package.ps1"].splitlines() if l.startswith("foreach ($d in "))
    for d in SHIPPED:
        assert re.search(rf"^COPY {d} {d}$", text["Dockerfile"], re.M), f"{d} is missing in the Dockerfile"
        assert any(l in (f"!{d}/", f"!{d.split('/')[0]}/") for l in text[".dockerignore"].splitlines()), \
            f"{d} is missing in .dockerignore"
        assert f'"{d}"'.replace("/", "\\") in dirs, f"{d} is missing in package.ps1"


def test_what_is_shipped_needs_no_reference():
    files = [p for d in SHIPPED for p in (ROOT / d).rglob("*.py") if "tests" not in p.parts]
    files += [ROOT / "scripts/download_weights.py", ROOT / "scripts/windows/start_package.py"]
    assert {"formats", "qwen27b", "golden"} <= REFERENCE and any("qjet" in imported(p) for p in files)
    for p in files:
        assert not imported(p) & (REFERENCE | {"torch"}), p.relative_to(ROOT)
