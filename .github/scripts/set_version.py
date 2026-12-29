"""Gives a built Windows package a release's version: writes qjet-VERSION-windows-x64.zip with app/VERSION replaced
(update.ps1 compares it with the release's tag) and every other file as it is.

    python set_version.py PACKAGE.zip VERSION OUT_DIR
"""

import pathlib
import sys
import zipfile

NAME = "qjet-windows-x64/app/VERSION"


def contents(z):
    return [(i.filename, i.CRC, i.file_size) for i in z.infolist() if i.filename != NAME]


def main(src, version, out):
    dst = pathlib.Path(out) / f"qjet-{version}-windows-x64.zip"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src) as a:
        built = a.read(NAME).decode()
        with zipfile.ZipFile(dst, "w") as b:
            for i in a.infolist():
                data = version.encode() if i.filename == NAME else a.read(i)
                b.writestr(i, data, zipfile.ZIP_STORED if i.is_dir() else zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(dst) as b:
            if b.testzip() or contents(a) != contents(b) or b.read(NAME) != version.encode():
                sys.exit(f"{dst}: not the files of {src}")
    print(f"{dst}: {built} -> {version}")


if __name__ == "__main__":
    main(*sys.argv[1:])
