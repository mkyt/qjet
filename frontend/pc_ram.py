"""The RAM of the PC the server runs on: how much, whose (Windows, WSL2, Linux), and why it is too little. Standard library
only: the configurator imports it."""

import math
import os
import pathlib

WSL_HINT = 'By default WSL2 gets half of the PC\'s RAM: raise "memory" under [wsl2] in %UserProfile%\\.wslconfig, then run "wsl --shutdown"'
# Windows lets the GPU use at most half of the RAM (Task Manager's "Shared GPU memory"), pinned host memory included.
WINDOWS_PINNED = 0.5
# GiB that an idle system keeps for itself
SYSTEM_RAM = {"windows": 5, "wsl": 2, "linux": 2}


def host_memory():
    """(total, available) bytes of host RAM, None where unknown."""
    try:
        info = dict(line.split(":", 1) for line in pathlib.Path("/proc/meminfo").read_text(encoding="ascii").splitlines() if ":" in line)
        return int(info["MemTotal"].split()[0]) * 1024, int(info["MemAvailable"].split()[0]) * 1024
    except (OSError, KeyError, ValueError):
        pass
    if os.name != "nt":
        return None, None
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "avail", "pf_total", "pf_avail", "v_total", "v_avail", "ext")]
    st = Status()
    st.length = ctypes.sizeof(Status)
    return (st.total, st.avail) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)) else (None, None)


def platform():
    """Where the RAM this process sees is: "windows", "wsl" (WSL2's share of the PC's RAM, also in Docker Desktop's
    containers) or "linux"."""
    if os.name == "nt":
        return "windows"
    try:
        kernel = pathlib.Path("/proc/version").read_text(encoding="utf-8", errors="replace").lower()
    except OSError:
        kernel = ""
    return "wsl" if "microsoft" in kernel else "linux"


def ram_hint():
    """What gives more RAM where the server runs besides closing programs, or None."""
    return WSL_HINT if platform() == "wsl" else None


def too_little_ram(need, total, pinned):
    """Why a PC with total GiB of RAM cannot give need GiB of it, pinned of them for the GPU; None: it can. (An idle
    Windows keeps about 5 GiB for itself, Linux 2.)"""
    where = platform()
    if need > total - SYSTEM_RAM[where]:
        has = f"WSL2 has {total:.0f} GiB in all" if where == "wsl" else f"this PC has {total:.0f} GiB"
        return f"needs about {math.ceil(need)} GiB of free host RAM; {has}"
    if where == "windows" and pinned > total * WINDOWS_PINNED:
        return (f"needs about {math.ceil(pinned)} GiB of host RAM that the GPU reads; Windows allows half of the RAM for "
                f"that, {total * WINDOWS_PINNED:.0f} GiB on this PC")
    return None


def shortage(need, pinned, ram):
    """(short, why) of a start that must find need GiB of host RAM free and pins up to `pinned`, with ram = (total,
    available) bytes (None: unknown): "total" (this PC, or its WSL2, has too little), "now" (other programs hold it) or None."""
    total, available = ram
    if total is not None and (why := too_little_ram(need, total / (1 << 30), pinned)):
        return "total", why
    if available is not None and need > available / (1 << 30):
        return "now", f"needs about {math.ceil(need)} GiB of free host RAM; {available / (1 << 30):.0f} GiB are free now"
    return None, None


def at_most(start, full, reserve, total):
    """The GiB a server takes at most: `start` from the beginning, up to `full` with what it allocates as needed, which
    leaves `reserve` GiB of the PC's total (bytes; None: unknown) free."""
    return full if total is None else max(start, min(full, total / (1 << 30) - reserve))
