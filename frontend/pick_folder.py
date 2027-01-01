"""The system's dialog to choose a folder, for the configurator's page (a browser does not tell a page the path of a
folder chosen in it): Explorer's on Windows, zenity's or kdialog's on a Linux desktop.

    python frontend/pick_folder.py [FOLDER]      opens it at FOLDER and prints {"path": "..."} (null: cancelled)

The configurator runs it as a process of its own, so that nothing of the dialog (the shell's extensions, a crash)
touches it."""

import json
import os
import pathlib
import shutil
import subprocess
import sys

TITLE = "Folder for the models"


def linux_command(start, which=shutil.which, environ=os.environ):
    """The command of this desktop's dialog, or None (no display, as in a container, or no such program)."""
    if not (environ.get("DISPLAY") or environ.get("WAYLAND_DISPLAY")):
        return None
    if which("zenity"):
        return ["zenity", "--file-selection", "--directory", f"--title={TITLE}", *([f"--filename={start}/"] if start else [])]
    if which("kdialog"):
        return ["kdialog", "--title", TITLE, "--getexistingdirectory", start or str(pathlib.Path.home())]
    return None


def available():
    return os.name == "nt" or linux_command(None) is not None


def nearest(folder):
    """The folder if it exists, else the nearest one above it that does (None: none given)."""
    if not folder:
        return None
    p = pathlib.Path(folder).expanduser()
    while not p.is_dir() and p != p.parent:
        p = p.parent
    return str(p) if p.is_dir() else None


def pick_windows(start):
    """IFileOpenDialog with FOS_PICKFOLDERS (the dialog of Explorer), through its COM table."""
    import ctypes
    from ctypes import wintypes as w

    ole32, shell32, user32 = ctypes.OleDLL("ole32"), ctypes.OleDLL("shell32"), ctypes.WinDLL("user32")
    HRESULT, PTR = ctypes.c_long, ctypes.c_void_p
    CANCELLED = -2147023673  # HRESULT_FROM_WIN32(ERROR_CANCELLED)

    class GUID(ctypes.Structure):
        _fields_ = [("bytes", ctypes.c_ubyte * 16)]

        def __init__(self, text):
            import uuid
            super().__init__((ctypes.c_ubyte * 16)(*uuid.UUID(text).bytes_le))

    def method(this, index, *types):
        """Method `index` of a COM object's table; a failure raises OSError."""
        table = ctypes.cast(ctypes.cast(this, ctypes.POINTER(PTR))[0], ctypes.POINTER(PTR))
        f = ctypes.WINFUNCTYPE(HRESULT, PTR, *types)(table[index])

        def call(*args):
            hr = f(this, *args)
            if hr < 0:
                raise OSError(hr, f"the folder dialog failed (0x{hr & 0xffffffff:08x})")
        return call

    user32.GetForegroundWindow.restype = w.HWND
    owner = user32.GetForegroundWindow()  # (the page's window, just clicked: the dialog opens in front of it)
    try:
        user32.SetProcessDpiAwarenessContext(PTR(-4))  # (per monitor: sharp text)
    except (AttributeError, OSError):
        pass
    ole32.CoInitializeEx(None, 2)  # (apartment-threaded)
    dialog = PTR()
    ole32.CoCreateInstance(ctypes.byref(GUID("DC1C5A9C-E88A-4dde-A5A1-60F82A20AEF7")), None, 1,
                           ctypes.byref(GUID("d57c7288-d4ad-4768-be02-9d969532d960")), ctypes.byref(dialog))
    options = w.DWORD()
    method(dialog, 10, ctypes.POINTER(w.DWORD))(ctypes.byref(options))        # GetOptions
    method(dialog, 9, w.DWORD)(options.value | 0x20 | 0x40)                   # SetOptions: PICKFOLDERS, FORCEFILESYSTEM
    method(dialog, 17, w.LPCWSTR)(TITLE)                                      # SetTitle
    if start:
        item = PTR()
        try:
            shell32.SHCreateItemFromParsingName(w.LPCWSTR(start), None, ctypes.byref(GUID("43826d1e-e718-42ee-bc55-a1e261c37bfe")),
                                                ctypes.byref(item))
            method(dialog, 12, PTR)(item)                                     # SetFolder
        except OSError:
            pass  # (the dialog opens where it was last)
    try:
        method(dialog, 3, w.HWND)(owner)                                      # Show
    except OSError as e:
        if e.errno == CANCELLED:
            return None
        raise
    item, name = PTR(), PTR()
    method(dialog, 20, ctypes.POINTER(PTR))(ctypes.byref(item))               # GetResult
    method(item, 5, ctypes.c_uint, ctypes.POINTER(PTR))(0x80058000, ctypes.byref(name))  # GetDisplayName: the path
    path = ctypes.wstring_at(name.value)
    ole32.CoTaskMemFree.restype = None
    ole32.CoTaskMemFree(name)
    return path


def pick(start):
    if os.name == "nt":
        return pick_windows(start)
    command = linux_command(start)
    if command is None:
        raise OSError("no dialog to choose a folder on this system")
    p = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    return p.stdout.rstrip("\n") or None if p.returncode == 0 else None


if __name__ == "__main__":
    try:
        answer = {"path": pick(nearest(sys.argv[1] if len(sys.argv) > 1 else None))}
    except OSError as e:
        answer = {"error": e.strerror or str(e)}
    print(json.dumps(answer))
