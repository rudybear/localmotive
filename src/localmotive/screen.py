"""Look at what a program really puts on the screen: start it, find its window, capture that area
of the display. Uses the X11 tools `xwininfo` and `import`; nothing here trusts the program's own
buffers or reports."""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path

_LINE = re.compile(r'^\s*(0x[0-9a-f]+) "(.*)": \((.*)\)\s+(\d+)x(\d+)[+-]\d+[+-]\d+\s+\+(-?\d+)\+(-?\d+)')


def find_window(title: str, display: str | None = None) -> tuple[int, int, int, int, int] | None:
    """(id, width, height, x, y) of the largest window with this title, window-manager frames excluded."""
    tree = subprocess.run(["xwininfo", "-root", "-tree"], capture_output=True, text=True,
                          env={**os.environ, "DISPLAY": display} if display else None).stdout
    best = None
    for line in tree.splitlines():
        m = _LINE.match(line)
        if not m or m.group(2) != title or "frames" in m.group(3):
            continue
        w, h = int(m.group(4)), int(m.group(5))
        if best is None or w * h > best[1] * best[2]:
            best = (int(m.group(1), 16), w, h, int(m.group(6)), int(m.group(7)))
    return best


class _ClientMessage(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("serial", ctypes.c_ulong), ("send_event", ctypes.c_int),
                ("display", ctypes.c_void_p), ("window", ctypes.c_ulong), ("message_type", ctypes.c_ulong),
                ("format", ctypes.c_int), ("data", ctypes.c_long * 5), ("pad", ctypes.c_long * 8)]


def raise_window(wid: int) -> None:
    """Ask the window manager to bring the window to the front (_NET_ACTIVE_WINDOW, as a pager would)."""
    name = ctypes.util.find_library("X11")
    if not name:
        return
    x = ctypes.CDLL(name)
    x.XOpenDisplay.restype = ctypes.c_void_p
    x.XInternAtom.restype = ctypes.c_ulong
    x.XInternAtom.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    x.XDefaultRootWindow.restype = ctypes.c_ulong
    x.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
    x.XSendEvent.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_long, ctypes.c_void_p]
    x.XFlush.argtypes = [ctypes.c_void_p]
    x.XCloseDisplay.argtypes = [ctypes.c_void_p]
    d = x.XOpenDisplay(None)
    if not d:
        return
    ev = _ClientMessage(type=33, send_event=1, window=wid, format=32,
                        message_type=x.XInternAtom(d, b"_NET_ACTIVE_WINDOW", 0))
    ev.data[0] = 2
    x.XSendEvent(d, x.XDefaultRootWindow(d), 0, (1 << 20) | (1 << 19), ctypes.byref(ev))
    x.XFlush(d)
    x.XCloseDisplay(d)


def _geometry(wid: int) -> tuple[int, int, int, int] | None:
    out = subprocess.run(["xwininfo", "-id", hex(wid)], capture_output=True, text=True).stdout
    get = lambda key: re.search(key + r":\s+(-?\d+)", out)  # noqa: E731
    m = [get("Width"), get("Height"), get("Absolute upper-left X"), get("Absolute upper-left Y")]
    return tuple(int(x.group(1)) for x in m) if all(m) else None  # type: ignore[return-value]


def _parse_drag(spec: str) -> tuple[float, float, float, float]:
    v = [float(t) for t in spec.replace(" ", "").split(",")]
    if len(v) != 4 or not all(0.0 <= t <= 1.0 for t in v):
        raise ValueError("a drag is x1,y1,x2,y2 as fractions (0..1) of the window's width and height")
    return v[0], v[1], v[2], v[3]


def drag(wid: int, spec: str, button: int = 1, steps: int = 24) -> str:
    """Drag the real mouse pointer inside the window (XTest: the X server sees a real pointer, so the
    program gets exactly what a person's mouse would give it). The pointer is put back afterwards.
    `spec` is x1,y1,x2,y2 in fractions of the window. "" on success."""
    try:
        fx1, fy1, fx2, fy2 = _parse_drag(spec)
    except ValueError as e:
        return str(e)
    n11, ntst = ctypes.util.find_library("X11"), ctypes.util.find_library("Xtst")
    if not (n11 and ntst):
        return "libX11 and libXtst are needed to move the mouse"
    raise_window(wid)
    time.sleep(0.6)
    geo = _geometry(wid)
    if geo is None:
        return f"window {hex(wid)} is gone"
    w, h, x0, y0 = geo
    x, t = ctypes.CDLL(n11), ctypes.CDLL(ntst)
    x.XOpenDisplay.restype = ctypes.c_void_p
    x.XDefaultRootWindow.restype = ctypes.c_ulong
    x.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
    x.XQueryPointer.argtypes = [ctypes.c_void_p, ctypes.c_ulong] + [ctypes.c_void_p] * 7
    for f in (x.XFlush, x.XCloseDisplay):
        f.argtypes = [ctypes.c_void_p]
    t.XTestFakeMotionEvent.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_ulong]
    t.XTestFakeButtonEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
    d = x.XOpenDisplay(None)
    if not d:
        return "cannot open the display"
    r, c = ctypes.c_ulong(), ctypes.c_ulong()
    mask = ctypes.c_uint()
    rx, ry, wx, wy = (ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int())
    x.XQueryPointer(d, x.XDefaultRootWindow(d), ctypes.byref(r), ctypes.byref(c), ctypes.byref(rx),
                    ctypes.byref(ry), ctypes.byref(wx), ctypes.byref(wy), ctypes.byref(mask))

    def move(px: float, py: float) -> None:
        t.XTestFakeMotionEvent(d, -1, int(px), int(py), 0)
        x.XFlush(d)
        time.sleep(0.02)

    # Fractions address pixels inside the window: 1.0 is its last column or row, not the frame beyond it.
    ax, ay, bx, by = x0 + fx1 * (w - 1), y0 + fy1 * (h - 1), x0 + fx2 * (w - 1), y0 + fy2 * (h - 1)
    try:
        move(ax, ay)
        time.sleep(0.15)
        t.XTestFakeButtonEvent(d, button, 1, 0)
        x.XFlush(d)
        time.sleep(0.1)
        for i in range(1, steps + 1):
            move(ax + (bx - ax) * i / steps, ay + (by - ay) * i / steps)
        time.sleep(0.1)
    finally:
        t.XTestFakeButtonEvent(d, button, 0, 0)
        x.XFlush(d)
        time.sleep(0.1)
        move(rx.value, ry.value)
        x.XCloseDisplay(d)
    return ""


def capture_shown(out: Path, wid: int | None = None, title: str | None = None) -> str:
    """Capture what the display shows in an existing window, after bringing it to the front (a window
    that another one covers would otherwise be captured as the covering window). "" on success."""
    if not os.environ.get("DISPLAY"):
        return "no display (DISPLAY is not set)"
    if wid is None:
        found = find_window(title or "")
        if found is None:
            return f"no window titled {title!r}"
        wid = found[0]
    raise_window(wid)
    time.sleep(0.8)
    geo = _geometry(wid)
    if geo is None:
        return f"window {hex(wid)} is gone"
    w, h, x, y = geo
    r = subprocess.run(["import", "-window", "root", "-crop", f"{w}x{h}+{max(x, 0)}+{max(y, 0)}", str(out)],
                       capture_output=True, text=True)
    return "" if r.returncode == 0 and out.exists() else "screen capture failed: " + r.stderr[-300:]


def capture_window(start: str, title: str, out: Path, cwd: Path, settle_s: float = 6.0,
                   drag_spec: str | None = None, button: int = 1) -> str:
    """Start `start`, wait, (drag the mouse in its window,) capture the screen area of the window titled
    `title` into `out`, stop the program. Returns "" on success, else why it could not be done."""
    if not os.environ.get("DISPLAY"):
        return "no display (DISPLAY is not set)"
    if not (shutil.which("xwininfo") and shutil.which("import")):
        return "xwininfo and import (ImageMagick) are needed to look at the screen"
    proc = subprocess.Popen(start, shell=True, cwd=cwd, start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        win, end = None, time.monotonic() + max(settle_s, 1.0) + 20
        while win is None and time.monotonic() < end and proc.poll() is None:
            time.sleep(0.5)
            win = find_window(title)
        if win is None:
            err = (proc.stderr.read()[-400:] if proc.poll() is not None and proc.stderr else "")
            return (f"the program ended (exit {proc.returncode}) without opening a window titled {title!r}. {err}"
                    if proc.poll() is not None else f"no window titled {title!r} appeared")
        raise_window(win[0])
        time.sleep(settle_s)
        if proc.poll() is not None:
            return f"the program ended by itself (exit {proc.returncode}) while its window was being looked at"
        wid, w, h, x, y = find_window(title) or win
        if drag_spec:
            why = drag(wid, drag_spec, button)
            if why:
                return why
            time.sleep(1.5)
            if proc.poll() is not None:
                return f"the program ended (exit {proc.returncode}) when the mouse was dragged in its window"
        raise_window(wid)
        time.sleep(0.7)
        x, y = max(x, 0), max(y, 0)
        r = subprocess.run(["import", "-window", "root", "-crop", f"{w}x{h}+{x}+{y}", str(out)],
                           capture_output=True, text=True)
        return "" if r.returncode == 0 and out.exists() else "screen capture failed: " + r.stderr[-300:]
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(5)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def _x11():
    name = ctypes.util.find_library("X11")
    if not name:
        return None
    x = ctypes.CDLL(name)
    x.XOpenDisplay.restype = ctypes.c_void_p
    x.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x.XDefaultScreen.argtypes = [ctypes.c_void_p]
    x.XIconifyWindow.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int]
    x.XFlush.argtypes = [ctypes.c_void_p]
    x.XCloseDisplay.argtypes = [ctypes.c_void_p]
    return x


def private_display(size: str = "1600x1100", show: bool = False, host: str | None = None):
    """A display of its own for tests and checks: a nested X server (Xephyr) that the programs under
    test draw into and get their mouse and keyboard from. Nothing in it can take the focus or the
    pointer of the desktop it runs on, and nothing on the desktop can cover its windows. Returns
    (process, display name), or None when there is no host display or no Xephyr. `host`: the display
    the nested server's own window goes to (default: $DISPLAY)."""
    host = host or os.environ.get("DISPLAY")
    if not host or not shutil.which("Xephyr"):
        return None
    num = next(n for n in range(20, 200) if not Path(f"/tmp/.X11-unix/X{n}").exists()
               and not Path(f"/tmp/.X{n}-lock").exists())
    title = f"localmotive-display-{num}"
    proc = subprocess.Popen(["Xephyr", f":{num}", "-screen", size, "-ac", "-noreset", "-nolisten", "tcp",
                             "-title", title], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True, env={**os.environ, "DISPLAY": host})
    end = time.monotonic() + 15
    while time.monotonic() < end and not Path(f"/tmp/.X11-unix/X{num}").exists():
        if proc.poll() is not None:
            return None
        time.sleep(0.2)
    if not Path(f"/tmp/.X11-unix/X{num}").exists():
        proc.kill()
        return None
    if not show:                       # keep it out of the owner's way: the nested server draws regardless
        time.sleep(0.8)
        found, x = find_window(title, host), _x11()
        if found and x:
            d = x.XOpenDisplay(host.encode())
            if d:
                x.XIconifyWindow(d, found[0], x.XDefaultScreen(d))
                x.XFlush(d)
                x.XCloseDisplay(d)
    return proc, f":{num}"
