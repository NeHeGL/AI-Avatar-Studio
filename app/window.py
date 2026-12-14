"""Keep the app window (Edge or Chrome app mode) at one size. The browser has no setting for that, so Windows is told: no sizing border and no
maximize button. A browser tab is left alone: its window title carries the browser's name after ours."""
from __future__ import annotations

import sys
import threading
import time

TITLE = "AI Avatar Studio"
SIZE = (1120, 760)  # at 100% display scaling


def _lock_once(seen: set[int]) -> int:
    """Fix every app window that can still be resized. Returns how many app windows there are."""
    import ctypes
    from ctypes import wintypes

    u = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd, _):
        text, kind = ctypes.create_unicode_buffer(128), ctypes.create_unicode_buffer(64)
        u.GetWindowTextW(hwnd, text, 128)
        u.GetClassNameW(hwnd, kind, 64)
        if text.value == TITLE and kind.value.startswith("Chrome_WidgetWin") and u.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True

    u.EnumWindows(each, 0)
    for hwnd in found:
        if hwnd not in seen:  # the browser remembers the last size, so set it once
            seen.add(hwnd)
            u.ShowWindow(hwnd, 9)  # restore, in case it opened maximized
            old = u.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
            scale = u.GetDpiForWindow(hwnd) / 96
            u.SetWindowPos(hwnd, 0, 0, 0, int(SIZE[0] * scale), int(SIZE[1] * scale), 0x0002 | 0x0004)  # keep place and order
            u.SetThreadDpiAwarenessContext(ctypes.c_void_p(old))
        style = u.GetWindowLongW(hwnd, -16)
        fixed = style & ~(0x00040000 | 0x00010000)  # WS_THICKFRAME, WS_MAXIMIZEBOX
        if fixed != style:
            u.SetWindowLongW(hwnd, -16, fixed)
            u.SetWindowPos(hwnd, 0, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0004 | 0x0020)  # redraw the frame
    return len(found)


def keep_fixed() -> None:
    """Watch for the app window for as long as the program runs (the browser can put the border back)."""
    if sys.platform != "win32":
        return

    def watch() -> None:
        seen: set[int] = set()
        while True:
            try:
                _lock_once(seen)
            except Exception as exc:  # a resizable window is no reason to stop anything
                print(f"[window] could not fix the window size: {exc}", flush=True)
                return
            time.sleep(1)

    threading.Thread(target=watch, daemon=True).start()
