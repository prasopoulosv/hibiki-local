"""Preserve Windows console modes around the optional terminal dashboard."""

from contextlib import contextmanager
import os


def _capture_modes():
    if os.name != "nt":
        return None, []
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetStdHandle.argtypes = [wintypes.DWORD]
    kernel.GetStdHandle.restype = wintypes.HANDLE
    kernel.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetConsoleMode.restype = wintypes.BOOL
    kernel.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.SetConsoleMode.restype = wintypes.BOOL
    saved = []
    for identifier in (-10, -11, -12):  # stdin, stdout, stderr
        handle = kernel.GetStdHandle(identifier)
        mode = wintypes.DWORD()
        if kernel.GetConsoleMode(handle, ctypes.byref(mode)):
            saved.append((handle, mode.value))
    return kernel, saved


@contextmanager
def preserve_console_modes():
    """Restore captured modes even after Ctrl+C; redirected handles are skipped.

    Textual owns escape sequences and its normal driver cleanup. This outer
    guard also covers interruption of the optional uv bootstrap process.
    """
    kernel, saved = _capture_modes()
    try:
        yield
    finally:
        for handle, mode in saved:
            kernel.SetConsoleMode(handle, mode)
