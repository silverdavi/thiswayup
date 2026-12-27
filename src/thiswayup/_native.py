"""Thin wrapper over the C engine."""
from __future__ import annotations

import ctypes
import threading
from pathlib import Path

import numpy as np

from . import _engine

SIDE, ANGLES = 224, 120
_L = ctypes.CDLL(_engine.__file__)
_I, _V = ctypes.c_int, ctypes.c_void_p
for _name, _res, _args in (
    ("net_new", _V, [ctypes.c_char_p, ctypes.c_int64, _I]),
    ("net_free", None, [_V]),
    ("net_room", _I, []),
    ("net_run", None, [_V, _V, _V, _V]),
    ("net_view", _I, [_V, _I, _I, _I, _I, _V, _V]),
):
    getattr(_L, _name).restype, getattr(_L, _name).argtypes = _res, _args


class Net:
    def __init__(self, fast: bool = True):
        b = Path(__file__).with_name("net.bin").read_bytes()
        self._p = _L.net_new(b, len(b), fast)
        if not self._p:
            raise RuntimeError("thiswayup: net.bin is damaged, or there is no memory left. Try installing again.")

    def __del__(self, free=_L.net_free):  # kept here, because `_L` may be gone already when Python closes
        if getattr(self, "_p", None):
            free(self._p)
            self._p = None

    def __call__(self, view: np.ndarray) -> np.ndarray:
        """120 scores for one view: one per 3 degrees, from -45 to 315 anticlockwise."""
        room = getattr(_mine, "room", None)
        if room is None:
            room = _mine.room = np.empty(_L.net_room(), np.float32)
        out = np.empty(ANGLES, np.float32)
        _L.net_run(self._p, view.ctypes.data, room.ctypes.data, out.ctypes.data)
        return out


_mine = threading.local()  # each thread has its own scratch memory
_lock, _net = threading.Lock(), None


def net() -> Net:
    global _net
    if _net is None:
        with _lock:
            _net = _net or Net()
    return _net


def view(px: np.ndarray, box, bgr: bool) -> np.ndarray:
    """Part of a picture (h x w x 1, 3 or 4 bytes) as the network sees it. box: left, top, width, height."""
    out, box = np.empty((SIDE, SIDE, 3), np.float32), np.array(box, np.float64)
    if not _L.net_view(px.ctypes.data, px.shape[1], px.shape[0], px.shape[2], bgr, box.ctypes.data, out.ctypes.data):
        raise MemoryError("not enough memory to look at this picture")
    return out
