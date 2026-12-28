"""Opening pictures of any kind."""
from __future__ import annotations

import io
import os
import re
import threading
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from . import _meta

ENOUGH = 480  # the shorter side stays at least this long when a JPEG is opened at a fraction of its size
BIGGEST = 1 << 30  # pixels
NO_HEIC = 'HEIC photos need one more package: pip install "thiswayup[heic]"'


class Unreadable(ValueError):
    """The file is missing, damaged, or not a picture that can be opened."""


def is_path(image) -> bool:
    return isinstance(image, (str, os.PathLike))


def is_bytes(image) -> bool:
    return isinstance(image, (bytes, bytearray, memoryview))


def is_pil(image) -> bool:
    return hasattr(image, "convert") and hasattr(image, "getbands")


def read(path) -> bytes:
    path = Path(path)
    try:
        if path.exists() and not path.is_file():
            raise Unreadable(f"not a file: {os.fspath(path)!r}")
        return path.read_bytes()
    except (OSError, ValueError) as e:  # ValueError: a name with a zero byte in it
        raise Unreadable(f"cannot read {os.fspath(path)!r}: {getattr(e, 'strerror', None) or e}") from e


class _Room:
    """Lets only so many bytes of pixels be open at the same time, so that big pictures don't fill the memory together."""

    LIMIT = 1_000_000_000

    def __init__(self):
        self.used, self.free = 0, threading.Condition()

    @contextmanager
    def __call__(self, n: int):
        n = min(n, self.LIMIT)
        with self.free:
            self.free.wait_for(lambda: self.used + n <= self.LIMIT)
            self.used += n
        try:
            yield
        finally:
            with self.free:
                self.used -= n
                self.free.notify_all()


room = _Room()


def weight(b: bytes) -> int:
    """About how many bytes this file's pixels take once it is open."""
    k = _meta.kind(b)
    if k == "jpeg" and _meta.jpeg_size(b):
        w, h = _meta.jpeg_size(b)
        return w * h * 3
    if k == "png" and len(b) > 26:
        w, h = int.from_bytes(b[16:20], "big"), int.from_bytes(b[20:24], "big")
        return w * h * (1 if b[25] == 0 else 4) * (2 if b[24] == 16 else 1)
    if k == "webp" and len(b) > 30:
        if b[12:16] == b"VP8X":
            w, h = 1 + int.from_bytes(b[24:27], "little"), 1 + int.from_bytes(b[27:30], "little")
        elif b[12:16] == b"VP8L":
            v = int.from_bytes(b[21:25], "little")
            w, h = 1 + (v & 0x3FFF), 1 + (v >> 14 & 0x3FFF)
        else:
            w, h = int.from_bytes(b[26:28], "little") & 0x3FFF, int.from_bytes(b[28:30], "little") & 0x3FFF
        return w * h * 4
    if k == "heic":  # the sizes of the picture and of the tiles it is made of; 5: the decoder needs some room as well
        sizes = [int.from_bytes(m[1], "big") * int.from_bytes(m[2], "big") for m in re.finditer(rb"ispe\0{4}(.{4})(.{4})", b[:1_000_000], re.DOTALL)]
        if sizes:
            return max(sizes) * 5
    return max(60 * len(b), 60_000_000)


def _heic(b: bytes) -> np.ndarray:
    """An iPhone photo as it should be shown, blue first. OpenCV cannot open these, so this needs one more package."""
    try:
        import pi_heif as heif
    except ImportError:
        try:
            import pillow_heif as heif
        except ImportError:
            raise Unreadable(NO_HEIC) from None
    try:
        f = heif.open_heif(io.BytesIO(b))
        g = np.asarray(f)[:, : f.size[0]]  # rows can be padded
        # The pixels belong to f and go when it goes, so this makes a copy while f is still here.
        g = g.copy() if g.ndim == 2 else cv2.cvtColor(np.ascontiguousarray(g), cv2.COLOR_RGB2BGR if g.shape[2] == 3 else cv2.COLOR_RGBA2BGRA)
        del f
    except Exception as e:  # damaged files raise all sorts
        raise Unreadable("not a picture that can be opened") from e
    return g


def decode(b: bytes, small: bool) -> np.ndarray:
    """The picture as it should be shown (its orientation tag is obeyed): h x w x 1, 3 or 4 bytes, blue first."""
    kind = _meta.kind(b)
    if kind == "heic":
        g = _heic(b)
        g = g if g.dtype == np.uint8 else _to_bytes(g)
        return g if g.ndim == 3 else g[:, :, None]
    flag, tag = cv2.IMREAD_COLOR, 1
    if kind in ("jpeg", "png"):  # turning files depends on this tag, so it is read in one place only
        tag = _meta.orientation(b)
    size = _meta.jpeg_size(b) if kind == "jpeg" else None
    if size and small:
        shrink = next((k for k in (8, 4, 2) if min(size) // k >= ENOUGH), 1)
        flag = {1: flag, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}[shrink]
    if kind in ("jpeg", "png"):
        flag |= cv2.IMREAD_IGNORE_ORIENTATION
    clear = _meta.has_transparency(b, kind)
    try:
        if clear and kind == "png":
            g = _meta.png_pixels(b)
        else:
            g = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED if clear else flag) if len(b) else None
    except cv2.error:
        g = None
    if g is None or g.size == 0:
        raise Unreadable("not a picture that can be opened")
    if g.dtype != np.uint8:
        g = _to_bytes(g)
    if g.ndim == 2:
        g = g[:, :, None]
    return np.ascontiguousarray(_meta.apply_orientation(g, tag))


def _to_bytes(g: np.ndarray) -> np.ndarray:
    if g.dtype == np.uint16:
        return cv2.convertScaleAbs(g.astype(np.uint16, copy=False), alpha=1 / 257).reshape(g.shape)
    if g.dtype.kind == "f":
        g = np.nan_to_num(g.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    some = g.reshape(-1)[:: g.size // 1_000_000 + 1]
    most = float(np.percentile(some, 99.9))  # a few pixels that are too bright don't change what the numbers mean
    top = next((s for s in ((1.0, 255.0, 65535.0) if g.dtype.kind == "f" else (255.0, 65535.0)) if most <= s), most)
    return (np.clip(g.astype(np.float32) / top, 0, 1) * 255 + 0.5).astype(np.uint8)


def pil_shown(image):
    """A PIL picture the way it should be shown. Its orientation tag is carried out and removed."""
    from PIL import ImageOps

    return ImageOps.exif_transpose(image)


def pixels(image, small: bool = True) -> tuple[np.ndarray, bool]:
    """Any picture as h x w x c bytes, and whether blue comes first."""
    if is_path(image):
        image = read(image)
    if is_bytes(image):
        return decode(bytes(image), small), True
    if is_pil(image):
        image = pil_shown(image)
        if image.mode not in ("I", "F") and not image.mode.startswith("I;"):
            image = image.convert("RGBA" if "A" in image.getbands() or "transparency" in getattr(image, "info", {}) else "RGB")
    try:
        g = np.asarray(image)
    except Exception as e:
        raise Unreadable(f"not a picture: {type(image).__name__}") from e
    if g.dtype.kind not in "uif" or g.ndim not in (2, 3) or g.size == 0 or (g.ndim == 3 and g.shape[2] not in (1, 3, 4)):
        raise Unreadable(f"expected a height x width (x 1, 3 or 4) array of numbers, got shape {g.shape} of {g.dtype}")
    if g.shape[0] * g.shape[1] > BIGGEST:
        raise Unreadable(f"too big: {g.shape[1]} x {g.shape[0]}")
    if g.dtype != np.uint8:
        g = _to_bytes(g)
    return np.ascontiguousarray(g if g.ndim == 3 else g[:, :, None]), False
