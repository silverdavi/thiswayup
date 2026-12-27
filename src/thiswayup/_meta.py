"""Turning JPEG and PNG files without loss, by editing the file and not the photo.

A JPEG carries a small orientation tag (Exif) that says how to show it. Changing that tag turns the picture without
saving it again. A PNG has no loss when saved again, so its pixels are turned and everything else is carried over.
"""
from __future__ import annotations

import re
import struct
import zlib

import cv2
import numpy as np

# Showing a picture with one of these tags and then turning it a quarter clockwise is the same as showing it with the next.
_NEXT = {1: 6, 6: 3, 3: 8, 8: 1, 2: 7, 7: 4, 4: 5, 5: 2}
_FRAMES = {*range(0xC0, 0xD0)} - {0xC4, 0xC8, 0xCC}
_PNG = b"\x89PNG\r\n\x1a\n"


class CannotTurn(ValueError):
    """This file cannot be turned without loss."""


def then_turn(tag: int, turn: int) -> int:
    for _ in range(turn // 90 % 4):
        tag = _NEXT[tag]
    return tag


def kind(b: bytes) -> str:
    if b[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if b[:8] == _PNG:
        return "png"
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return "webp"
    if b[4:8] == b"ftyp" and b[8:12] in (b"heic", b"heix", b"hevc", b"heim", b"heis", b"hevm", b"hevs", b"mif1", b"msf1") and b"avif" not in b[8:64]:
        return "heic"
    return ""


# ---- JPEG ----


def _segments(b: bytes):
    """(marker, start of the contents, end) for everything before the picture data."""
    i = 2
    while i + 4 <= len(b):
        if b[i] != 0xFF:
            return
        m = b[i + 1]
        if m == 0xFF:  # padding
            i += 1
            continue
        if m == 1 or 0xD0 <= m <= 0xD7:  # no contents
            i += 2
            continue
        n = b[i + 2] << 8 | b[i + 3]
        if m in (0xD9, 0xDA) or n < 2 or i + 2 + n > len(b):
            return
        yield m, i + 4, i + 2 + n
        i += 2 + n


def jpeg_size(b: bytes) -> tuple[int, int] | None:
    """Width and height as stored."""
    for m, a, z in _segments(b):
        if m in _FRAMES and z - a >= 5:
            h, w = struct.unpack_from(">HH", b, a + 1)
            return (w, h) if w and h else None
    return None


def _exifs(b: bytes) -> list[tuple[int, int]]:
    """Where each Exif block starts and ends."""
    return [(a + 6, z) for m, a, z in _segments(b) if m == 0xE1 and b[a : a + 6] == b"Exif\0\0"]


def _first_list(t: bytes):
    """A TIFF block's byte order, where its first list starts, and how many entries it has. None if it is damaged."""
    if len(t) < 14 or t[:4] not in (b"II*\0", b"MM\0*"):
        return None
    e = "<" if t[:1] == b"I" else ">"
    at = struct.unpack_from(e + "I", t, 4)[0]
    if at < 8 or at + 2 > len(t):
        return None
    return e, at, struct.unpack_from(e + "H", t, at)[0]


def _find_tag(t: bytes) -> tuple[str, int, int] | None:
    """Byte order, where the orientation's entry is, and its value (1 to 8). Forgives what other programs forgive."""
    got = _first_list(t)
    if got:
        e, at, n = got
        for p in range(at + 2, min(at + 2 + 12 * n, len(t) - 11), 12):
            tag, form, count = struct.unpack_from(e + "HHI", t, p)
            if tag == 0x0112 and count >= 1 and form in (1, 3, 4):
                v = struct.unpack_from(e + {1: "B", 3: "H", 4: "I"}[form], t, p + 8)[0]
                return (e, p, v) if 1 <= v <= 8 else (e, p, 1)
    return None


def _png_exif(b: bytes) -> bytes:
    return next((d for n, d in _chunks(b) if n == b"eXIf"), b"")


def orientation(b: bytes) -> int:
    """1 to 8: how a JPEG or PNG wants to be shown."""
    k = kind(b)
    blocks = [b[a:z] for a, z in _exifs(b)] if k == "jpeg" else [_png_exif(b)] if k == "png" else []
    return next((got[2] for got in map(_find_tag, blocks) if got), 1)


def _with_tag(t: bytes, value: int) -> bytes | None:
    """A TIFF block with the orientation set. Nothing that is already in it moves."""
    got = _find_tag(t)
    if got:
        e, p, _ = got
        return t[:p] + struct.pack(e + "HHIHH", 0x0112, 3, 1, value, 0) + t[p + 12 :]
    got = _first_list(t)
    if not got or got[1] + 2 + 12 * got[2] > len(t):
        return None
    e, at, n = got  # write a longer copy of the first list at the end, and point to it
    entries = [t[at + 2 + 12 * k : at + 14 + 12 * k] for k in range(n)]
    entries = [x for x in entries if struct.unpack_from(e + "H", x)[0] != 0x0112]
    entries.append(struct.pack(e + "HHIHH", 0x0112, 3, 1, value, 0))
    entries.sort(key=lambda x: struct.unpack_from(e + "H", x)[0])
    rest = t[at + 2 + 12 * n : at + 6 + 12 * n].ljust(4, b"\0")
    t += b"\0" * (len(t) % 2)
    return t[:4] + struct.pack(e + "I", len(t)) + t[8:] + struct.pack(e + "H", len(entries)) + b"".join(entries) + rest


def _new_exif(value: int) -> bytes:
    return b"MM\0*\0\0\0\x08" + struct.pack(">HHHIHHI", 1, 0x0112, 3, 1, value, 0, 0)


def _segment(marker: int, contents: bytes) -> bytes:
    if len(contents) > 65533:
        raise CannotTurn("no room left for the orientation tag in this JPEG")
    return struct.pack(">BBH", 0xFF, marker, len(contents) + 2) + contents


def _more_pictures(b: bytes) -> int | None:
    """Where the list of further pictures in this file (MPF) starts, if there is one."""
    return next((a for m, a, _ in _segments(b) if m == 0xE2 and b[a : a + 4] == b"MPF\0"), None)


def set_orientation(b: bytes, value: int) -> bytes:
    """The same JPEG with another orientation tag."""
    if not jpeg_size(b):
        raise CannotTurn("this JPEG is damaged")
    where = _exifs(b)
    if where:
        tagged = [w for w in where if _find_tag(b[w[0] : w[1]])]
        for a, z in tagged or where[:1]:  # setting a tag that is there never changes the length
            t = _with_tag(b[a:z], value)
            if t is None:
                raise CannotTurn("the Exif data in this JPEG is damaged")
            more = _more_pictures(b)
            if len(t) != z - a and more is not None and more < a:
                raise CannotTurn("the notes in this JPEG are in an unusual order, and its second picture would get lost")
            b = b[: a - 10] + _segment(0xE1, b"Exif\0\0" + t) + b[z:]
    else:
        at = _after_jfif(b)
        b = b[:at] + _segment(0xE1, b"Exif\0\0" + _new_exif(value)) + b[at:]
    for m, a, z in _segments(b):  # some photo programs keep a second copy of the tag
        if m == 0xE1 and b[a : a + 28] == b"http://ns.adobe.com/xap/1.0/":
            new = re.sub(rb"(tiff:Orientation(?:\s*=\s*[\"']|>))[1-8]", rb"\g<1>%d" % value, b[a:z])
            b = b[:a] + new + b[z:]
    return b


def _after_jfif(b: bytes) -> int:
    at = 2
    for m, _, z in _segments(b):
        if m != 0xE0:
            break
        at = z  # the JFIF header wants to come first
    return at


def _end(b: bytes) -> int:
    """Where the first picture in a JPEG file ends."""
    i = max((z for _, _, z in _segments(b)), default=2)
    while True:
        i = b.find(b"\xff", i)
        if i < 0 or i + 1 >= len(b):
            return len(b)
        m = b[i + 1]
        if m == 0xD9:
            return i + 2
        if m in (0x00, 0x01, 0xFF) or 0xD0 <= m <= 0xD7:
            i += 1 if m == 0xFF else 2
        else:  # the start of another pass over the picture, or a table for it
            i += 2 + int.from_bytes(b[i + 2 : i + 4], "big")


def resave(b: bytes, change) -> bytes:
    """A JPEG with its pixels changed. Everything around the picture stays; what could not stay right is refused."""
    frame = next((a for m, a, z in _segments(b) if m in _FRAMES and z - a >= 6), None)
    if frame is None:
        raise CannotTurn("this JPEG is damaged")
    if b[frame + 5] not in (1, 3):
        raise CannotTurn("JPEGs in print colours (CMYK) cannot be straightened")
    if _more_pictures(b) is not None:
        raise CannotTurn("this JPEG holds a second picture that straightening would lose; use upright() for the pixels")
    try:
        g = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if g is None:
            raise CannotTurn("this JPEG cannot be opened")
        ok, new = cv2.imencode(".jpg", change(apply_orientation(g, orientation(b))), [cv2.IMWRITE_JPEG_QUALITY, 95])
    except cv2.error as e:
        raise CannotTurn("this JPEG is too big to be saved again") from e
    if not ok:
        raise CannotTurn("this JPEG cannot be saved again")
    new, keep, dots = new.tobytes(), b"", None
    for m, a, z in _segments(b):
        if m == 0xE0 and b[a : a + 5] == b"JFIF\0" and z - a >= 14:
            dots = b[a + 7 : a + 12]
        elif m == 0xE1 and b[a : a + 6] == b"Exif\0\0":
            keep += _segment(m, b"Exif\0\0" + _without_thumbnail(b[a + 6 : z]))
        elif m == 0xFE or 0xE1 <= m <= 0xEF and m != 0xEE:  # 0xEE says how the old pixels were stored
            keep += _segment(m, b[a:z])
    if dots and new[6:11] == b"JFIF\0":
        new = new[:13] + dots + new[18:]  # dots per inch
    at = _after_jfif(new)
    out = new[:at] + keep + new[at:]
    return (set_orientation(out, 1) if _exifs(out) else out) + b[_end(b) :]  # phones put short films after the picture


def _without_thumbnail(t: bytes) -> bytes:
    """The small copy inside the Exif data would still show the old picture."""
    got = _first_list(t)
    if got:
        p = got[1] + 2 + 12 * got[2]
        if p + 4 <= len(t):
            return t[:p] + b"\0\0\0\0" + t[p + 4 :]
    return t


# ---- PNG ----


def _chunks(b: bytes):
    i = 8
    while i + 12 <= len(b):
        n = int.from_bytes(b[i : i + 4], "big")
        if i + 12 + n > len(b):
            return
        yield b[i + 4 : i + 8], b[i + 8 : i + 8 + n]
        i += 12 + n
        if b[i - 8 - n : i - 4 - n] == b"IEND":
            return


def _chunk(name: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))


def has_transparency(b: bytes, kind: str) -> bool:
    if kind == "png":
        for name, data in _chunks(b):
            if name == b"IHDR" and len(data) == 13 and data[9] in (4, 6):
                return True
            if name == b"tRNS":
                return True
            if name == b"IDAT":
                break
    if kind == "webp":
        return (b[12:16] == b"VP8X" and len(b) > 20 and bool(b[20] & 16)) or (b[12:16] == b"VP8L" and len(b) > 24 and bool(b[24] & 16))
    return False


def spin(g: np.ndarray, turn: int) -> np.ndarray:
    """Turned clockwise."""
    return np.ascontiguousarray(np.rot90(g, -(turn // 90)))


def apply_orientation(g: np.ndarray, tag: int) -> np.ndarray:
    if tag in (2, 7, 4, 5):
        g = g[:, ::-1]
    return spin(g, {1: 0, 6: 90, 3: 180, 8: 270, 2: 0, 7: 90, 4: 180, 5: 270}[tag])


# The last letter of a PNG chunk's name says whether it stays true when the pixels change (small) or may not (capital).
_STILL_TRUE = {b"cHRM", b"gAMA", b"iCCP", b"sBIT", b"sRGB", b"cICP", b"mDCV", b"cLLI", b"sPLT", b"bKGD", b"tIME", b"caBX"}
_NOT_NEEDED = {b"IHDR", b"PLTE", b"tRNS", b"IDAT", b"IEND", b"hIST", b"iDOT", b"oFFs", b"orNT"}  # about how the old pixels were stored


def png_pixels(b: bytes) -> np.ndarray | None:
    """As stored, blue first. A grey that stands for `transparent` is turned into real transparency."""
    try:
        g = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
    except cv2.error:
        return None
    key = _grey_key(b) if g is not None and g.ndim == 2 else None
    if key is None:
        return g
    full = np.iinfo(g.dtype).max
    return np.dstack([g, g, g, np.where(g == key, 0, full).astype(g.dtype)])


def _grey_key(b: bytes) -> int | None:
    """The grey that means `transparent`, on the scale OpenCV opens the picture with."""
    d = dict(_chunks(b))
    head, key = d.get(b"IHDR", b""), d.get(b"tRNS", b"")
    if len(head) != 13 or head[9] != 0 or len(key) != 2:
        return None
    bits, v = head[8], int.from_bytes(key, "big")
    return v * (255 // ((1 << bits) - 1)) if bits < 8 else v


def _save_png(g: np.ndarray, grey: bool) -> list[tuple[bytes, bytes]]:
    if grey and g.ndim == 3 and g.shape[2] == 4:  # OpenCV cannot save grey with transparency
        h, w = g.shape[:2]
        rows = g[:, :, 2:].astype(g.dtype.newbyteorder(">")).tobytes()
        n = len(rows) // h
        raw = np.frombuffer(rows, np.uint8).reshape(h, n)
        up = raw - np.vstack([np.zeros((1, n), np.uint8), raw[:-1]])  # each row as the difference from the one above
        head = struct.pack(">IIBBBBB", w, h, 8 * g.itemsize, 4, 0, 0, 0)
        return [(b"IHDR", head), (b"IDAT", zlib.compress(np.hstack([np.full((h, 1), 2, np.uint8), up]).tobytes(), 6))]
    try:
        ok, new = cv2.imencode(".png", g, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    except cv2.error:
        ok = False
    if not ok:
        raise CannotTurn("this PNG cannot be saved again")
    return [(n, d) for n, d in _chunks(new.tobytes()) if n in (b"IHDR", b"PLTE", b"tRNS", b"IDAT")]


def turn_png(b: bytes, turn: int, change=None) -> bytes:
    """`change`: what else to do to the pixels once they are turned."""
    old = list(_chunks(b))
    head = next((d for n, d in old if n == b"IHDR"), b"")
    if len(head) != 13 or old[-1][0] != b"IEND":
        raise CannotTurn("this PNG is damaged")
    if any(n == b"acTL" for n, _ in old):
        raise CannotTurn("animated PNGs cannot be turned")
    g = png_pixels(b)
    if g is None:
        raise CannotTurn("this PNG cannot be opened")
    g = spin(apply_orientation(g, orientation(b)), turn)
    if change:
        g = change(g)
    grey = head[9] in (0, 4)
    fresh = _save_png(g, grey)
    grey_now = fresh[0][1][9] in (0, 4)
    same_kind = fresh[0][1][8:10] == head[8:10]
    before, after, seen = [], [], False
    for n, d in old:
        seen |= n == b"IDAT"
        if n in _NOT_NEEDED or (n in (b"sBIT", b"bKGD") and not same_kind) or (n == b"iCCP" and grey != grey_now):
            continue  # it would no longer be true
        if n not in _STILL_TRUE and (n[:1].isupper() or n[3:].isupper()):
            raise CannotTurn(f"this PNG holds extra data ({n.decode('latin-1')}) that turning would lose; use upright() for the pixels")
        if n == b"pHYs" and (turn % 180 != 0) != (orientation(b) >= 5) and len(d) == 9:
            d = d[4:8] + d[:4] + d[8:]
        if n == b"eXIf" and _find_tag(d):
            d = _with_tag(d, 1)
        (after if seen else before).append((n, d))
    out = [fresh[0], *before, *fresh[1:], *after, (b"IEND", b"")]
    return _PNG + b"".join(_chunk(n, d) for n, d in out) + b[8 + sum(12 + len(d) for _, d in old) :]
