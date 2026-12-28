from __future__ import annotations

import ctypes
import math
import os
import shutil
import stat
import sys
import tempfile
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from . import _meta, _native, _picture
from ._picture import is_bytes, is_path, is_pil

UNFINISHED = ".thiswayup-"  # how temporary files start; a killed run can leave one behind
EXTENSIONS = {".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".avif", ".heic", ".heif", ".hif"}

# These numbers were chosen on 3,000 photos that the network was not trained on.
LOOK_AGAIN = 0.90  # below this the ends of the photo are looked at too, and not only its middle
ZOOM = 0.98  # pages have small print: below this they are looked at from closer by
SOFTEN = 0.85  # makes the confidence honest: of the answers with 80%, about 80% are right
SURE = 0.85  # confidence from which an answer counts as sure
FLAT = 2 / 255  # less contrast than this: there is nothing in the picture
STEP = 3.0  # degrees between two scores
LEVEL = 20.0  # more tilt than this is more likely a choice, or a mistake
WORTH = {True: 0.3, False: 3.0}  # smallest tilt worth correcting, on a page and on a photo, where it is known less exactly


class Answer(NamedTuple):
    """How to put a picture upright: turn it clockwise by `turn`, then by `tilt` to make it level."""

    turn: int  # 0, 90, 180 or 270 degrees clockwise
    tilt: float  # -45 to 45 more degrees clockwise
    confidence: float  # 0.25 (a pure guess) to 1
    sure: bool


@dataclass
class Results:
    """Answers for many pictures. Loop over it to get (picture, answer) pairs."""

    answers: list = field(default_factory=list)
    skipped: list = field(default_factory=list)  # (picture, why it could not be read)

    def __iter__(self) -> Iterator[tuple[object, Answer]]:
        return iter(self.answers)

    def __len__(self) -> int:
        return len(self.answers)

    def __repr__(self) -> str:
        wrong = sum(a.sure and a.turn != 0 for _, a in self.answers)
        unsure = sum(not a.sure for _, a in self.answers)
        s = f", {len(self.skipped)} skipped" if self.skipped else ""
        return f"<{len(self)} pictures: {wrong} to turn, {unsure} not sure{s}>"


def _log(scores: np.ndarray) -> np.ndarray:
    s = scores - scores.max()
    return s - math.log(np.exp(s).sum())


def _turns(log: np.ndarray, soften: float) -> np.ndarray:
    """How likely each quarter turn is."""
    p = np.exp(log / soften)
    return p.reshape(4, -1).sum(1) / p.sum()


def _around(log: np.ndarray, best: int, soften: float) -> float:
    """How likely it is that the top is within 45 degrees of this place."""
    p = np.exp(log / soften)
    return float(p[np.arange(best - 14, best + 16) % len(p)].sum() / p.sum())


def _is_page(v: np.ndarray) -> bool:
    """Mostly one light shade, with something darker on it."""
    v = v[::2, ::2].reshape(-1, 3)
    paper = np.median(v, 0)
    grey, light = v.mean(1), paper.mean()
    tint = np.abs(v - grey[:, None] - (paper - light)).max(1)
    return bool(
        light > 0.45
        and (np.abs(v - paper).max(1) < 0.1).mean() > 0.5
        and (tint < 0.08).mean() > 0.9
        and (grey < light - 0.15).mean() > 0.01
        and (grey > light + 0.1).mean() < 0.05
    )


def _scores(g: np.ndarray, bgr: bool) -> tuple[np.ndarray, bool] | None:
    """How likely each of the 120 angles is, and whether this is a page. None if there is nothing in the picture."""
    net, (h, w) = _native.net(), g.shape[:2]
    s = min(w, h)

    def at(x, y, a, b):
        return _log(net(_native.view(g, (x, y, a, b), bgr)))

    middle = _native.view(g, ((w - s) / 2, (h - s) / 2, s, s), bgr)
    if float(middle.std()) < FLAT and float(_native.view(g, (0, 0, w, h), bgr).std()) < FLAT:
        return None
    looks = [_log(net(middle))]
    sure = _turns(looks[0], 1.0).max()
    if sure < LOOK_AGAIN and w != h:
        looks += [at(0, 0, s, s), at(w - s, h - s, s, s)]
    page = _is_page(middle)
    if sure < ZOOM and page:
        a, b = 0.6 * w, 0.6 * h
        looks += [at(x * (w - a), y * (h - b), a, b) for x, y in ((0, 0), (1, 0), (0, 1), (1, 1), (0.5, 0.5))]
    return np.mean(looks, 0), page


def _look(g: np.ndarray, bgr: bool) -> Answer:
    got = _scores(g, bgr)
    if got is None:
        return Answer(0, 0.0, 0.25, False)
    log, page = got
    turns = _turns(log, SOFTEN)
    k, n = int(turns.argmax()), len(log) // 4
    best = k * n + int(log[k * n : (k + 1) * n].argmax())
    near = np.arange(best - 2, best + 3)
    p = np.exp(log[near % len(log)] - log[best])
    tilt = (float((near * p).sum() / p.sum()) - k * n + 0.5) * STEP - 45
    tilt = min(45.0, max(-45.0, tilt))
    c = min(1.0, max(float(turns[k]), _around(log, best, SOFTEN)))  # the second one matters halfway between two turns
    if page and c >= SURE:
        tilt = _line_up(g, 90 * k, tilt)
    return Answer(90 * k, round(tilt, 1) + 0.0, round(c, 3), c >= SURE)


def _line_up(g: np.ndarray, turn: int, tilt: float) -> float:
    """A page's tilt, more exactly: the one at which its lines of print stand out most from the gaps between them."""
    k = min(1.0, 800 / max(g.shape[:2]))
    if g.shape[2] == 4:
        g = g[:, :, 3:] - np.minimum(g[:, :, :3].min(2, keepdims=True), g[:, :, 3:])  # ink on nothing
    small = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else g
    small = small.reshape(*small.shape[:2], -1).mean(2, dtype=np.float32)
    ink = _meta.spin(np.abs(small - np.median(small)), turn)
    h, w = ink.shape
    if min(h, w) < 100:
        return tilt

    def lines(a: float) -> float:
        m = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), -a, 1.0)
        rows = cv2.warpAffine(ink, m, (w, h))[:, w // 8 : w - w // 8].sum(1)
        return float(np.square(np.diff(rows)).sum())

    wide = np.arange(-4, 4.01, 0.5) + tilt
    s = np.array([lines(a) for a in wide])
    i = int(s.argmax())
    if not 0 < i < len(s) - 1 or s[i] < 1.5 * np.median(s):
        return tilt  # no clear lines
    near = np.arange(-0.6, 0.61, 0.1) + wide[i]
    return float(near[int(np.argmax([lines(a) for a in near]))])


def check(image) -> Answer:
    """Which way is up in a picture: a path, bytes, a PIL image or an array (height x width x colours, red first).

    Photos from phones and cameras are judged the way they are shown, so after obeying their orientation tag.
    """
    if is_path(image):
        image = _picture.read(image)
    if is_bytes(image):
        image = bytes(image)
        with _picture.room(_picture.weight(image)):
            return _look(*_picture.pixels(image))
    return _look(*_picture.pixels(image))


def _files(folder: Path) -> list[Path]:
    """Every picture in a folder, all the way down. Linked folders are not entered."""
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTENSIONS and not p.name.startswith(("._", UNFINISHED)) and p.is_file())


def _threads(n: int | None) -> int:
    if n is not None and n < 1:
        raise ValueError(f"threads must be 1 or more, not {n}")
    return n or min(16, os.cpu_count() or 1)


def why(e: Exception) -> str:
    return str(e) if isinstance(e, (ValueError, OSError)) and str(e) else f"{type(e).__name__}: {e}"


def _each(do, images: Iterable, threads: int | None):
    """do(image) for many at once, in order. What went wrong is handed back, so that one bad file cannot stop the rest."""

    def one(image):
        try:
            return do(image)
        except Exception as e:  # noqa: BLE001
            return e

    images = list(images)
    with ThreadPoolExecutor(_threads(threads)) as pool:
        yield from zip(images, pool.map(one, images))


def _list(images) -> list:
    if is_path(images):
        folder = Path(images)
        if not folder.is_dir():
            raise NotADirectoryError(f"not a folder: {os.fspath(images)!r}. Use check() for a single picture.")
        return _files(folder)
    if is_bytes(images) or is_pil(images) or isinstance(images, np.ndarray):
        raise TypeError("expected a folder or a list of pictures. Use check() for a single picture.")
    return list(images)


def check_all(images, threads: int | None = None) -> Results:
    """check() for a folder (searched all the way down) or a list of pictures. Unreadable ones end up in `.skipped`."""
    r = Results()
    for image, got in _each(check, _list(images), threads):
        (r.skipped.append((image, why(got))) if isinstance(got, Exception) else r.answers.append((image, got)))
    return r


def _straighten(g: np.ndarray, tilt: float, page: bool = False) -> np.ndarray:
    """Turned clockwise by a few degrees. A photo is cropped so that no empty corners show, and keeps its shape.
    A page keeps everything on it: the paper grows a little instead."""
    h, w = g.shape[:2]
    t = math.radians(abs(tilt))
    s, c = math.sin(t), math.cos(t)
    if page:
        a, b = math.ceil(w * c + h * s), math.ceil(h * c + w * s)
        edge = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
        how = {"borderMode": cv2.BORDER_CONSTANT, "borderValue": np.atleast_1d(np.median(edge, axis=0)).astype(float).tolist()}
    else:
        k = min(w / (w * c + h * s), h / (h * c + w * s))
        a, b = max(1, int(w * k)), max(1, int(h * k))
        how = {"borderMode": cv2.BORDER_REPLICATE}
    m = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), -tilt, 1.0)
    m[:, 2] += (a - w) / 2, (b - h) / 2
    out = cv2.warpAffine(g, m, (a, b), flags=cv2.INTER_CUBIC, **how)
    return out if out.ndim == g.ndim else out[:, :, None]


def _straighten_any(g: np.ndarray, tilt: float, page: bool) -> np.ndarray:
    """The same for every kind of number, which it keeps."""
    kind = g.dtype
    if kind not in (np.uint8, np.uint16, np.int16, np.float32, np.float64) or not kind.isnative:
        g = g.astype(kind.newbyteorder("=") if kind.kind in "uif" and kind.itemsize == 2 and kind.kind != "f" else np.float64)
    out = _straighten(g, tilt, page)
    if kind.kind in "ui" and out.dtype.kind == "f":
        out = np.clip(np.rint(out), np.iinfo(kind).min, np.iinfo(kind).max)
    return out.astype(kind.newbyteorder("="))


def _straighten_pil(image, tilt: float, page: bool):
    from PIL import Image

    mode, info = image.mode, dict(image.info)
    if "transparency" in info or mode in ("LA", "La", "PA", "RGBa"):
        image = image.convert("RGBA")
        info.pop("transparency", None)
        if mode == "L":
            info.pop("icc_profile", None)  # it described greys
    elif mode == "1":
        image = image.convert("L")
    elif mode not in ("L", "RGB", "RGBA", "F") and not mode.startswith("I"):
        image = image.convert("RGB")
        if mode != "P":
            info.pop("icc_profile", None)  # it described the old kind of colours
    out = Image.fromarray(_straighten_any(np.asarray(image), tilt, page))
    if mode == "LA":
        out = out.convert("LA")
    out.info = info
    return out


def _seen_as_page(image) -> bool:
    g, bgr = _picture.pixels(image)
    h, w = g.shape[:2]
    s = min(w, h)
    return _is_page(_native.view(g, ((w - s) / 2, (h - s) / 2, s, s), bgr))


def _plan(a: Answer, level: bool, guess: bool, page) -> tuple[int, float, bool]:
    """How far to turn, how far to tilt, and whether this is a page. page: a function that tells."""
    if not (a.sure or guess):
        return 0, 0.0, False
    if not level or not min(WORTH.values()) <= abs(a.tilt) <= LEVEL:
        return a.turn, 0.0, False
    p = page()
    return a.turn, a.tilt if abs(a.tilt) >= WORTH[p] else 0.0, p


def upright(image, level: bool = False, guess: bool = False):
    """The picture, turned upright. A PIL image comes back as one; everything else as an array, red first.

    level: also straighten a crooked picture. That crops a photo a little; a page keeps everything, on slightly bigger paper.
    guess: turn it even when the answer is not sure. Otherwise such a picture comes back as it was.
    """
    if is_path(image):
        image = _picture.read(image)
    if is_pil(image):
        image = _picture.pil_shown(image)
    turn, tilt, page = _plan(check(image), level, guess, lambda: _seen_as_page(image))
    if is_pil(image):
        from PIL import Image

        if turn:
            image = image.transpose({90: Image.Transpose.ROTATE_270, 180: Image.Transpose.ROTATE_180, 270: Image.Transpose.ROTATE_90}[turn])
        return _straighten_pil(image, tilt, page) if tilt else image if turn else image.copy()
    if is_bytes(image):
        with _picture.room(_picture.weight(bytes(image))):
            g, _ = _picture.pixels(image, small=False)
        g = g[:, :, 0] if g.shape[2] == 1 else cv2.cvtColor(g, cv2.COLOR_BGR2RGB if g.shape[2] == 3 else cv2.COLOR_BGRA2RGBA)
    else:
        g = np.asarray(image)
    g = _meta.spin(g, turn) if turn else np.array(g)
    return _straighten_any(g, tilt, page) if tilt else g


def _turned(b: bytes, a: Answer, level: bool, guess: bool) -> bytes:
    """The file with the answer carried out."""
    turn, tilt, page = _plan(a, level, guess, lambda: _seen_as_page(b))
    if not turn and not tilt:
        return b
    kind = _meta.kind(b)

    def straighten(g):
        return _straighten(g, tilt, page)

    if kind == "jpeg" and not tilt:
        return _meta.set_orientation(b, _meta.then_turn(_meta.orientation(b), turn))
    if kind not in ("jpeg", "png"):
        raise _meta.CannotTurn("only JPEG and PNG files can be turned; use upright() for the pixels and save them yourself")
    with _picture.room(_picture.weight(b)):
        if kind == "png":
            return _meta.turn_png(b, turn, straighten if tilt else None)
        return _meta.resave(b, lambda g: straighten(_meta.spin(g, turn)))


def fix(source, target, level: bool = False, guess: bool = False, overwrite: bool = False) -> Answer:
    """Writes an upright copy of a JPEG or PNG file. Give the same path twice to change the file itself.

    Any other file that exists already is only replaced with overwrite=True.

    Turning loses nothing: a JPEG only gets another orientation tag, and a PNG is saved without loss.
    A picture that is upright already, or not sure, is copied as it is (see `guess`).
    level: also straighten it. That crops a photo a little (a page keeps everything), and a JPEG has to be saved again.
    """
    in_place = os.path.abspath(source) == os.path.abspath(target) and os.path.realpath(source) == os.path.realpath(target)
    return _fix(source, target, level, guess, overwrite, in_place)[0]


def _fix(source, target, level: bool, guess: bool, overwrite: bool, in_place: bool) -> tuple[Answer, bool]:
    """The answer, and whether the picture was changed. The source itself only ever changes when in_place is given."""
    source, target = Path(source), Path(target)
    b = _picture.read(source)
    if not in_place:
        if os.path.lexists(target):
            if target.exists() and os.path.samefile(source, target):
                raise FileExistsError(f"{target} is the picture itself")
            if not overwrite:
                raise FileExistsError(f"{target} exists already")
        kinds = {".jpg": "jpeg", ".jpeg": "jpeg", ".jpe": "jpeg", ".jfif": "jpeg", ".png": "png"}
        kind, want = _meta.kind(b), kinds.get(target.suffix.lower())
        if want and kind and want != kind and target.suffix.lower() != source.suffix.lower():
            raise _meta.CannotTurn(f"{source.name} is a {kind.upper()} file and stays one, so {target.name} would be a wrong name for it")
    a = check(b)
    new = _turned(b, a, level, guess)
    if in_place:
        if new is not b:
            _change(source, b, new)
    elif overwrite:
        _replace(source, target, new)
    else:
        _create(source, target, new)
    return a, new is not b


def _change(path: Path, old: bytes, new: bytes) -> None:
    """Puts new contents into a file, unless another program changed it since it was read."""
    if not os.access(path, os.W_OK):
        raise PermissionError(f"{path} is read-only")
    if len(old) == len(new) and _meta.kind(old) == "jpeg":
        different = np.flatnonzero(np.frombuffer(old, np.uint8) != np.frombuffer(new, np.uint8))
        if len(different) <= 64:  # only the tag: nothing else in or around the file changes
            with open(path, "r+b") as f:
                _same(f.read(), old, path)
                for i in different.tolist():
                    f.seek(i)
                    f.write(new[i : i + 1])
                f.flush()
                os.fsync(f.fileno())
            return
    _replace(path, path, new, old)


def _same(now: bytes, old: bytes, path: Path) -> None:
    if now != old:
        raise OSError(f"{path} was changed by another program just now, so it was left alone")


@contextmanager
def _beside(source: Path, target: Path, b: bytes, now: bool):
    """A finished temporary file next to the target. A crash or a full disk never leaves half a picture under the real name."""
    f, name = tempfile.mkstemp(prefix=UNFINISHED, suffix=target.suffix, dir=target.parent)
    try:
        with os.fdopen(f, "wb") as out:
            out.write(b)
            out.flush()
            os.fsync(out.fileno())
        _look_like(source, name, now)
        yield name
    finally:
        try:
            os.unlink(name)
        except OSError:
            pass  # it has its real name now


def _replace(source: Path, target: Path, b: bytes, old: bytes | None = None) -> None:
    """old: what the target should still hold, when it is changed in place."""
    target = Path(os.path.realpath(target))  # a link keeps pointing to the picture
    with _beside(source, target, b, now=old is not None) as name, _access_list(target if old is not None else None) as copy_to:
        if old is not None:
            _same(target.read_bytes(), old, target)
        os.replace(name, target)
        copy_to(target)


def _create(source: Path, target: Path, b: bytes) -> None:
    """A new file, never on top of another one, dated like the source."""
    with _beside(source, target, b, now=False) as name:
        try:
            os.link(name, target)  # unlike a rename, this never replaces anything
            return
        except FileExistsError:
            raise FileExistsError(f"{target} exists already") from None
        except OSError:
            pass  # some disks, such as most memory cards, have no links
        with open(target, "xb") as f:
            try:
                f.write(b)
            except BaseException:
                f.close()
                os.unlink(target)
                raise
        _look_like(source, target, now=False)


def _look_like(source, target, now: bool) -> None:
    """Copies permissions, dates, comments and labels, as far as the system allows. now: it was changed just now."""
    s = os.stat(source)
    try:
        if sys.platform == "darwin":
            ctypes.CDLL(None).copyfile(os.fsencode(source), os.fsencode(target), None, 4)  # comments and labels
            os.utime(target, (s.st_atime, s.st_birthtime))  # the date of creation moves back with it
            os.chmod(target, stat.S_IMODE(s.st_mode))
        else:
            shutil.copystat(source, target)
        os.utime(target, None if now else (s.st_atime, s.st_mtime))
    except OSError:
        pass  # the picture itself is safe; some disks cannot keep all of this


@contextmanager
def _access_list(path):
    """Remembers a Mac file's access list, to put it on the file that takes its place. Not sooner: it may forbid moving the file."""
    if sys.platform != "darwin" or path is None:
        yield lambda target: None
        return
    c = ctypes.CDLL(None)
    c.acl_get_file.restype = ctypes.c_void_p
    c.acl_get_file.argtypes = [ctypes.c_char_p, ctypes.c_int]
    c.acl_set_file.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p]
    c.acl_free.argtypes = [ctypes.c_void_p]
    rules = c.acl_get_file(os.fsencode(path), 0x100)
    try:
        yield lambda target: rules and c.acl_set_file(os.fsencode(target), 0x100, rules)
    finally:
        if rules:
            c.acl_free(rules)
