import io
import json
import math
import os
import shutil
import stat
import struct
import subprocess
import sys
import threading
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont, ImageOps, PngImagePlugin

import thiswayup
from thiswayup import Answer, Unreadable, _api, _meta, _native, _picture, check, check_all, fix, upright
from thiswayup.__main__ import main

DATA = Path(__file__).parent / "data"
CAT = DATA / "cat.jpg"
TURNS = (0, 90, 180, 270)


def rgb(path=CAT):
    return cv2.imread(str(path))[:, :, ::-1].copy()


def lying(g, turn):
    """The picture placed so that turning it clockwise by `turn` puts it upright."""
    return np.ascontiguousarray(np.rot90(g, turn // 90))


def jpeg(g, quality=95, **k):
    f = io.BytesIO()
    Image.fromarray(g).save(f, "JPEG", quality=quality, **k)
    return f.getvalue()


def shown(b):
    """How a careful program shows a file."""
    return np.asarray(ImageOps.exif_transpose(Image.open(io.BytesIO(b))).convert("RGB"))


WORDS = ["the", "of", "and", "to", "in", "that", "it", "is", "was", "for", "on", "are", "as", "with", "his", "they", "at", "be", "this", "from", "have", "or", "by", "one", "had", "not", "but", "what", "all", "were", "when", "we", "there", "can", "an", "your", "which", "their", "said", "if", "do", "will", "each", "about", "how", "up", "out", "them", "then", "she", "many", "some", "so", "these", "would", "other", "into", "has", "more", "her", "two", "like", "him", "see", "time", "could", "no", "make", "than", "first", "been", "its", "who", "now", "people", "my", "made", "over", "did", "down", "only", "way", "find", "use", "may", "water", "long", "little", "very", "after", "words", "called", "just", "where", "most", "know"]


def page():
    """A typed letter with a heading, short last lines and a signature."""
    r = np.random.default_rng(3)
    im = Image.new("RGB", (850, 1100), (250, 249, 245))
    d, font = ImageDraw.Draw(im), ImageFont.load_default(16)
    d.text((90, 60), "Letter to the Editor", (20, 20, 20), ImageFont.load_default(34))
    y = 140
    for _ in range(7):
        words = [WORDS[i] for i in r.integers(0, len(WORDS), r.integers(35, 75))]
        text = words[0].title() + " " + " ".join(words[1:]) + "."
        while text:
            n = len(text) if len(text) < 80 else text.rindex(" ", 0, 80)
            d.text((90, y), text[:n], (20, 20, 20), font)
            text, y = text[n:].strip(), y + 22
        y += 16
    d.line([(90, y + 40), (130, y + 10), (150, y + 45), (190, y + 15), (230, y + 40), (300, y + 20)], (30, 30, 90), 3)
    return np.asarray(im)


# ---- Which way is up ----


@pytest.mark.parametrize("turn", TURNS)
@pytest.mark.parametrize("name", ["cat.jpg", "rocket.jpg"])
def test_every_turn(name, turn):
    a = check(lying(rgb(DATA / name), turn))
    assert (a.turn, a.sure) == (turn, True)
    assert abs(a.tilt) < 6


@pytest.mark.parametrize("turn", TURNS)
def test_a_page(turn):
    a = check(lying(page(), turn))
    assert a.turn == turn and a.sure and abs(a.tilt) < 2


def test_turning_the_picture_turns_the_answer():
    g = rgb()[:300, :300]
    a = [check(lying(g, t)) for t in TURNS]
    assert [x.turn for x in a] == [(a[0].turn + t) % 360 for t in TURNS]
    assert np.ptp([x.tilt for x in a]) <= 0.2 and np.ptp([x.confidence for x in a]) <= 0.01


@pytest.mark.parametrize("degrees", [-12, -6, 6, 12])
def test_tilt_has_the_right_sign_and_size(degrees):
    g = page()
    h, w = g.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1)  # anticlockwise, so it takes `degrees` clockwise to undo
    a = check(cv2.warpAffine(g, m, (w, h), borderMode=cv2.BORDER_REPLICATE))
    assert a.turn == 0 and abs(a.tilt - degrees) < 0.3


# ---- What goes in ----


def test_every_kind_of_input_gives_the_same_answer(tmp_path):
    g = lying(rgb(), 90)
    p = tmp_path / "a.png"
    Image.fromarray(g).save(p)
    want = check(g)
    f = g.astype(np.float32) / 255
    for same in (p, str(p), p.read_bytes(), bytearray(p.read_bytes()), memoryview(p.read_bytes()), Image.fromarray(g), f, f.astype(np.float64),
                 g.astype(np.uint16) * 257, np.dstack([g, np.full(g.shape[:2], 255, np.uint8)]), g.astype(np.int64), np.asfortranarray(g), g.tolist()):
        got = check(same)
        assert got.turn == want.turn and abs(got.tilt - want.tilt) <= 0.2 and abs(got.confidence - want.confidence) < 0.01


def test_grey_pictures():
    g = cv2.cvtColor(rgb(), cv2.COLOR_RGB2GRAY)
    assert check(g) == check(g[:, :, None])
    assert check(lying(g, 180)).turn == 180
    check(Image.fromarray(g).convert("1"))  # only black and white dots: too rough to demand an answer


def test_strided_arrays_are_read_right():
    g = lying(rgb(), 270)
    big = np.zeros((g.shape[0], g.shape[1] * 2, 3), np.uint8)
    big[:, ::2] = g
    assert check(big[:, ::2]) == check(g) == check(g[::-1][::-1])


def test_transparent_places_count_as_white():
    g = page()
    clear = np.zeros((*g.shape[:2], 4), np.uint8)
    clear[:, :, 3] = 255 - g.mean(2).astype(np.uint8)  # black print on nothing
    want = check(np.repeat(255 - clear[:, :, 3:], 3, 2))
    b = cv2.imencode(".png", clear)[1]
    for same in (clear, b.tobytes(), Image.fromarray(clear)):
        assert check(same).turn == want.turn == 0 and check(same).sure


@pytest.mark.parametrize("tag", range(1, 9))
def test_the_orientation_tag_is_obeyed(tag, tmp_path):
    exif = Image.Exif()
    exif[0x0112] = tag
    for b in (jpeg(rgb(), exif=exif), jpeg(cv2.resize(rgb(), (4000, 2666)), exif=exif)):  # big ones are opened at a fraction of their size
        (tmp_path / "a.jpg").write_bytes(b)
        a = check(tmp_path / "a.jpg")
        want = check(shown(b))
        assert a.turn == want.turn == {1: 0, 2: 0, 3: 180, 4: 180, 5: 90, 6: 270, 7: 270, 8: 90}[tag]
        assert _meta.orientation(b) == tag


@pytest.mark.parametrize("shape", [(1, 1), (1, 500), (500, 1), (2, 3), (7, 5000), (5000, 9), (223, 225), (224, 224)])
def test_odd_shapes(shape):
    g = np.random.default_rng(0).integers(0, 256, (*shape, 3), np.uint8)
    a = check(g)
    assert a.turn in TURNS and -45 <= a.tilt <= 45 and 0.25 <= a.confidence <= 1


@pytest.mark.parametrize("value", [0, 128, 255])
def test_blank_pictures_are_not_sure(value):
    assert check(np.full((300, 400, 3), value, np.uint8)) == Answer(0, 0.0, 0.25, False)


def test_strange_numbers():
    g = rgb().astype(np.float32) / 255
    g[10:20, 10:20] = np.nan
    g[30, 30] = np.inf
    assert check(g).turn == 0
    assert not check(np.full((50, 50), np.nan)).sure


@pytest.mark.parametrize("bad", [
    b"", b"hello", b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n", "no/such/file.jpg", "a\0b.jpg", np.zeros((0, 5, 3)), np.zeros(5), np.zeros((4, 4, 2)), np.zeros((2, 4, 4, 3)),
    np.zeros((4, 4), complex), np.zeros((4, 4), bool), np.array([["a"]]), None, 5, {}, [[1, 2], [3]], b"\0\0\0\x18ftypheic\0\0\0\0mif1heic",
])
def test_bad_input_says_so(bad):
    with pytest.raises(Unreadable):
        check(bad)


HEIC = DATA / "cat.heic"  # the cat, stored upright with a note to show it a quarter turned, so it needs turning by 270


def test_heic_is_judged_and_turned_the_way_it_is_shown(tmp_path):
    pytest.importorskip("pi_heif")
    a = check(HEIC)
    assert a.turn == 270 and a.sure and check(HEIC.read_bytes()) == a
    g, cat = upright(HEIC), rgb()
    assert g.shape == cat.shape and np.abs(g.astype(int) - cat).mean() < 6  # the colours are in the right order too
    with pytest.raises(_meta.CannotTurn):
        fix(HEIC, tmp_path / "new.heic")
    assert not list(tmp_path.iterdir())
    h, w = cat.shape[:2]
    assert _picture.weight(HEIC.read_bytes()) >= h * w * 3


def test_heic_without_the_extra_package_is_reported_once(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "pi_heif", None)
    monkeypatch.setitem(sys.modules, "pillow_heif", None)
    with pytest.raises(Unreadable, match="thiswayup\\[heic\\]"):
        check(HEIC)
    for i in range(3):
        shutil.copy(HEIC, tmp_path / f"{i}.HEIC")
    assert main(["check", str(tmp_path)]) == 2
    told = [x for x in capsys.readouterr().err.splitlines() if x.startswith("skipped")]
    assert len(told) == 1 and told[0].startswith("skipped 3 HEIC photos") and "thiswayup[heic]" in told[0]


@pytest.mark.parametrize("bands", [1, 3, 4])
def test_heic_pixels_are_copied_before_the_file_is_let_go(monkeypatch, bands):
    """pi_heif frees the pixels together with the file, even if an array still points at them."""
    cat = rgb()
    pixels = cat[:, :, 0].copy() if bands == 1 else cat if bands == 3 else np.dstack([cat, cat[:, :, 1]])

    class File:
        size = (cat.shape[1] - 10, cat.shape[0])  # 10 more in each row are padding

        def __init__(self, _):
            self.own = pixels.copy()

        @property
        def __array_interface__(self):
            return {**self.own.__array_interface__, "data": memoryview(self.own.reshape(-1))}

        def __del__(self):
            self.own[:] = 0

    monkeypatch.setitem(sys.modules, "pi_heif", type("heif", (), {"open_heif": File}))
    want = pixels[:, :-10]
    assert np.array_equal(_picture._heic(b""), want if bands == 1 else want[:, :, [2, 1, 0, 3][:bands]])


def test_a_folder_is_not_a_picture(tmp_path):
    with pytest.raises(Unreadable):
        check(tmp_path)


def test_damaged_files_never_crash():
    r = np.random.default_rng(1)
    exif = Image.Exif()
    exif[0x0112] = 6
    good = [jpeg(rgb(), 60, exif=exif), cv2.imencode(".png", rgb()[::4, ::4])[1].tobytes(), cv2.imencode(".webp", rgb()[::2, ::2])[1].tobytes()]
    for k in range(240):
        b = bytearray(good[k % 3])
        if k % 2:
            b = b[: r.integers(1, len(b))]
        for i in r.integers(0, min(len(b), 700 if k % 4 else len(b)), 6):
            b[i] = r.integers(256)
        b = bytes(b)
        try:
            a = check(b)
            _api._turned(b, a._replace(turn=90, sure=True), False, False)
        except (Unreadable, _meta.CannotTurn):
            pass


# ---- Many at once ----


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "in"
    (d / "deep/er").mkdir(parents=True)
    for t in TURNS:
        (d / f"cat{t}.jpg").write_bytes(jpeg(lying(rgb(), t)))
    Image.fromarray(lying(rgb(DATA / "rocket.jpg"), 90)).save(d / "deep/er/röcket 🚀.PNG")
    Image.new("RGB", (300, 200), (90, 90, 90)).save(d / "blank.png")
    (d / "broken.jpg").write_bytes(jpeg(rgb())[:100])
    (d / "notes.txt").write_text("not a picture")
    (d / "._cat0.jpg").write_bytes(b"left by a Mac")
    return d


def test_check_all(folder):
    r = check_all(folder)
    assert {p.name: a.turn for p, a in r if a.sure} == {"cat0.jpg": 0, "cat90.jpg": 90, "cat180.jpg": 180, "cat270.jpg": 270, "röcket 🚀.PNG": 90}
    assert [p.name for p, _ in r.skipped] == ["broken.jpg"]
    assert repr(r) == "<6 pictures: 4 to turn, 1 not sure, 1 skipped>"
    assert len(r) == 6 and r.answers == check_all(str(folder), threads=1).answers
    g = [lying(rgb(), t) for t in TURNS]
    assert [a.turn for _, a in check_all(g)] == list(TURNS)
    assert len(check_all(iter([]))) == 0


def test_clear_errors(folder):
    with pytest.raises(NotADirectoryError):
        check_all(folder / "cat0.jpg")
    with pytest.raises(NotADirectoryError):
        check_all("no/such/folder")
    for one in (rgb(), CAT.read_bytes(), Image.open(CAT)):
        with pytest.raises(TypeError):
            check_all(one)
    with pytest.raises(ValueError):
        check_all(folder, threads=0)


def test_threads_do_not_disturb_each_other():
    want = {t: check(lying(rgb(), t)) for t in TURNS}
    wrong = []

    def work(t):
        for _ in range(15):
            if check(lying(rgb(), t)) != want[t]:
                wrong.append(t)

    all_ = [threading.Thread(target=work, args=(TURNS[i % 4],)) for i in range(12)]
    [t.start() for t in all_]
    [t.join() for t in all_]
    assert not wrong


# ---- Turning files ----


@pytest.mark.parametrize("tag", range(9))
def test_jpegs_are_turned_without_loss(tag, tmp_path):
    exif = Image.Exif()
    exif[0x010F] = "A camera"
    if tag:
        exif[0x0112] = tag
    b = jpeg(lying(rgb(), 90), exif=exif, icc_profile=b"colours" * 30)
    p, q = tmp_path / "a.jpg", tmp_path / "b.jpg"
    p.write_bytes(b)
    a = fix(p, q)
    new = q.read_bytes()
    assert p.read_bytes() == b
    assert np.array_equal(shown(new), np.rot90(shown(b), -a.turn // 90))
    assert b[b.index(b"\xff\xda") :] in new  # the photo itself is untouched
    im = Image.open(q)
    assert im.getexif()[0x010F] == "A camera" and im.info["icc_profile"] == b"colours" * 30
    again = check(q)
    assert again.turn == 0 and again.sure
    fix(q, q)
    assert q.read_bytes() == new


@pytest.mark.parametrize("make", ["none", "little", "big", "xmp", "jfif"])
def test_jpegs_without_a_tag_get_one(make):
    g = lying(rgb(), 270)
    b = cv2.imencode(".jpg", g[:, :, ::-1])[1].tobytes()
    if make in ("little", "big"):
        e = "<" if make == "little" else ">"
        t = (b"II*\0" if make == "little" else b"MM\0*") + struct.pack(e + "IHHHII", 8, 1, 0x010F, 2, 6, 26) + struct.pack(e + "I", 0) + b"Canon\0"
        b = b[:2] + _meta._segment(0xE1, b"Exif\0\0" + t) + b[2:]
    if make == "xmp":
        b = b[:2] + _meta._segment(0xE1, b'http://ns.adobe.com/xap/1.0/\0<x tiff:Orientation="1"/>') + b[2:]
    if make == "none":  # not even a JFIF header
        n = b[4] << 8 | b[5]
        b = b[:2] + b[4 + n :]
    new = _meta.set_orientation(b, 8)
    assert _meta.orientation(new) == 8 and np.array_equal(shown(new), np.rot90(shown(b)))
    assert cv2.imdecode(np.frombuffer(new, np.uint8), 1).shape[:2] == g.shape[1::-1]
    if make in ("little", "big"):
        assert Image.open(io.BytesIO(new)).getexif()[0x010F] == "Canon"
    if make == "xmp":
        assert b'tiff:Orientation="8"' in new


def test_turning_tags_adds_up():
    for tag in range(1, 9):
        assert _meta.then_turn(tag, 0) == _meta.then_turn(_meta.then_turn(tag, 90), 270) == tag
        g = np.arange(6).reshape(2, 3)
        for t in TURNS:
            assert np.array_equal(_meta.apply_orientation(g, _meta.then_turn(tag, t)), np.rot90(_meta.apply_orientation(g, tag), -t // 90))


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "LA", "P", "1", "I;16", "RGB16"])
@pytest.mark.parametrize("turn", [90, 180, 270])
def test_pngs_are_turned_without_loss(mode, turn):
    im = Image.fromarray(rgb()[:150, :200])
    if mode == "I;16":
        im = Image.fromarray(np.random.default_rng(0).integers(0, 65536, (30, 40), np.uint16))
    elif mode == "RGB16":
        im = None
    elif mode == "RGBA":
        im.putalpha(Image.fromarray(rgb()[:150, :200, 0]))
    else:
        im = im.convert(mode)
    if im:
        notes = PngImagePlugin.PngInfo()
        notes.add_text("Title", "A cat")
        f = io.BytesIO()
        im.save(f, "PNG", pnginfo=notes, dpi=(100, 200))
        b = f.getvalue()
        new = Image.open(io.BytesIO(_meta.turn_png(b, turn)))
        if mode not in ("I;16",):
            assert np.array_equal(np.asarray(new.convert("RGBA")), np.rot90(np.asarray(im.convert("RGBA")), -turn // 90))
        else:
            assert np.array_equal(np.asarray(new), np.rot90(np.asarray(im), -turn // 90))
        assert new.text["Title"] == "A cat"
        assert tuple(round(x) for x in new.info["dpi"]) == ((100, 200) if turn == 180 else (200, 100))
    else:
        g = np.random.default_rng(0).integers(0, 65536, (30, 40, 3), np.uint16)
        got = cv2.imdecode(np.frombuffer(_meta.turn_png(cv2.imencode(".png", g)[1].tobytes(), turn), np.uint8), cv2.IMREAD_UNCHANGED)
        assert got.dtype == np.uint16 and np.array_equal(got, np.rot90(g, -turn // 90))


def test_a_png_with_an_orientation_tag():
    exif = Image.Exif()
    exif[0x0112] = 6
    f = io.BytesIO()
    Image.fromarray(rgb()).save(f, "PNG", exif=exif)
    b = f.getvalue()
    a = check(b)
    new = _api._turned(b, a, False, True)
    assert a.turn == check(shown(b)).turn
    assert np.array_equal(shown(new), rgb())


def test_what_cannot_be_turned_is_refused(tmp_path):
    p = tmp_path / "a.webp"
    p.write_bytes(cv2.imencode(".webp", lying(rgb(), 90)[:, :, ::-1])[1].tobytes())
    with pytest.raises(ValueError, match="JPEG and PNG"):
        fix(p, tmp_path / "b.webp")
    assert not (tmp_path / "b.webp").exists() and len(list(tmp_path.iterdir())) == 1
    f = io.BytesIO()
    frames = [Image.fromarray(lying(rgb(), t)) for t in (90, 270)]
    frames[0].save(f, "PNG", save_all=True, append_images=frames[1:])
    with pytest.raises(_meta.CannotTurn, match="animated"):
        _meta.turn_png(f.getvalue(), 90)


def test_not_sure_means_unchanged(tmp_path):
    p, q = tmp_path / "a.png", tmp_path / "b.png"
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (300, 300, 3), np.uint8)).save(p)
    a = fix(p, q)
    assert not a.sure and p.read_bytes() == q.read_bytes()
    fix(p, q, guess=True, overwrite=True)


def tagged(turn, tag=1, **k):
    """A JPEG that already has a tag, so that turning it changes no lengths."""
    exif = Image.Exif()
    exif[0x0112] = tag
    return jpeg(lying(rgb(), turn), exif=exif, **k)


def test_in_place_only_the_tag_changes(tmp_path):
    p, other = tmp_path / "a.jpg", tmp_path / "same file.jpg"
    old = tagged(180)
    p.write_bytes(old)
    os.link(p, other)
    os.utime(p, (1e9, 1e9))
    p.chmod(0o640)
    before = p.stat()
    fix(p, p)
    new, after = p.read_bytes(), p.stat()
    assert len(new) == len(old) and 0 < sum(x != y for x, y in zip(old, new)) <= 4
    assert other.read_bytes() == new and check(p).turn == 0
    assert after.st_ino == before.st_ino and after.st_mode == before.st_mode
    assert after.st_mtime > 1.5e9  # so that backups notice


@pytest.mark.parametrize("make", [lambda: tagged(180), lambda: jpeg(lying(rgb(), 180)), lambda: cv2.imencode(".png", lying(rgb(), 180)[:, :, ::-1])[1].tobytes()])
def test_dates_and_labels_survive(make, tmp_path):
    p, q = tmp_path / "a.jpg", tmp_path / "b.jpg"
    p.write_bytes(make())
    os.utime(p, (1.1e9, 1.1e9))
    if sys.platform == "darwin":
        subprocess.run(["xattr", "-w", "user.note", "hello", str(p)], check=True)
    fix(p, q)
    assert q.stat().st_mtime == 1.1e9
    fix(p, p)
    if sys.platform == "darwin":
        for f in (p, q):
            assert subprocess.run(["xattr", "-p", "user.note", str(f)], check=True, capture_output=True, text=True).stdout.strip() == "hello"
            assert f.stat().st_birthtime == 1.1e9


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0), reason="needs ordinary Unix permissions")
def test_read_only_files_are_left_alone(tmp_path):
    p = tmp_path / "a.jpg"
    p.write_bytes(tagged(90))
    p.chmod(0o444)
    with pytest.raises(PermissionError):
        fix(p, p)
    assert p.read_bytes() == tagged(90)
    if hasattr(os, "chflags"):
        p.chmod(0o644)
        os.chflags(p, stat.UF_IMMUTABLE)
        try:
            with pytest.raises(OSError):
                fix(p, p)
            fix(p, tmp_path / "b.jpg")
            assert sorted(x.name for x in tmp_path.iterdir()) == ["a.jpg", "b.jpg"]
            (tmp_path / "b.jpg").unlink()
        finally:
            os.chflags(p, 0)


@pytest.mark.skipif(os.name == "nt", reason="links need extra rights on Windows")
def test_links(tmp_path, capsys):
    (tmp_path / "in").mkdir()
    p, link = tmp_path / "a.jpg", tmp_path / "in/link.jpg"
    for b in (tagged(90), jpeg(lying(rgb(), 90))):
        p.write_bytes(b)
        link.unlink(missing_ok=True)
        link.symlink_to(p)
        assert main(["fix", str(tmp_path / "in"), "--in-place"]) == 2 and "a link to" in capsys.readouterr().err
        assert p.read_bytes() == b  # a folder's links are not followed out of it
        fix(link, link)
        assert link.is_symlink() and check(p).turn == 0


def test_a_failed_write_leaves_the_old_file(tmp_path, monkeypatch):
    p = tmp_path / "a.jpg"
    p.write_bytes(b"old")

    def fail(*a):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        _api._replace(p, p, b"new!", b"old")
    assert p.read_bytes() == b"old" and len(list(tmp_path.iterdir())) == 1


def test_other_files_are_not_replaced_by_accident(tmp_path):
    p, q = tmp_path / "a.jpg", tmp_path / "b.jpg"
    p.write_bytes(tagged(90))
    q.write_bytes(b"precious")
    with pytest.raises(FileExistsError):
        fix(p, q)
    assert q.read_bytes() == b"precious"
    fix(p, q, overwrite=True)
    assert check(q).turn == 0
    with pytest.raises(ValueError, match="wrong name"):
        fix(p, tmp_path / "b.png")


# Every way a file can carry an orientation, readable by one program and not by another


def tiff(form, count=1, order="<", tag=6, n=None, following=True):
    v = {1: struct.pack("Bxxx", tag), 3: struct.pack(order + "HH", tag, 0), 4: struct.pack(order + "I", tag)}[form]
    t = (b"II*\0" if order == "<" else b"MM\0*") + struct.pack(order + "IH", 8, n or 1) + struct.pack(order + "HHI", 0x0112, form, count) + v
    return t + (b"\0" * 4 if following else b"")


@pytest.mark.parametrize("t", [tiff(4), tiff(1), tiff(3, 2), tiff(3, order=">"), tiff(4, order=">"), tiff(3, following=False), tiff(3, n=9)])
@pytest.mark.parametrize("second", [False, True])
def test_unusual_tags_are_read_and_set(t, second):
    b = jpeg(lying(rgb(), 90))  # with tag 6 on top of it, it is shown upright
    empty = _meta._segment(0xE1, b"Exif\0\0II*\0\x08\0\0\0\0\0\0\0\0\0") if second else b""
    b = b[:2] + empty + _meta._segment(0xE1, b"Exif\0\0" + t) + b[2:]
    assert _meta.orientation(b) == 6 and check(b).turn == 0
    new = _meta.set_orientation(b, 3)
    assert len(new) == len(b) and _meta.orientation(new) == 3 and check(new).turn == 270
    from thiswayup._picture import decode  # not cv2's own reading: older versions miss some of these tags

    assert np.array_equal(decode(new, False), cv2.rotate(cv2.imdecode(np.frombuffer(b, np.uint8), 1 | cv2.IMREAD_IGNORE_ORIENTATION), cv2.ROTATE_180))


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "LA", "P"])
@pytest.mark.parametrize("tag", [1, 3, 5, 6, 8])
def test_pngs_with_a_tag(mode, tag, tmp_path):
    exif = Image.Exif()
    exif[0x0112] = tag
    im = Image.fromarray(rgb())
    if mode == "P":
        im = im.quantize(64)
    if mode in ("RGBA", "LA"):
        im = im.convert(mode)
    for turn in TURNS:
        p = tmp_path / f"{turn}.png"
        stored = Image.fromarray(np.asarray(im.convert("RGBA") if mode == "P" else im))
        stored = stored.rotate(turn, expand=True)
        stored.save(p, exif=exif, transparency=None)
        want = check(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
        assert check(p).turn == want.turn == check(Image.open(p)).turn
        old = np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGBA"))
        fix(p, p)
        new = Image.open(p)
        assert np.array_equal(np.asarray(ImageOps.exif_transpose(new).convert("RGBA")), np.rot90(old, -want.turn // 90)) and new.mode == stored.mode
        p.unlink()


@pytest.mark.parametrize("bits", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("change", [None, lambda g: g])
def test_a_grey_that_means_transparent(bits, change):
    r = np.random.default_rng(0)
    v = r.integers(0, 1 << bits, (16, 24))
    rows = np.unpackbits(v.astype(">u2").view(np.uint8).reshape(16, 24, 2), axis=2)[:, :, 16 - bits :].reshape(16, -1)
    raw = b"".join(b"\0" + np.packbits(x).tobytes() for x in rows)
    key = int(v[3, 3])
    b = _meta._PNG + b"".join(_meta._chunk(n, d) for n, d in [(b"IHDR", struct.pack(">IIBBBBB", 24, 16, bits, 0, 0, 0, 0)), (b"tRNS", struct.pack(">H", key)), (b"IDAT", zlib.compress(raw)), (b"IEND", b"")])
    g = cv2.imdecode(np.frombuffer(_meta.turn_png(b, 90, change), np.uint8), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(g[:, :, 3] == 0, np.rot90(v == key, -1))
    assert np.array_equal(g[:, :, 0], np.rot90(v * (255 // ((1 << bits) - 1) if bits < 8 else 1), -1))


def test_level_keeps_or_refuses(tmp_path):
    p, q = tmp_path / "a.jpg", tmp_path / "b.jpg"
    bent = _api._straighten(page(), -6, page=True)
    exif = Image.Exif()
    exif[0x010F] = "A camera"
    b = jpeg(bent, exif=exif, dpi=(300, 300), comment=b"for Ann")
    film = b"a short film" * 50
    p.write_bytes(b + film)
    fix(p, q, level=True)
    im = Image.open(io.BytesIO(q.read_bytes()))
    assert q.read_bytes().endswith(film) and im.info["dpi"] == (300, 300) and im.info["comment"] == b"for Ann" and im.getexif()[0x010F] == "A camera"
    q.unlink()
    f = io.BytesIO()
    Image.fromarray(bent).save(f, "MPO", save_all=True, append_images=[Image.fromarray(bent)])
    p.write_bytes(f.getvalue())
    with pytest.raises(ValueError, match="second picture"):
        fix(p, q, level=True)
    p.write_bytes(_cmyk(bent))
    with pytest.raises(ValueError, match="CMYK"):
        fix(p, q, level=True)
    assert not q.exists()


def _cmyk(g):
    f = io.BytesIO()
    Image.fromarray(g).convert("CMYK").save(f, "JPEG")
    return f.getvalue()


def test_a_second_picture_survives_turning():
    f = io.BytesIO()
    Image.fromarray(lying(rgb(), 90)).save(f, "MPO", save_all=True, append_images=[Image.fromarray(rgb()[::2, ::2])])
    new = Image.open(io.BytesIO(_meta.set_orientation(f.getvalue(), 6)))
    assert new.n_frames == 2 and new.getexif()[0x0112] == 6
    new.seek(1)
    assert abs(np.asarray(new).astype(int) - rgb()[::2, ::2]).mean() < 5


def test_levelling_twice_changes_nothing(tmp_path):
    p = tmp_path / "a.jpg"
    for g in (_api._straighten(page(), -5, page=True), rgb()):
        p.write_bytes(jpeg(g))
        fix(p, p, level=True)
        once = p.read_bytes()
        fix(p, p, level=True)
        assert p.read_bytes() == once


# ---- Pixels ----


@pytest.mark.parametrize("turn", TURNS)
def test_upright(turn):
    g = lying(rgb(), turn)
    assert np.array_equal(upright(g), rgb())
    b = cv2.imencode(".png", g[:, :, ::-1])[1].tobytes()
    assert np.array_equal(upright(b), rgb())
    im = upright(Image.fromarray(g))
    assert isinstance(im, Image.Image) and np.array_equal(np.asarray(im), rgb())


@pytest.mark.parametrize("kind", [np.uint8, np.uint16, np.float32, np.float64, np.int32])
def test_upright_keeps_the_kind_of_numbers(kind):
    g = rgb() if kind in (np.uint8, np.int32) else rgb() * 257.0 if kind == np.uint16 else rgb() / 255
    g = lying(g, 90).astype(kind)
    old = g.copy()
    for level in (False, True):
        out = upright(g, level=level)
        assert out.dtype == kind and out.ndim == 3
    assert np.array_equal(g, old)
    out = upright(g)
    out[:] = 0
    assert np.array_equal(g, old)  # never the caller's own memory


@pytest.mark.parametrize("mode", ["L", "P", "RGBA", "CMYK", "1"])
def test_upright_pil_modes(mode):
    im = Image.fromarray(lying(rgb(), 90)).convert(mode)
    out = upright(im)
    assert out.mode == mode and out.size == (rgb().shape[1::-1] if check(im).sure else im.size)
    upright(im, level=True)


def test_levelling_a_page_loses_nothing():
    g = page()
    bent = _api._straighten(g, 8, page=True)
    flat = upright(bent, level=True)
    assert flat.shape[0] >= bent.shape[0] and flat.min(axis=2)[0, 0] > 235  # new corners look like paper
    ink = [(255 - x.astype(float).mean(2)).clip(10).sum() - 10 * x.shape[0] * x.shape[1] for x in (g, flat)]
    assert 0.95 < ink[1] / ink[0] < 1.1


def test_level_straightens():
    g = page()
    h, w = g.shape[:2]
    bent = cv2.warpAffine(g, cv2.getRotationMatrix2D((w / 2, h / 2), 7, 1), (w, h), borderMode=cv2.BORDER_REPLICATE)
    for t in TURNS:
        flat = upright(lying(bent, t), level=True)
        assert abs(check(flat).tilt) < 0.4
    assert upright(bent).shape == bent.shape


@pytest.mark.parametrize("tilt", [-20, -3, 3, 20])
@pytest.mark.parametrize("shape", [(300, 500), (500, 300), (400, 400), (40, 900)])
def test_straightening_shows_no_empty_corners(tilt, shape):
    h, w = shape
    m = _api._straighten(np.full((h, w, 3), 255, np.uint8), tilt)
    assert (m > 250).all()
    t, (b, a) = math.radians(abs(tilt)), m.shape[:2]
    assert a * math.cos(t) + b * math.sin(t) <= w + 2 and a * math.sin(t) + b * math.cos(t) <= h + 2


def test_level_keeps_the_notes(tmp_path):
    g = page()
    h, w = g.shape[:2]
    bent = lying(cv2.warpAffine(g, cv2.getRotationMatrix2D((w / 2, h / 2), 6, 1), (w, h), borderMode=cv2.BORDER_REPLICATE), 90)
    exif = Image.Exif()
    exif[0x0112], exif[0x010F] = 1, "A camera"
    for name, more in (("a.jpg", {"quality": 95, "exif": exif, "icc_profile": b"colours" * 9}), ("a.png", {"icc_profile": b"colours" * 9})):
        Image.fromarray(bent).save(tmp_path / name, **more)
        q = tmp_path / f"new-{name}"
        assert fix(tmp_path / name, q, level=True).turn == 90
        a, im = check(q), Image.open(q)
        assert a.turn == 0 and abs(a.tilt) < 0.4 and im.info["icc_profile"] == b"colours" * 9
        if name == "a.jpg":
            assert im.getexif()[0x010F] == "A camera" and im.getexif()[0x0112] == 1


# ---- Command line ----


def test_command_line_check(folder, capsys):
    assert main(["check", str(folder), "--json"]) == 2  # one file is broken
    rows = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert len(rows) == 7 and sum("error" in r for r in rows) == 1
    assert {Path(r["path"]).name: r["turn"] for r in rows if r.get("sure")}["cat270.jpg"] == 270
    assert main(["check", str(folder / "cat90.jpg")]) == 0
    assert capsys.readouterr().out.startswith("turn 90")


def test_command_line_fix(folder, tmp_path, capsys):
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    out = tmp_path / "out"
    assert main(["fix", str(folder), "--out", str(out)]) == 2
    assert all(p.read_bytes() == b for p, b in before.items())
    assert sorted(p.name for p in out.rglob("*") if p.is_file()) == ["blank.png", "cat0.jpg", "cat180.jpg", "cat270.jpg", "cat90.jpg", "röcket 🚀.PNG"]
    assert all(a.turn == 0 for _, a in check_all(out))
    capsys.readouterr()
    old = (out / "cat90.jpg").stat().st_mtime_ns
    assert main(["fix", str(folder / "cat90.jpg"), "--out", str(out)]) == 2  # never replaces a file
    assert "exists already" in capsys.readouterr().err
    assert main(["fix", str(folder), "--out", str(folder / "out")]) == 2 and main(["fix", str(folder), "--out", str(folder / "out")]) == 2
    assert not (folder / "out/out").exists()
    shutil.rmtree(folder / "out")
    assert (out / "cat90.jpg").stat().st_mtime_ns == old
    assert main(["fix", str(folder), "--in-place"]) == 2
    assert all(a.turn == 0 for _, a in check_all(folder))


def test_same_names_do_not_overwrite_each_other(tmp_path, capsys):
    for d, t in (("a", 90), ("b", 180)):
        (tmp_path / d).mkdir()
        (tmp_path / d / "x.jpg").write_bytes(jpeg(lying(rgb(), t)))
    assert main(["fix", str(tmp_path / "a"), str(tmp_path / "b"), "--out", str(tmp_path / "out")]) == 2
    assert "same place" in capsys.readouterr().err
    assert len(list((tmp_path / "out").iterdir())) == 1
    for d, name in (("a", "caf\u00e9.jpg"), ("b", "cafe\u0301.jpg")):  # two ways to write the same name
        (tmp_path / d / "x.jpg").rename(tmp_path / d / name)
    assert main(["fix", str(tmp_path / "a"), str(tmp_path / "b"), "--out", str(tmp_path / "out2")]) == 2
    assert main(["check", str(tmp_path / "a"), str(tmp_path / "a"), "--json"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 1 + 1


def test_command_line_mistakes(tmp_path, capsys):
    assert main(["check", str(tmp_path / "nothing.jpg")]) == 2
    for bad in (["fix", str(CAT)], ["fix", str(CAT), "--in-place", "--out", "x"], ["check", str(CAT), "--threads", "0"], []):
        with pytest.raises(SystemExit) as e:
            main(bad)
        assert e.value.code == 2


def test_any_file_name_can_be_printed_into_a_pipe(tmp_path):
    p = tmp_path / "日本 ünï 🚀.jpg"
    shutil.copy(CAT, p)
    r = subprocess.run([sys.executable, "-m", "thiswayup", "check", str(p)], check=False, capture_output=True, env={**os.environ, "PYTHONIOENCODING": "ascii"})
    assert r.returncode == 0 and "日本 ünï 🚀.jpg" in r.stdout.decode()


# ---- The engine ----


def test_basic_and_fast_loops_agree():
    v = _native.view(rgb(), (0, 0, 300, 300), False)
    a, b = _native.Net(True)(v), _native.Net(False)(v)
    assert np.abs(a - b).max() < 2e-3


def test_shrinking_matches_pillow():
    r = np.random.default_rng(0)
    for h, w in ((224, 224), (300, 451), (90, 70), (1100, 640), (1000, 230)):
        g = cv2.GaussianBlur(r.integers(0, 256, (h, w, 3), np.uint8), (5, 5), 0)
        want = np.asarray(Image.fromarray(g).resize((224, 224), Image.Resampling.BILINEAR), np.float32) / 255
        assert np.abs(_native.view(g, (0, 0, w, h), False) - want).max() < 1.6 / 255
        assert np.array_equal(_native.view(g[:, :, ::-1].copy(), (0, 0, w, h), True), _native.view(g, (0, 0, w, h), False))


def test_impossible_boxes_are_refused():
    g = rgb()
    for box in ((-1, 0, 10, 10), (0, 0, 0, 10), (0, 0, 9999, 10), (0, 0, math.nan, 10)):
        with pytest.raises(MemoryError):
            _native.view(g, box, False)


def test_a_damaged_network_file_is_noticed(monkeypatch):
    monkeypatch.setattr(Path, "read_bytes", lambda p: b"short")
    with pytest.raises(RuntimeError, match="damaged"):
        _native.Net()


def test_version():
    assert thiswayup.__version__ == "0.2.0"
    assert zlib.crc32(Path(_native.__file__).with_name("net.bin").read_bytes()) != 0


def test_halfway_between_two_turns_can_still_be_sure():
    g = page()
    for degrees in (40, 45, 50, 135):
        m = cv2.getRotationMatrix2D((425, 550), degrees, 1)
        a = check(cv2.warpAffine(g, m, (850, 1100))[270:830, 145:705])
        assert a.sure and abs((a.turn + a.tilt - degrees + 180) % 360 - 180) < 3


def test_pil_pictures_are_shown_first(tmp_path):
    p = tmp_path / "a.jpg"
    p.write_bytes(tagged(90, 6))
    im = Image.open(p)
    assert check(p) == check(im) and check(im).turn == 0
    p.write_bytes(tagged(180, 6))
    out = upright(Image.open(p))
    out.save(tmp_path / "b.jpg", exif=out.getexif())
    assert check(tmp_path / "b.jpg").turn == 0
    g = lying(cv2.cvtColor(rgb(), cv2.COLOR_RGB2GRAY), 90).astype(np.uint16) * 200
    for im in (Image.fromarray(g), Image.fromarray(g.astype(np.int32)), Image.fromarray(g.astype(np.float32))):
        assert check(im).turn == check(g).turn == 90 and upright(im).mode == im.mode


def test_one_bad_file_does_not_stop_the_rest(folder, monkeypatch, capsys):
    real = _api._look

    def look(g, bgr):
        if g.shape[:2] == (200, 300):
            raise cv2.error("something new")
        return real(g, bgr)

    monkeypatch.setattr(_api, "_look", look)
    r = check_all(folder)
    assert len(r) == 5 and len(r.skipped) == 2
    assert main(["check", str(folder)]) == 2 and "something new" in capsys.readouterr().err


def test_big_pictures_wait_for_each_other(monkeypatch):
    from thiswayup._picture import _Room

    room, most, now = _Room(), [0], [0]
    monkeypatch.setattr(room, "LIMIT", 100)
    lock = threading.Lock()

    def work(n):
        with room(n):
            with lock:
                now[0] += min(n, 100)
                most[0] = max(most[0], now[0])
            threading.Event().wait(0.002)
            with lock:
                now[0] -= min(n, 100)

    all_ = [threading.Thread(target=work, args=(n,)) for n in (60, 60, 30, 500, 10, 90) * 5]
    [t.start() for t in all_]
    [t.join() for t in all_]
    assert most[0] <= 100 and room.used == 0


def test_a_pipe_is_not_a_picture(tmp_path):
    if hasattr(os, "mkfifo"):
        os.mkfifo(tmp_path / "a.jpg")
        with pytest.raises(Unreadable, match="not a file"):
            check(tmp_path / "a.jpg")


# ---- Found by reviewers before the first release ----


@pytest.mark.parametrize("make", [lambda: tagged(180), lambda: jpeg(lying(rgb(), 180))])
def test_copies_never_touch_the_original(make, tmp_path, monkeypatch):
    b = make()
    d = tmp_path / "in"
    d.mkdir()
    p = d / "a.jpg"
    p.write_bytes(b)
    monkeypatch.chdir(d)
    assert main(["fix", "a.jpg", "--out", "."]) == main(["fix", str(d), "--out", str(d)]) == main(["fix", ".", "--out", "../in"]) == 2
    assert p.read_bytes() == b
    for n, link in enumerate((os.symlink, os.link)):
        out = tmp_path / f"out{n}"
        out.mkdir()
        try:
            link(p, out / "a.jpg")
        except OSError:
            continue  # Windows without the right to make links
        assert main(["fix", str(d), "--out", str(out)]) == 2
        for overwrite in (False, True):
            with pytest.raises(FileExistsError):
                fix(p, out / "a.jpg", overwrite=overwrite)
        assert p.read_bytes() == b
    fix("a.jpg", d / "a.jpg")  # the same path twice is how to ask for it
    assert check(p).turn == 0


def test_out_above_the_input(tmp_path, capsys):
    (tmp_path / "2020").mkdir()
    (tmp_path / "2020/a.jpg").write_bytes(tagged(90))
    assert main(["fix", str(tmp_path / "2020"), "--out", str(tmp_path)]) == 0
    assert check(tmp_path / "a.jpg").turn == 0 and check(tmp_path / "2020/a.jpg").turn == 90


@pytest.mark.parametrize("make", [lambda: tagged(180), lambda: jpeg(lying(rgb(), 180)), lambda: cv2.imencode(".png", lying(rgb(), 180)[:, :, ::-1])[1].tobytes()])
def test_changes_made_meanwhile_are_respected(make, tmp_path, monkeypatch):
    p = tmp_path / "a.jpg"
    p.write_bytes(make())
    real = _api.check

    def slow(b):
        p.write_bytes(b"a newer version")
        return real(b)

    monkeypatch.setattr(_api, "check", slow)
    with pytest.raises(OSError, match="another program"):
        fix(p, p)
    assert p.read_bytes() == b"a newer version" and len(list(tmp_path.iterdir())) == 1


def test_only_a_tag_is_written_in_place(tmp_path):
    p = tmp_path / "a.png"
    old = b"\x89PNG\r\n\x1a\n" + bytes(1000)
    p.write_bytes(old)
    before = p.stat().st_ino
    _api._change(p, old, old[:-1] + b"x")
    assert p.read_bytes()[-1:] == b"x" and (os.name == "nt" or p.stat().st_ino != before)


@pytest.mark.skipif(sys.platform != "darwin", reason="Mac access lists")
def test_access_lists(tmp_path):
    for rule, works in (("everyone deny delete", False), ("everyone deny writeattr", True)):
        p = tmp_path / "a.jpg"
        p.write_bytes(jpeg(lying(rgb(), 90)))
        p.chmod(0o644)
        subprocess.run(["chmod", "+a", rule, str(p)], check=True)
        try:
            fix(p, p)
            assert works or check(p).turn == 0
        except OSError:
            assert not works and check(p).turn == 90
        assert [x.name for x in tmp_path.iterdir()] == ["a.jpg"] and p.stat().st_mode & 0o777 == 0o644
        assert rule.split(" ", 1)[1] in subprocess.run(["/bin/ls", "-le", str(p)], check=True, capture_output=True, text=True).stdout
        subprocess.run(["chmod", "-N", str(p)], check=True)
        p.unlink()


@pytest.mark.parametrize("links", [True, False])
def test_new_files_appear_whole(tmp_path, monkeypatch, links):
    p, q = tmp_path / "a.jpg", tmp_path / "b.jpg"
    p.write_bytes(tagged(90))

    def none(a, b):
        raise OSError("no links on this disk")

    if not links:
        monkeypatch.setattr(os, "link", none)
    fix(p, q)
    assert check(q).turn == 0 and sorted(x.name for x in tmp_path.iterdir()) == ["a.jpg", "b.jpg"]
    with pytest.raises(FileExistsError):
        _api._create(p, q, b"x")
    assert check(q).turn == 0 and sorted(x.name for x in tmp_path.iterdir()) == ["a.jpg", "b.jpg"]


def with_chunks(before=(), after=(), end=b"", mode="RGB"):
    f = io.BytesIO()
    Image.fromarray(lying(rgb(), 90)).convert(mode).save(f, "PNG")
    c = list(_meta._chunks(f.getvalue()))
    i = [n for n, _ in c].index(b"IDAT")
    return _meta._PNG + b"".join(_meta._chunk(n, d) for n, d in [*c[:i], *before, *c[i:-1], *after, c[-1]]) + end


def test_png_extras_are_kept_or_refused():
    before = [(b"mDCV", bytes(24)), (b"cLLI", bytes(8)), (b"bKGD", bytes(6)), (b"sPLT", b"x\0\x08"), (b"caBX", b"who made it"), (b"prVt", b"private")]
    after = [(b"tEXt", b"Title\0Ann"), (b"abCd", b"more")]
    b = with_chunks([*before, (b"iDOT", bytes(28))], after, b"a film behind it")
    new = _meta.turn_png(b, 90)
    c = list(_meta._chunks(new))
    i = [n for n, _ in c].index(b"IDAT")
    assert c[1:i] == before and [x for x in c[i:-1] if x[0] != b"IDAT"] == after and new.endswith(b"a film behind it")
    assert np.array_equal(cv2.imdecode(np.frombuffer(new, np.uint8), 1)[:, :, ::-1], rgb())
    for name in (b"prVW", b"mkBS"):
        with pytest.raises(ValueError, match=name.decode()):
            _meta.turn_png(with_chunks([(name, b"layers")]), 90)


def test_jpeg_extras_survive_levelling():
    b = jpeg(_api._straighten(page(), -6, page=True))
    extra = [(0xE3, b"Meta\0\0abc"), (0xEB, b"JP who made it"), (0xEC, b"Ducky"), (0xEF, b"Q"), (0xE2, b"something else")]
    new = _meta.resave(b[:2] + b"".join(_meta._segment(m, d) for m, d in extra) + b[2:], lambda g: g)
    got = [(m, new[a:z]) for m, a, z in _meta._segments(new)]
    assert [x for x in got if x in extra] == extra


@pytest.mark.parametrize("mode", ["I;16", "I", "F", "1", "L", "LA", "P", "RGB", "RGBA", "CMYK", "I;16B"])
def test_pil_modes_can_be_straightened(mode):
    g = cv2.cvtColor(page(), cv2.COLOR_RGB2GRAY)
    if mode in ("I;16", "I", "F", "I;16B"):
        im = Image.fromarray((g.astype(np.uint16) * 257).astype({"I;16": np.uint16, "I": np.int32, "F": np.float32, "I;16B": ">u2"}[mode]))
        full = 65535
    else:
        im, full = Image.fromarray(page()).convert(mode), 255
    im.info["icc_profile"] = b"a profile"
    out = _api._straighten_pil(im, 5, True)
    v = np.asarray(out).astype(float)
    v = v[:, :, :3] if v.ndim == 3 and mode != "LA" else v[:, :, 0] if v.ndim == 3 else v
    assert out.mode == {"1": "L", "P": "RGB", "CMYK": "RGB", "I;16B": "I;16"}.get(mode, mode)
    assert v.max() > 0.95 * full and v.min() < 0.3 * full and 0.85 * full < v.mean() < full
    assert ("icc_profile" in out.info) == (mode != "CMYK")


def test_a_few_bright_pixels_change_nothing():
    g = lying(rgb(), 90)
    for x, much in ((g / 255.0, 1.5), (g.astype(np.float32), 300), (g.astype(np.int32), 256), (g.astype(np.int32), 60000)):
        x = x.copy()
        x[0, 0] = much
        a = check(x)
        assert a.turn == 90 and a.sure
    r = np.random.default_rng(0).integers(0, 65536, (50, 60, 4)).astype(np.uint16)
    assert abs(_picture_bytes(r).astype(int) - np.rint(r / 257)).max() <= 1


def _picture_bytes(g):
    from thiswayup._picture import _to_bytes

    return _to_bytes(g)


def test_size_is_known_before_opening():
    from thiswayup._picture import weight

    g = np.zeros((300, 500, 3), np.uint8)
    im = Image.fromarray(g)
    for kind, k, want in (("JPEG", {}, 3), ("PNG", {}, 4), ("WEBP", {}, 4), ("WEBP", {"lossless": True}, 4), ("WEBP", {"exif": b"Exif\0\0II*\0\x08\0\0\0\0\0\0\0\0\0"}, 4)):
        f = io.BytesIO()
        im.save(f, kind, **k)
        assert weight(f.getvalue()) == 300 * 500 * want, (kind, k)
    assert weight(cv2.imencode(".png", np.zeros((300, 500, 4), np.uint16))[1].tobytes()) == 300 * 500 * 8
    assert weight(b"BM" + bytes(100)) > 1e7


@pytest.mark.skipif(os.name == "nt", reason="links need extra rights on Windows")
def test_same_words_different_place(tmp_path):
    (tmp_path / "far/sub").mkdir(parents=True)
    (tmp_path / "here").mkdir()
    (tmp_path / "here/link").symlink_to(tmp_path / "far/sub")
    p = tmp_path / "far/a.jpg"
    p.write_bytes(tagged(90))
    fix(f"{tmp_path}/here/link/../a.jpg", tmp_path / "here/a.jpg")
    assert check(p).turn == 90 and check(tmp_path / "here/a.jpg").turn == 0


@pytest.mark.skipif(os.name == "nt", reason="hard links are rare there")
def test_one_file_with_many_names(tmp_path, capsys):
    p = tmp_path / "0.jpg"
    p.write_bytes(tagged(90))
    for n in range(1, 6):
        os.link(p, tmp_path / f"{n}.jpg")
    assert main(["check", str(tmp_path), "--json"]) == 0 and len(capsys.readouterr().out.splitlines()) == 6
    assert main(["fix", str(tmp_path), "--in-place"]) == 2
    err = capsys.readouterr().err
    assert err.count("the same file as") == 5 and "another program" not in err and check(p).turn == 0
    if (tmp_path / "0.JPG").exists():  # a disk that ignores capitals
        for n in range(1, 6):
            (tmp_path / f"{n}.jpg").unlink()
        assert main(["check", str(p), str(tmp_path / "0.JPG"), "--json"]) == 0 and len(capsys.readouterr().out.splitlines()) == 1


def test_leftovers_and_earlier_results(tmp_path):
    d = tmp_path / "Ph"
    d.mkdir()
    (d / "a.jpg").write_bytes(tagged(90))
    (d / ".thiswayup-x1.jpg").write_bytes(b"half")
    out = tmp_path / "ph/out" if (tmp_path / "ph").exists() else d / "out"
    assert main(["fix", str(d), "--out", str(out)]) == 0
    assert main(["fix", str(d), "--out", str(out)]) == 2  # it exists already
    assert [x.name for x in (d / "out").iterdir()] == ["a.jpg"]


def test_python_closes_quietly():
    code = f"import thiswayup, sys; a = thiswayup.check({str(DATA / 'cat.jpg')!r}); sys.modules['thiswayup._native']._L = None; print(a.turn)"
    r = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "0" and r.stderr == ""
