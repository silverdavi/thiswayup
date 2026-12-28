from __future__ import annotations

import argparse
import json
import os
import sys
import unicodedata
from pathlib import Path

from . import __version__
from ._api import WORTH, Answer, _each, _files, _fix, check, why
from ._picture import NO_HEIC


def _words(a: Answer, changed: bool) -> str:
    s = f"turn {a.turn}" if a.turn else "upright"
    s += f", tilt {a.tilt:+g}" if abs(a.tilt) >= WORTH[False] else ""
    return s if a.sure else f"{s} (a guess)" if changed else "not sure"


def _pictures(a, skipped: dict) -> list[tuple[Path, Path]]:
    """(picture, its name below the folder it was found in), each picture once"""
    out, seen = [], {}
    own = Path(a.out).resolve() if a.cmd == "fix" and a.out else None
    for p in map(Path, a.paths):
        if p.is_dir():
            found = [(f, f.relative_to(p)) for f in _files(p)]
            if own and own.exists() and any(map(p.samefile, own.parents)):  # results of an earlier run
                found = [x for x in found if not any(map(own.samefile, x[0].resolve().parents))]
        elif os.path.lexists(p):
            found = [(p, Path(p.name))]
        else:
            skipped[str(p)] = "no such file or folder"
            continue
        for f, name in found:
            if a.cmd == "fix" and a.in_place and p.is_dir() and f.is_symlink():
                skipped[str(f)] = f"a link to {os.path.realpath(f)}; name that file to change it"
                continue
            try:
                s = f.stat()
            except OSError:
                out.append((f, name))  # reading it will say what is wrong
                continue
            first = seen.setdefault((s.st_dev, s.st_ino), f)
            if first == f or f.is_symlink() or (s.st_nlink > 1 and not (a.cmd == "fix" and a.in_place)):
                out.append((f, name))
            elif s.st_nlink > 1:
                skipped[str(f)] = f"the same file as {first}; run it again if this one still lies wrong"
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="thiswayup", description="Finds out which way is up in photos and scans, and turns them upright.")
    p.add_argument("--version", action="version", version=f"thiswayup {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="say which way is up; changes nothing")
    f = sub.add_parser("fix", help="write upright copies, or turn the files themselves")
    for s in (c, f):
        s.add_argument("paths", nargs="+", metavar="picture-or-folder")
        s.add_argument("--json", action="store_true", help="print JSON, one line for each picture")
        s.add_argument("--threads", type=int, help="how many pictures to work on at once")
    where = f.add_mutually_exclusive_group(required=True)
    where.add_argument("--out", metavar="FOLDER", help="write copies here; existing files are never replaced")
    where.add_argument("--in-place", action="store_true", help="change the files themselves")
    f.add_argument("--level", action="store_true", help="also straighten crooked pictures (crops photos a little; JPEGs are saved again)")
    f.add_argument("--guess", action="store_true", help="also turn pictures when the answer is not sure")
    a = p.parse_args(argv)
    if a.threads is not None and a.threads < 1:
        p.error("--threads must be 1 or more")
    for stream in (sys.stdout, sys.stderr):  # so any file name can be printed, also into a pipe on Windows
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="surrogateescape")
    try:
        return _run(a)
    except BrokenPipeError:  # for example `thiswayup check photos | head`
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 1
    except KeyboardInterrupt:
        return 130


def _run(a) -> int:
    skipped: dict[str, str] = {}
    names = dict(_pictures(a, skipped))
    if a.cmd == "fix" and a.out:
        taken: dict[str, Path] = {}
        for path, name in list(names.items()):  # names that are the same file on some disks
            clash = taken.setdefault(unicodedata.normalize("NFC", str(name)).casefold(), path)
            if clash != path:
                del names[path]
                skipped[str(path)] = f"another picture with this name goes to the same place: {clash}"

    def do(path: Path) -> tuple[Answer, bool]:
        if a.cmd == "check":
            return check(path), False
        if a.in_place:
            return _fix(path, path, a.level, a.guess, overwrite=False, in_place=True)
        target = Path(a.out) / names[path]
        target.parent.mkdir(parents=True, exist_ok=True)
        return _fix(path, target, a.level, a.guess, overwrite=False, in_place=False)

    count = turned = unsure = 0
    for path, got in _each(do, names, a.threads):
        if isinstance(got, Exception):
            skipped[str(path)] = why(got)
            continue
        answer, changed = got
        count += 1
        turned += changed if a.cmd == "fix" else answer.sure and answer.turn != 0
        unsure += not answer.sure
        if a.json:
            print(json.dumps({"path": str(path), **answer._asdict(), **({"changed": changed} if a.cmd == "fix" else {})}), flush=True)
        else:
            print(f"{_words(answer, changed):24} {path}", flush=True)
    for path, reason in skipped.items():
        if a.json:
            print(json.dumps({"path": path, "error": reason}))
        elif reason != NO_HEIC:
            print(f"skipped {path}: {reason}", file=sys.stderr)
    heic = list(skipped.values()).count(NO_HEIC)
    if heic and not a.json:
        print(f"skipped {heic} HEIC photo{'s' * (heic > 1)}. {NO_HEIC}", file=sys.stderr)
    if not a.json and count + len(skipped) > 1:
        verb = "changed" if a.cmd == "fix" else "to turn"
        print(f"{count} pictures: {turned} {verb}, {unsure} not sure" + (f", {len(skipped)} skipped" if skipped else ""), file=sys.stderr)
    return 2 if skipped else 0


if __name__ == "__main__":
    sys.exit(main())
