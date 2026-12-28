"""How often is it right on your own photos?

    python tools/measure.py folder-of-upright-photos/

Every photo is placed in a random direction, saved as JPEG while lying like that (so that traces of saving say nothing
about the top), and checked.
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import thiswayup
from thiswayup import _picture
from thiswayup._api import _list


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--list", help="text file with the names to use, one in each line")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    files = _list(a.folder)
    if a.list:
        want = set(Path(a.list).read_text().split())
        files = [f for f in files if f.name in want]
    r = np.random.default_rng(a.seed)
    jobs = list(zip(files, r.integers(0, 4, len(files)).tolist(), r.integers(60, 96, len(files)).tolist()))

    def one(job):
        path, k, quality = job
        try:
            g, _ = _picture.pixels(path, small=False)
        except thiswayup.Unreadable:
            return None
        x = thiswayup.check(cv2.imencode(".jpg", np.rot90(g, k), [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes())
        return (x.turn - 90 * k) % 360, x.sure, abs(x.tilt)

    cv2.setNumThreads(1)
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        got = np.array([g for g in pool.map(one, jobs) if g is not None], float)
    off, sure, tilt = got.T
    ok = off == 0
    s = sure == 1
    again = np.random.default_rng(0).integers(0, len(ok), (4000, len(ok)))
    lo, hi = np.percentile(100 * ok[again].mean(1), [2.5, 97.5])
    print(f"{len(ok)} pictures: right {100 * ok.mean():.1f}% (95% range {lo:.1f} to {hi:.1f}), upside down {(off == 180).sum()}, sideways {(off % 180 == 90).sum()}")
    print(f"sure about {100 * s.mean():.1f}%, right on {100 * ok[s].mean():.1f}% of those ({(~ok & s).sum()} wrong); not sure: right on {100 * ok[~s].mean():.0f}%")
    print(f"typical tilt read: {np.median(tilt[ok]):.1f} degrees")


if __name__ == "__main__":
    main()
