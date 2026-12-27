"""Draws docs/examples.jpg with thiswayup itself. Photos: see the README."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import thiswayup

here = Path(__file__).parent
KRAFT, INK, SIDE, GAP = (211, 165, 107), (33, 20, 9), 300, 24
JOBS = [("astronaut", 135 + 45, 0), ("cat", 90, 0), ("letter", 0, 8), ("rocket", 270, -6), ("coffee", 180, 0)]


def lay(name, turn, tilt):
    """The photo lying the wrong way, without empty corners."""
    g = cv2.imread(str(here / f"demo/{name}.jpg"))[:, :, ::-1]
    if tilt:
        g = thiswayup._api._straighten(np.ascontiguousarray(g), -tilt, name == "letter")
    return np.ascontiguousarray(np.rot90(g, turn // 90))


def fit(g):
    im = Image.fromarray(g)
    im.thumbnail((SIDE, SIDE), Image.Resampling.LANCZOS)
    return im


def main():
    try:
        font = ImageFont.truetype("Arial Narrow Bold.ttf", 34)
    except OSError:
        font = ImageFont.load_default(32)
    w = GAP + len(JOBS) * (SIDE + GAP)
    page = Image.new("RGB", (w, 2 * SIDE + 190), KRAFT)
    d = ImageDraw.Draw(page)
    for i, job in enumerate(JOBS):
        g = lay(*job)
        a = thiswayup.check(g)
        print(job, a)
        for y, im in ((GAP, fit(g)), (SIDE + 120 + GAP, fit(thiswayup.upright(g, level=True)))):
            x = GAP + i * (SIDE + GAP) + (SIDE - im.width) // 2
            page.paste(im, (x, y + (SIDE - im.height) // 2))
        words = (f"turn {a.turn}°" if a.turn else "") + (", " if a.turn and abs(a.tilt) >= 3 else "") + (f"tilt {abs(a.tilt):.0f}°" if abs(a.tilt) >= 3 else "")
        x, y = GAP + i * (SIDE + GAP) + SIDE / 2, SIDE + GAP + 26
        n = d.textlength(words, font)
        d.text((x - n / 2 - 22, y), words, INK, font)
        ax, ay = x + n / 2 + 6, y + 6
        d.polygon([(ax, ay + 16), (ax + 7, ay + 16), (ax + 7, ay + 30), (ax + 17, ay + 30), (ax + 17, ay + 16), (ax + 24, ay + 16), (ax + 12, ay)][::1], INK)
    page.save(here / "examples.jpg", quality=88)


if __name__ == "__main__":
    main()
