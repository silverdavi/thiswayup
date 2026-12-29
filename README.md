# thiswayup

Finds out which way is up in a photo or a scan, and turns it upright. thiswayup is a Python package and command-line tool that detects image orientation from the picture itself, so it works when the EXIF tag is missing or wrong.

**[Try it in your browser](https://silverdavi.github.io/thiswayup/)**: spin a photo and watch it find the top. Nothing is uploaded.

![Five pictures lying the wrong way, and the same five after thiswayup turned them: an astronaut, a cat, a crooked letter, a rocket and a cup of coffee.](https://raw.githubusercontent.com/silverdavi/thiswayup/main/docs/examples.jpg)

```python
import thiswayup

thiswayup.check("photo.jpg")            # Answer(turn=90, tilt=1.2, confidence=0.99, sure=True)
thiswayup.upright("photo.jpg")          # the picture, turned upright
thiswayup.fix("photo.jpg", "new.jpg")   # an upright copy, with nothing lost
```

It is a 2 MB download that needs only NumPy and OpenCV. A photo takes 10 to 25 ms on one processor core, opening it included (Apple M5 Ultra), and 5,000 photos took 18 seconds on all of them. No graphics card, no server, and nothing more to download.

## When to use it

- When photos or scanned pages are sideways or upside down and have no orientation tag, or a wrong one.
- To check a whole folder, and change only the pictures it is sure about.

**Use something else** if the orientation tag is right and only has to be applied (Pillow's `ImageOps.exif_transpose`), or for PDF files, unless you turn the pages into pictures first.

For AI coding agents there is a short guide in plain text: [llms.txt](https://silverdavi.github.io/thiswayup/llms.txt).

## Install

```bash
pip install thiswayup
```

Python 3.10 or newer, on Mac, Windows or Linux. There are no ready-made packages for Alpine Linux.

**iPhone photos (HEIC)** need one more small package, and take longer to open than JPEGs:

```bash
pip install "thiswayup[heic]"
```

## Use

Pictures can be paths, bytes, NumPy arrays (RGB order) or PIL images.

| The answer has | |
|---|---|
| `turn` | 0, 90, 180 or 270: degrees to turn it **clockwise** to put it upright |
| `tilt` | the last few degrees to make it level, also clockwise |
| `confidence` | 0.25 (a guess) to 1 |
| `sure` | `True` when the confidence is 0.85 or more |

```python
r = thiswayup.check_all("my_photos/")        # searched all the way down
for path, answer in r:
    print(path, answer)
r.skipped                                    # files that could not be opened, and why

thiswayup.upright(image, level=True)         # also straighten it
```

- **When it is not sure, it changes nothing**, unless you ask for its best guess with `guess=True`.
- **`fix` loses nothing.** A JPEG only gets a new orientation tag; the photo inside stays byte for byte the same, and so do its date, place and colour profile. PNGs are saved without loss. A program that ignores orientation tags will still show the JPEG the old way; use `upright` if you need the pixels turned.
- **`fix` never replaces another file** unless you say `overwrite=True`. To change a file itself, give the same path twice.
- **`level=True` straightens too.** A photo is cropped a little so no empty corners show. A page keeps everything on it. A JPEG has to be saved again for this, at quality 95. Print-colour (CMYK) JPEGs and JPEGs with a second picture inside are refused, because something would be lost. So are PNGs that hold a drawing program's private data.
- **Photos with an orientation tag**, like most phone photos, are judged the way they are shown.
- `fix` works on JPEG and PNG. `check` and `upright` also read WebP, TIFF and BMP, plus GIF with a recent OpenCV, and HEIC with the package above, but not AVIF on most computers. `fix` copies a HEIC photo that is upright already, but cannot turn one.

From the terminal (add `--json` for scripts):

```bash
thiswayup check my_photos/
thiswayup fix my_photos/ --out upright/
thiswayup fix scans/ --out straight/ --level
```

`--out` never replaces a file. `--in-place` changes the files themselves, but not read-only ones or links to files elsewhere.

## How good is it?

| | 2,000 photos | 199 scanned forms |
|---|---|---|
| Right | 96.1% | 99.5% |
| Says it is sure | 91.5% | 94.5% |
| Right when it is sure | **99.1%** | **99.5%** |
| A much bigger network, for comparison | 98.2% | 99.5% |

Every picture was turned in a random direction and saved as JPEG while lying like that. The package got them after all its settings were fixed.

- **Photos:** COCO val2017. None of them was used for training or for choosing settings, though earlier versions of the network were also scored on them. With 2,000 photos, the 96.1% could really be anywhere from 95.2% to 96.9%.
- **Scans:** old office forms from FUNSD, in small copies 416 dots wide, never trained on. The rule for looking closer at pages was chosen while looking at these same scans, so expect a little less on yours.
- **The bigger network** is [this 80 MB model](https://github.com/duartebarbosadev/deep-image-orientation-detection). It is better on photos, so choose it if you need the last two percent and don't mind the size. It was trained on COCO too, and may have seen these photos.
- **Tilt** is typically off by about 2 degrees on photos, and by a tenth of a degree or less on pages.
- **Not tested:** drawings, screenshots, and phone photos straight from the camera. Pictures taken straight down, close-ups, patterns and night skies often have no clear top.

## How it works

The network looks at the picture in all four turns with the same small set of weights, and gives each turn 30 scores, one for every 3 degrees of tilt. Together they cover the whole circle, so one look gives both the turn and the tilt.

- When the middle of a photo doesn't settle it, the two ends are looked at as well.
- Pages have small print, so they are also looked at from closer by. Their tilt is then fine-tuned by finding the angle at which the lines of print stand out most.

The network is a MobileNetV3-small (938,262 numbers), started from ImageNet weights and trained on 118,000 COCO photos and 23,000 pages drawn by a script. It learned partly from a bigger network that had itself learned from an image captioner. While training, every photo was saved as JPEG lying in a random direction; otherwise a network learns to read the traces of saving instead of the picture, looks wonderful in tests, and fails on real files.

The engine is one C file, included in the package. [`tools/measure.py`](https://github.com/silverdavi/thiswayup/blob/main/tools/measure.py) runs the same test on your own photos.

## Credits

Photos: NASA (astronaut, public domain), Stefan van der Walt (cat, CC0), SpaceX (rocket, public domain), Rachel Michetti (coffee, CC0). MIT licence.
