"""Compares the browser version's engine with the package's on the same pictures. Needs node.

    python web/check.py some-folder/
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from thiswayup import _api, _native, _picture

SCRIPT = """
const fs = require("fs"), dir = process.argv[1], w = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(dir + "/thiswayup.wasm")), {}).exports;
w._initialize(); new Uint8Array(w.memory.buffer).set(fs.readFileSync(dir + "/net.bin"), w.bytes_at()); if (!w.start()) throw "no engine";
const all = fs.readFileSync(process.argv[2]), n = 448 * 448 * 4, out = [], ms = [];
for (let i = 0; i < all.length; i += n) { new Uint8Array(w.memory.buffer).set(all.subarray(i, i + n), w.square_at()); const t = performance.now(); w.look(448, 0, 0, 448); ms.push(performance.now() - t); out.push([...new Float32Array(w.memory.buffer, w.scores_at(), 120)]); }
console.log(JSON.stringify({ out, ms }));
"""
here = Path(__file__).parent
want, raw = [], []
for p in _api._files(Path(sys.argv[1]))[:200]:
    g, _ = _picture.pixels(p)
    g = cv2.cvtColor(cv2.resize(g[:, :, :3], (448, 448), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGBA)
    raw.append(g.tobytes())
    want.append(_native.net()(_native.view(g, (0, 0, 448, 448), False)))
with tempfile.NamedTemporaryFile(suffix=".bin") as f:
    f.write(b"".join(raw))
    f.flush()
    r = json.loads(subprocess.run(["node", "-e", SCRIPT, str(here.parent / "docs/demo"), f.name], capture_output=True, check=True, text=True).stdout)
got, want = np.array(r["out"]), np.array(want)
print(f"{len(want)} pictures: largest difference {np.abs(got - want).max():.4f}, same best angle on {(got.argmax(1) == want.argmax(1)).mean():.1%}, {np.median(r['ms']):.0f} ms each")
