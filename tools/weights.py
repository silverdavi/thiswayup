"""tools/weights.py MODEL.onnx : writes src/thiswayup/net.bin, the network's numbers as 16-bit floats in the order engine.c reads them. Needs `pip install onnx`."""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

g = onnx.load(sys.argv[1]).graph
at = {i.name: numpy_helper.to_array(i) for i in g.initializer}
out = []
for n in g.node:
    if n.op_type == "Conv":
        w, b = at[n.input[1]], at[n.input[2]]  # outputs, inputs, height, width
        print(n.name.split("/")[-2] if "/" in n.name else n.name, w.shape)
        if w.shape[1] == 1 and w.shape[2] > 1:
            out += [w[:, 0].reshape(len(w), -1).T, b]  # one filter per channel: place first
        else:
            out += [w.transpose(2, 3, 1, 0).reshape(-1, len(w)), b]  # input first, output last
    elif n.op_type == "Gemm":
        out += [at[n.input[1]].T, at[n.input[2]]]
flat = np.concatenate([x.ravel() for x in out])
half = flat.astype("<f2")
assert np.isfinite(half).all()
Path(__file__).parent.parent.joinpath("src/thiswayup/net.bin").write_bytes(half.tobytes())
print(len(flat), "numbers,", half.nbytes, "bytes, largest rounding", np.abs(half - flat).max())
