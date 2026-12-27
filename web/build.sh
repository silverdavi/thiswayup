#!/bin/sh
# Builds docs/demo/thiswayup.wasm. Needs Zig's C compiler: pip install ziglang==0.16.0 (or set ZIG).
set -e
cd "$(dirname "$0")"
${ZIG:-python -m ziglang} cc -target wasm32-wasi -mcpu=generic+simd128+bulk_memory+nontrapping_fptoint -O3 -fno-math-errno -fvisibility=hidden demo.c \
  -mexec-model=reactor -Wl,--gc-sections -Wl,--strip-all -Wl,-z,stack-size=1048576 \
  -Wl,--export=bytes_at -Wl,--export=bytes_size -Wl,--export=start -Wl,--export=square_at -Wl,--export=view_at -Wl,--export=scores_at -Wl,--export=look \
  -o ../docs/demo/thiswayup.wasm
cp ../src/thiswayup/net.bin ../docs/demo/net.bin
ls -l ../docs/demo/thiswayup.wasm
