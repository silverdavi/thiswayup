import sys

from setuptools import Extension, setup

flags = ["/O2"] if sys.platform == "win32" else ["-O3", "-fno-math-errno", "-fvisibility=hidden"]

setup(
    ext_modules=[Extension("thiswayup._engine", ["src/thiswayup/_engine.c"], extra_compile_args=flags, py_limited_api=True)],
    options={"bdist_wheel": {"py_limited_api": "cp310"}},
)
