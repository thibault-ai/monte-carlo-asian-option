"""
Build & install mc_engine (C++/pybind11 extension) via pip.

Usage
-----
    pip install pybind11 cmake
    pip install -e .          # builds in-place, editable
    pip install .             # standard install
"""
import subprocess
import sys
import os
from pathlib import Path
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext


class CMakeBuild(build_ext):
    def build_extension(self, ext):
        build_dir = Path(self.build_temp) / ext.name
        build_dir.mkdir(parents=True, exist_ok=True)

        cmake_args = [
            f"-DCMAKE_BUILD_TYPE=Release",
            f"-DPYTHON_EXECUTABLE={sys.executable}",
        ]

        subprocess.check_call(
            ["cmake", str(Path(__file__).parent), *cmake_args],
            cwd=build_dir,
        )
        subprocess.check_call(
            ["cmake", "--build", ".", "--config", "Release", "--", "-j4"],
            cwd=build_dir,
        )


setup(
    name="mc_engine",
    version="1.0.0",
    author="Thibault Tatou",
    description="Monte Carlo variance reduction — C++/pybind11 backend",
    ext_modules=[Extension("mc_engine", sources=[])],
    cmdclass={"build_ext": CMakeBuild},
    python_requires=">=3.9",
    install_requires=["numpy", "plotly", "pandas", "scipy"],
    zip_safe=False,
)
