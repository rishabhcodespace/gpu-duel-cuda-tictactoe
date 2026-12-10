#!/usr/bin/env python3
"""Compile the CUDA move evaluator using the installed NVIDIA CUDA toolkit."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main() -> int:
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        print(
            "nvcc was not found. Install/activate the NVIDIA CUDA toolkit, "
            "then run this script again.",
            file=sys.stderr,
        )
        return 2

    executable = ROOT / ("gpu_player.exe" if sys.platform == "win32" else "gpu_player")
    command = [
        nvcc,
        "-O2",
        "-std=c++14",
        str(ROOT / "gpu_player.cu"),
        "-o",
        str(executable),
    ]
    print("Building CUDA player:")
    print(" ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)
    print(f"Built: {executable}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
