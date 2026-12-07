#!/usr/bin/env python3
"""Build the portable C11 shared library (`libphoton2`) with zero external build tools."""

from __future__ import annotations

from pathlib import Path
import platform
import shutil
import subprocess
import sys


def _find_compiler() -> tuple[str, list[str]]:
    system = platform.system()
    if system == "Darwin":
        clt_clang = Path("/Library/Developer/CommandLineTools/usr/bin/clang")
        clt_sdk = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk")
        if clt_clang.is_file() and clt_sdk.is_dir():
            return str(clt_clang), ["-isysroot", str(clt_sdk)]
    for cand in ("clang", "gcc", "cc"):
        found = shutil.which(cand)
        if found:
            return found, []
    raise RuntimeError("No C11 compiler (clang/gcc) found in PATH or CommandLineTools.")


def build_native() -> Path:
    root = Path(__file__).resolve().parent.parent
    src = root / "csrc" / "photon2_core.c"
    inc = root / "include"
    system = platform.system()
    if system == "Darwin":
        ext = ".dylib"
        shared_flags = ["-dynamiclib"]
    elif system == "Windows":
        ext = ".dll"
        shared_flags = ["-shared"]
    else:
        ext = ".so"
        shared_flags = ["-shared", "-fPIC"]

    out = root / "src" / "photon2" / f"_libphoton2{ext}"
    cc, extra_sys = _find_compiler()
    cmd = [
        cc,
        "-std=c11",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        *extra_sys,
        *shared_flags,
        f"-I{inc}",
        str(src),
        "-lm",
        "-o",
        str(out),
    ]
    print("Compiling:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"Built native C11 library: {out} ({out.stat().st_size:,} bytes)")
    return out


if __name__ == "__main__":
    build_native()
    sys.exit(0)
