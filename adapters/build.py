#!/usr/bin/env python3.10
"""The build adapter of the mf project (contract: .core/contracts/README.md, section 4).

    build.py TREE materialise|build|install --prefix DIR [--target T]

TREE is the core's {tree:mf}: the pinned MF-LBM-CUDA commit plus the patch
series. `build` compiles it with HIP for the target's arch in both precisions
into DIR/sp and DIR/dp (adapters/mf_build.py). `install` does the same (the
library installs nothing beyond its executable). `materialise` has nothing to
do: the core materialises the tree.

Exit 0 built; 1 the build ran and failed (the compiler's output on stdout);
2 it could not run.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mf_build  # noqa: E402


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="build.py")
    p.add_argument("tree", type=Path)
    p.add_argument("verb", choices=("materialise", "build", "install"))
    p.add_argument("--prefix", type=Path, required=True)
    p.add_argument("--target", default="gfx1100")
    try:
        a = p.parse_args(argv)
    except SystemExit:
        return 2
    if a.verb == "materialise":
        return 0
    try:
        a.prefix.mkdir(parents=True, exist_ok=True)
        failed = False
        for precision in ("sp", "dp"):
            ok, log, exe = mf_build.build(a.tree, a.prefix, a.target, precision)
            print(f"==== build {precision} ====")
            print(log)
            if not ok:
                failed = True
                break
            print(f"built {exe}")
    except mf_build.CouldNotRun as e:
        print(f"build adapter: could not run: {e}", file=sys.stderr)
        return 2
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
