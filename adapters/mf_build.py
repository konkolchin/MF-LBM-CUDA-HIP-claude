#!/usr/bin/env python3.10
"""Build MF-LBM-CUDA (the tree the core materialised) with HIP for one target, per precision.

The recipe mirrors the library's own Makefile file set: every src/*.cu and
src/*.cpp, compiled with -I includes and relocatable device code (-fgpu-rdc,
the Makefile's -rdc=true), then linked. Every compile is a HIP compile with an
explicit --offload-arch from the target profile; the device flags the runtime
keeps (AEC_DEVICE_FLAGS) follow the project's own flags.

The precision is passed as -DPRECISION=SINGLE_PRECISION|DOUBLE_PRECISION. The
library's includes/solver_precision.h defines PRECISION itself; until a patch
makes it overridable the header wins, which is why every run checks the
"Solver precision:" line the program prints.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
PRECISIONS = {"sp": "SINGLE_PRECISION", "dp": "DOUBLE_PRECISION"}
PRECISION_LINE = {"sp": "Solver precision: Single precision", "dp": "Solver precision: Double precision"}


class CouldNotRun(Exception):
    """A missing tool or bad input: the adapter exits 2."""


def device_flags() -> list[str]:
    return os.environ.get("AEC_DEVICE_FLAGS", "").split()


# The arch of each target of this project, for a run where no profile is at hand (the
# delivery_isolated copy carries adapters/ and refs/ only: no project, no core). A profile, when
# present, decides; it must agree with this table.
KNOWN_ARCH = {"gfx1100": "gfx1100"}


def target_arch(target: str) -> str:
    for d in (PROJECT / "targets", PROJECT / ".core" / "amd" / "targets"):
        p = d / f"{target}.yaml"
        if p.is_file():
            m = re.search(r"^arch:\s*(\S+)\s*$", p.read_text(), re.M)
            if m:
                if target in KNOWN_ARCH and KNOWN_ARCH[target] != m.group(1):
                    raise CouldNotRun(f"target {target!r}: profile arch {m.group(1)} is not the "
                                      f"adapter's {KNOWN_ARCH[target]}")
                return m.group(1)
    if target in KNOWN_ARCH:
        return KNOWN_ARCH[target]
    raise CouldNotRun(f"no target profile with an arch for {target!r}")


def hipcc() -> str:
    for c in (shutil.which("hipcc"), "/opt/rocm/bin/hipcc"):
        if c and Path(c).is_file():
            return c
    raise CouldNotRun("hipcc not found")


def build(tree: Path, out: Path, target: str, precision: str) -> tuple[bool, str, Path]:
    """Compile and link; returns (ok, combined log, binary path)."""
    tree = Path(tree).resolve()
    out = Path(out).resolve()
    if not (tree / "src").is_dir() or not (tree / "includes").is_dir():
        raise CouldNotRun(f"{tree}: not an MF-LBM-CUDA tree (no src/ or includes/)")
    arch = target_arch(target)
    cc = hipcc()
    obj = out / precision / "obj"
    if obj.exists():
        shutil.rmtree(obj)
    obj.mkdir(parents=True)
    exe = out / precision / "MF_LBM_HIP"
    if exe.exists():
        exe.unlink()
    own = ["-x", "hip", f"--offload-arch={arch}", "-fgpu-rdc", "-std=c++17", "-O3",
           "-I", str(tree / "includes"), f"-DPRECISION={PRECISIONS[precision]}"]
    sources = sorted((tree / "src").glob("*.cu")) + sorted((tree / "src").glob("*.cpp"))
    if not sources:
        raise CouldNotRun(f"{tree}/src: no sources")
    log = []
    ok = True
    for src in sources:
        cmd = [cc, *own, *device_flags(), "-c", str(src), "-o", str(obj / (src.stem + ".o"))]
        r = subprocess.run(cmd, cwd=tree, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        log.append("$ " + " ".join(cmd) + "\n" + r.stdout)
        if r.returncode != 0:
            ok = False
    if ok:
        cmd = [cc, f"--offload-arch={arch}", "-fgpu-rdc", "--hip-link", *device_flags(),
               *sorted(str(p) for p in obj.glob("*.o")), "-o", str(exe)]
        r = subprocess.run(cmd, cwd=tree, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        log.append("$ " + " ".join(cmd) + "\n" + r.stdout)
        ok = r.returncode == 0 and exe.is_file()
    return ok, "\n".join(log), exe
