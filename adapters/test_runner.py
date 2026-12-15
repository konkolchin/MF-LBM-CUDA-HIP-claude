#!/usr/bin/env python3.10
"""The test_runner adapter of the mf project (contract: .core/contracts/README.md, section 1).

    test_runner.py TREE --out FILE [--repeat N] [--target T]

MF-LBM-CUDA ships no test suite. Its tests here are its shipped example: the
deck input/simulation_control.txt (run control per adapters/mf_case.py) on
the small shipped geometry tube_sphere, in each precision the library offers.
Each is one test, passed when the program exits 0, reports the precision it
was asked for, completes the step count, and writes a full flow field with
finite values. Correctness against the reference is the reference gate's,
not this one's. (Whether the shipped example counts as the library's tests is
the person's decision, put to them at the freeze.)

Exit 0 the document was written (red or green is the core's); 1 the program
started and died before any test could be judged; 2 could not run.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mf_build  # noqa: E402
import mf_case  # noqa: E402

PROJECT = HERE.parent
CASE = "tube_sphere"


def one(tree: Path, exe: Path, target: str, precision: str, log_dir: Path) -> tuple[str, str]:
    params = mf_case.case_params(tree, CASE, precision)
    run = PROJECT / "work" / "mftest" / target / precision / CASE
    if run.exists():
        shutil.rmtree(run)
    mf_case.write_cuda_run(run, params)
    r = subprocess.run([str(exe)], cwd=run, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (log_dir / f"test-{precision}-{CASE}.log").write_text(r.stdout)
    tail = "\n".join(r.stdout.splitlines()[-15:])
    if r.returncode != 0:
        return "failed", f"exit code {r.returncode}\n{tail}"
    if mf_build.PRECISION_LINE[precision] not in r.stdout:
        return "failed", f"precision line '{mf_build.PRECISION_LINE[precision]}' missing\n{tail}"
    if "reached the maximum time step" not in r.stdout:
        return "failed", f"the run did not report completing {mf_case.STEPS} steps\n{tail}"
    fp = run / "results" / "out3.field_data" / "full_flow_field" / f"full_flow_field_{mf_case.STEPS:010d}.vtk"
    if not fp.is_file():
        return "failed", f"no full flow field at step {mf_case.STEPS}\n{tail}"
    try:
        fields = mf_case.read_vtk_fields(fp)["fields"]
    except ValueError as e:
        return "failed", f"unreadable flow field: {e}"
    import math
    for name, arr in fields.items():
        bad = sum(1 for v in arr if not math.isfinite(v))
        if bad:
            return "failed", f"field {name}: {bad} non-finite values"
    return "passed", ""


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="test_runner.py")
    p.add_argument("tree", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--target", default="gfx1100")
    try:
        a = p.parse_args(argv)
    except SystemExit:
        return 2
    if a.repeat < 1:
        return 2
    log_dir = a.out.parent.resolve()
    build_dir = PROJECT / "work" / "mftest" / a.target / "build"
    exes = {}
    try:
        for precision in ("sp", "dp"):
            ok, log, exe = mf_build.build(a.tree, build_dir, a.target, precision)
            (log_dir / f"test-build-{precision}.log").write_text(log)
            if not ok:
                print(f"test_runner: the {precision} build failed (the build gate comes first)", file=sys.stderr)
                return 2
            exes[precision] = exe
    except mf_build.CouldNotRun as e:
        print(f"test_runner: could not run: {e}", file=sys.stderr)
        return 2
    results: dict[str, dict] = {}
    for _ in range(a.repeat):
        for precision, exe in exes.items():
            tid = f"shipped_deck::{CASE}::{precision}"
            outcome, message = one(a.tree, exe, a.target, precision, log_dir)
            e = results.setdefault(tid, {"id": tid, "outcome": "passed", "message": "", "repeats_failed": 0})
            if outcome != "passed":
                e["outcome"] = "failed"
                e["message"] = message
                e["repeats_failed"] += 1
    tests = list(results.values())
    doc = {"schema_version": "test_run.v1", "runner_kind": "none",
           "executed": len(tests), "repeats": a.repeat, "tests": tests, "diagnostics": []}
    tmp = a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    tmp.replace(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
