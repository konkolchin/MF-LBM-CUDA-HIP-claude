#!/usr/bin/env python3
"""Wall-time MF-LBM-CUDA runs of the project's workloads, the same way on any machine.

    time_mf.py EXE TREE CASE PRECISION K WORKDIR

TREE gives the shipped deck and geometry (input/); the run directory is set up by
mf_case.py exactly as the project's tests and reference gates do (1000 steps, the
full flow field written at the last step). Each of K runs is timed from process
start to exit (wall clock, time.monotonic), including the field write. Run 1 is the
warm-up and is reported apart; the measure is the median of runs 2..K with min/max.
Each run must exit 0, print the precision asked for and report the last step.
Prints one JSON line.
"""
import json
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mf_case  # noqa: E402

LINE = {"sp": "Solver precision: Single precision", "dp": "Solver precision: Double precision"}


def main():
    exe, tree, case, prec, k, work = sys.argv[1:7]
    exe, tree, work, k = Path(exe).resolve(), Path(tree).resolve(), Path(work).resolve(), int(k)
    params = mf_case.case_params(tree, case, prec)
    times, own = [], []
    for i in range(k):
        run = work / f"{case}-{prec}"
        if run.exists():
            shutil.rmtree(run)
        mf_case.write_cuda_run(run, params)
        t0 = time.monotonic()
        r = subprocess.run([str(exe)], cwd=run, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        dt = time.monotonic() - t0
        (work / f"{case}-{prec}-run{i}.log").write_text(r.stdout)
        if r.returncode != 0 or LINE[prec] not in r.stdout or "reached the maximum time step" not in r.stdout:
            print(json.dumps({"case": case, "precision": prec, "error": f"run {i} failed (exit {r.returncode})",
                              "tail": r.stdout.splitlines()[-10:]}))
            return 1
        times.append(dt)
        own.append([l.strip() for l in r.stdout.splitlines() if "MLUPS" in l or "omputation time" in l][-3:])
        shutil.rmtree(run)
    later = times[1:]
    print(json.dumps({"case": case, "precision": prec, "k": k, "warmup_s": round(times[0], 2),
                      "median_s": round(statistics.median(later), 2), "min_s": round(min(later), 2),
                      "max_s": round(max(later), 2), "all_s": [round(t, 2) for t in times],
                      "program_reports": own[-1]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
