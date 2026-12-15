#!/usr/bin/env python3.10
"""The provenance adapter of the mf project (contract: .core/contracts/README.md, section 3).

    provenance.py collect --run-dir DIR --out FILE --target T

Reads what `reference.py run` left in DIR (the reference gate's run
directory) and reports what proves the computation ran on the card:

  kernel-trace       required. For every precision x case, a rocprofv3 kernel
                     trace (trace-<p>-<case>/kernels_kernel_trace.csv) in which
                     the library's two main kernels, kernel_odd_color_GPU and
                     kernel_even_color_GPU, were dispatched at least STEPS times
                     together, every one of them on an agent whose ISA
                     (kernels_agent_info.csv, Name) is the target's arch.
  program-device     required. Each run log names a GPU device in the
                     program's own device report ("0: <name>: <major>.<minor>"),
                     not the CPU reference's stand-in.
  precision          required. Each run log reports the precision it was built
                     for ("Solver precision: ...").

The backend is HIP, chosen explicitly: the binary is a HIP build with no CPU
path. The device UUID is not in the trace; it is null here and the core's own
sampler names the card.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mf_build  # noqa: E402
import mf_case  # noqa: E402

CASES = ("tube_sphere", "bentheimer")
PRECISIONS = ("sp", "dp")
MAIN_KERNELS = ("kernel_odd_color_GPU", "kernel_even_color_GPU")


def find(trace_dir: Path, suffix: str) -> Path | None:
    hits = sorted(trace_dir.rglob(f"*{suffix}")) if trace_dir.is_dir() else []
    return hits[0] if hits else None


def check_trace(run_dir: Path, precision: str, case: str, arch: str) -> tuple[bool, str]:
    tdir = run_dir / f"trace-{precision}-{case}"
    kt = find(tdir, "kernel_trace.csv")
    ai = find(tdir, "agent_info.csv")
    if kt is None or ai is None:
        return False, f"{tdir.name}: no kernel trace"
    agents = {}
    with ai.open(newline="") as fh:
        for row in csv.DictReader(fh):
            agents[f"Agent {row.get('Logical_Node_Id', row.get('Node_Id'))}"] = row.get("Name", "")
    count = 0
    off_target = 0
    with kt.open(newline="") as fh:
        for row in csv.DictReader(fh):
            name = row.get("Kernel_Name", "")
            if name.split("(")[0] in MAIN_KERNELS:
                count += 1
                if agents.get(row.get("Agent_Id", ""), "") != arch:
                    off_target += 1
    if count < mf_case.STEPS:
        return False, f"{kt.relative_to(run_dir)}: {count} main-kernel dispatches, expected >= {mf_case.STEPS}"
    if off_target:
        return False, f"{kt.relative_to(run_dir)}: {off_target} main-kernel dispatches on an agent other than {arch}"
    return True, f"{kt.relative_to(run_dir)}: {count} main-kernel dispatches on {arch}"


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="provenance.py")
    sub = p.add_subparsers(dest="verb", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--run-dir", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--target", required=True)
    try:
        a = p.parse_args(argv)
        arch = mf_build.target_arch(a.target)
    except SystemExit:
        return 2
    except mf_build.CouldNotRun as e:
        print(f"provenance adapter: could not run: {e}", file=sys.stderr)
        return 2
    run_dir = a.run_dir.resolve()
    if not run_dir.is_dir():
        print(f"provenance adapter: no run directory {run_dir}", file=sys.stderr)
        return 2
    trace_ok, trace_ev = True, []
    dev_ok, dev_ev = True, []
    prec_ok, prec_ev = True, []
    for precision in PRECISIONS:
        for case in CASES:
            ok, ev = check_trace(run_dir, precision, case, arch)
            trace_ok &= ok
            trace_ev.append(ev)
            log = run_dir / f"run-{precision}-{case}.log"
            text = log.read_text(errors="replace") if log.is_file() else ""
            text = re.sub(r"\x1b\[[0-9;]*m", "", text)  # the profiler colours its own lines
            m = re.search(r"^0: (.+?): \d+\.\d+\s*$", text, re.M)
            if m and "CPU reference" not in m.group(1):
                dev_ev.append(f"{log.name}: device '{m.group(1)}'")
            else:
                dev_ok = False
                dev_ev.append(f"{log.name}: no GPU device report")
            if mf_build.PRECISION_LINE[precision] in text:
                prec_ev.append(f"{log.name}: '{mf_build.PRECISION_LINE[precision]}'")
            else:
                prec_ok = False
                prec_ev.append(f"{log.name}: precision line missing")
    markers = [
        {"name": "kernel-trace", "required": True, "observed": trace_ok, "evidence": "; ".join(trace_ev)},
        {"name": "program-device", "required": True, "observed": dev_ok, "evidence": "; ".join(dev_ev)},
        {"name": "precision", "required": True, "observed": prec_ok, "evidence": "; ".join(prec_ev)},
    ]
    doc = {"schema_version": "provenance_report.v1",
           "executed_on_gpu": trace_ok and dev_ok,
           "device_uuid": None, "backend": "hip", "markers": markers}
    tmp = a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    tmp.replace(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
