#!/usr/bin/env python3.10
"""The reference adapter of the mf project (contract: .core/contracts/README.md, section 2).

    reference.py TREE build --out DIR
    reference.py TREE run --out FILE --target T

TREE is the core's {tree:mf}. `build` does not use it: it reads the library's
shipped deck and geometry from the pinned, clean clone work/intake/MF-LBM-CUDA
(checked at the pinned commit), so the reference never depends on a patch.

build -- the independent CPU reference (D09): the library's own UNMODIFIED
  CUDA source at the pinned commit, executed on the CPU. The pinned clone's
  src/ and includes/ are copied; the copy gets only (1) its UTF-8 BOMs removed,
  (2) every kernel launch `k<<<g, b>>>(args)` rewritten to
  `CPU_LAUNCH(k, g, b, args)`, (3) the precision selected (DOUBLE), and is
  compiled by g++ with adapters/reference/cpu_shim/ standing in for the CUDA
  headers. The kernels share no memory and never synchronise, so running each
  (block, thread) in turn is the CUDA semantics exactly. It runs every case
  (adapters/mf_case.py), then writes DIR/expected.json (reference_expected.v1)
  with the tolerances of scope.yaml correctness.tolerances (D03, as scalar
  metrics per D08), and DIR/reference_values.json, the raw metrics and how
  they were made. No GPU: nothing of ROCm is linked; run it with
  HWLOC_COMPONENTS=-opencl,-gl.

run -- the target computation: the library tree (the core's {tree:mf}) built
  with HIP in single and double precision, each run on every case on the GPU,
  each run under rocprofv3 --kernel-trace when available. It writes the
  MEASURED metrics only (reference_measured.v1), named "<sp|dp>.<case>.<metric>",
  except those the build found not judgeable (reference/not_judgeable.json),
  and leaves its logs, traces and the runtime's agent list (rocminfo.txt)
  beside --out for the provenance adapter. Each
  case's run directory (the flow fields) is removed once its metrics are read.

Exit 0 ran (the document is the result); 1 the program under test started and
failed (its error lines on stderr); 2 could not run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The metrics the reference build found not judgeable (dropped from expected.json): written by
# build beside the adapter, read by run, which measures only what the freeze judges.
NOT_JUDGEABLE = HERE / "reference" / "not_judgeable.json"
sys.path.insert(0, str(HERE))
import mf_build  # noqa: E402
import mf_case  # noqa: E402
import mf_metrics  # noqa: E402

PROJECT = HERE.parent
SHIM = HERE / "reference" / "cpu_shim"
LIB_SHA = "ad6073c16d60567061314a6ad2da6922b421a1e1"
CASES = ("tube_sphere", "bentheimer")
N_EXCLUDE = (10, 10)  # the shipped deck's n_exclude_inlet / n_exclude_outlet

# scope.yaml correctness.tolerances (D03): DP build vs the CPU DP reference, and SP build vs the
# same reference. phi: absolute; density: relative; velocity: relative to the field's scale;
# bulk properties: relative.
TOL = {
    "dp": {"phi_abs": 1e-9, "density_rel": 1e-9, "velocity_rel": 1e-8, "bulk_rel": 1e-8},
    "sp": {"phi_abs": 1e-3, "density_rel": 1e-5, "velocity_rel": 1e-3, "bulk_rel": 1e-4},
}


class CouldNotRun(Exception):
    pass


class RunFailed(Exception):
    pass


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True).stdout.strip()


# ------------------------------------------------------------------ build (CPU reference)

LAUNCH = re.compile(r"\b([A-Za-z_]\w*)\s*<<\s*<\s*([^,<>]+?)\s*,\s*([^,<>]+?)\s*>>\s*>\s*\(")


# The reference build and the alternative correct builds that calibrate the tolerances (D10, D11).
# Each alternative is the same unmodified source with another legitimate rounding order: fused
# multiply-add contraction (as GPU compilers do) for the baseline x86-64 target or tuned for this
# host, and another compiler (AMD's clang). name -> (precision, compiler, extra flags)
CLANG = "/opt/rocm/lib/llvm/bin/clang++"
CLANG_LINK = ["-Wl,-rpath,/opt/rocm/lib/llvm/lib"]
VARIANTS = {
    "dp": ("DOUBLE", "g++", ["-ffp-contract=off"]),
    "dp_fma": ("DOUBLE", "g++", ["-mfma", "-ffp-contract=fast"]),
    "dp_fma_native": ("DOUBLE", "g++", ["-march=native", "-ffp-contract=fast"]),
    "dp_clang_fma": ("DOUBLE", CLANG, ["-mfma", "-ffp-contract=fast"]),
    "sp": ("SINGLE", "g++", ["-ffp-contract=off"]),
    "sp_fma": ("SINGLE", "g++", ["-mfma", "-ffp-contract=fast"]),
    "sp_fma_native": ("SINGLE", "g++", ["-march=native", "-ffp-contract=fast"]),
    "sp_clang_fma": ("SINGLE", CLANG, ["-mfma", "-ffp-contract=fast"]),
}
ALTERNATIVES = {"dp": ["dp_fma", "dp_fma_native", "dp_clang_fma"],
                "sp": ["sp", "sp_fma", "sp_fma_native", "sp_clang_fma"]}


def cpu_build(tree: Path, variant: str) -> tuple[Path, dict]:
    """The unmodified source, built for the CPU as `variant`; returns (exe, how)."""
    precision, compiler, extra = VARIANTS[variant]
    work = PROJECT / "work" / "reference" / f"cpu-build-{variant}"
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(tree / "src", work / "src")
    shutil.copytree(tree / "includes", work / "includes")
    launches = 0
    for f in sorted([*(work / "src").iterdir(), *(work / "includes").iterdir()]):
        b = f.read_bytes()
        if b.startswith(b"\xef\xbb\xbf"):
            b = b[3:]
        t, n = LAUNCH.subn(lambda m: f"CPU_LAUNCH({m.group(1)}, {m.group(2)}, {m.group(3)}, ",
                           b.decode("utf-8"))
        launches += n
        f.write_text(t, encoding="utf-8")
    prec = work / "includes" / "solver_precision.h"
    t = prec.read_text(encoding="utf-8")
    old = "#define PRECISION (SINGLE_PRECISION)"
    if old not in t:
        raise CouldNotRun("solver_precision.h: the precision line was not found")
    prec.write_text(t.replace(old, f"#define PRECISION ({precision}_PRECISION)"), encoding="utf-8")
    if launches == 0:
        raise CouldNotRun("no kernel launch was rewritten")
    flags = ["-x", "c++", "-std=c++17", "-O2", "-fopenmp", "-I", str(SHIM), "-I", str(work / "includes"), *extra]
    (work / "obj").mkdir()
    sources = sorted((work / "src").glob("*.cu")) + sorted((work / "src").glob("*.cpp"))
    for src in sources:
        r = subprocess.run([compiler, *flags, "-c", str(src), "-o", str(work / "obj" / (src.stem + ".o"))],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stdout[-4000:])
            raise CouldNotRun(f"the CPU {variant} build failed on {src.name}")
    exe = work / "MF_LBM_CPU"
    link = [compiler, "-fopenmp", *sorted(str(p) for p in (work / "obj").glob("*.o")), "-o", str(exe)]
    if compiler == CLANG:
        link += CLANG_LINK
    r = subprocess.run(link,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout[-4000:])
        raise CouldNotRun(f"the CPU {variant} link failed")
    version = subprocess.run([compiler, "--version"], stdout=subprocess.PIPE, text=True).stdout.splitlines()[0]
    how = {"compiler": version, "flags": [f for f in flags if not f.startswith("/")], "precision": precision,
           "launches_rewritten": launches}
    return exe, how


def cpu_run(exe: Path, tree: Path, variant: str, case: str, env: dict) -> tuple[dict, dict, dict]:
    """(metrics, rms, record) of one case on one CPU build."""
    p = "dp" if VARIANTS[variant][0] == "DOUBLE" else "sp"
    params = mf_case.case_params(tree, case, p)
    run = PROJECT / "work" / "reference" / "runs" / variant / case
    if run.exists():
        shutil.rmtree(run)
    mf_case.write_cuda_run(run, params)
    r = subprocess.run([str(exe)], cwd=run, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (run / "run.log").write_text(r.stdout)
    fp = field_path(run, cuda=True)
    if r.returncode != 0 or not fp.is_file() or mf_build.PRECISION_LINE[p] not in r.stdout:
        sys.stderr.write(r.stdout[-4000:])
        raise CouldNotRun(f"the CPU {variant} build did not complete case {case}")
    m = mf_metrics.metrics(mf_case.read_vtk_fields(fp), Path(params["_geometry"]), case, *N_EXCLUDE)
    rms = m.pop(f"{case}._rms")
    rec = {"geometry": Path(params["_geometry"]).name, "geometry_sha256": sha256(Path(params["_geometry"])),
           "field_sha256": sha256(fp), "deck": (run / "input" / "simulation_control.txt").read_text()}
    return m, rms, rec


def library_tree(path: Path | None) -> Path:
    tree = path or (PROJECT / "work" / "intake" / "MF-LBM-CUDA")
    if git("rev-parse", "HEAD", cwd=tree) != LIB_SHA:
        raise CouldNotRun(f"{tree} is not at the pinned commit {LIB_SHA}")
    if git("status", "--porcelain", cwd=tree):
        raise CouldNotRun(f"{tree} has local changes")
    return tree


def field_path(run: Path, cuda: bool) -> Path:
    base = run / "results" if cuda else run
    return base / "out3.field_data" / "full_flow_field" / f"full_flow_field_{mf_case.STEPS:010d}.vtk"


def base_tolerance(name: str, values: dict, rms: dict, precision: str) -> tuple[float, str]:
    """The D03 figure for one metric named '<case>.<field>.<stat>' or '<case>.<bulk>': (tol, kind).

    phi: absolute per value (slab means, probes); its sum and L2 norm relative at the same figure.
    density: relative everywhere (it sits near 1).
    velocity: its L2 norm relative; every other velocity value absolute on the field's own scale --
    probes and slab means on its RMS, sums on the sum of magnitudes it could reach (RMS times the
    fluid node count) -- since a component can sit near zero where a relative bound means nothing.
    Bulk properties: relative.
    """
    t = TOL[precision]
    parts = name.split(".")
    if len(parts) == 2:
        return t["bulk_rel"], "rel"
    case, fld, stat = parts
    if fld == "phi":
        return t["phi_abs"], ("rel" if stat in ("sum", "l2") else "abs")
    if fld == "density":
        return t["density_rel"], "rel"
    if stat == "l2":
        return t["velocity_rel"], "rel"
    if stat == "sum":
        n_fluid = (values[f"{case}.{fld}.l2"] / rms[fld]) ** 2 if rms[fld] else 0.0
        return t["velocity_rel"] * rms[fld] * n_fluid, "abs"
    return t["velocity_rel"] * rms[fld], "abs"


SPREAD_FACTOR = 10.0


def group_of(name: str) -> str:
    """case.field.statclass: the metrics that share one calibrated spread."""
    parts = name.split(".")
    if len(parts) == 2:
        return name
    case, fld, stat = parts
    cls = "slab" if stat.startswith("slab") else "probe" if stat.startswith("probe") else stat
    return f"{case}.{fld}.{cls}"


def judgeable_limit(name: str, kind: str, rms: dict, values: dict) -> float:
    """Above this a metric no longer tells a correct port from a wrong one: it is not frozen.

    5% for a relative bound; for an absolute one a tenth of the quantity's own scale: of phi's
    range [-1, 1] for phi values, of the field's RMS for a velocity value, of RMS times the
    fluid node count for a velocity sum.
    """
    parts = name.split(".")
    if kind == "rel":
        return 0.05
    case, fld, stat = parts
    if fld == "phi":
        return 0.1
    if stat == "sum":
        n_fluid = (values[f"{case}.{fld}.l2"] / rms[fld]) ** 2 if rms[fld] else 0.0
        return 0.1 * rms[fld] * n_fluid
    return 0.1 * rms[fld]


def do_build(out: Path, tree_arg: Path | None) -> int:
    tree = library_tree(tree_arg)
    env = dict(os.environ, HWLOC_COMPONENTS="-opencl,-gl",
               OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", str(os.cpu_count() or 1)))
    for k in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        env.pop(k, None)
    record = {"reference": "MF-LBM-CUDA unmodified source executed on the CPU (D09); tolerances "
                           "calibrated on alternative correct CPU builds (D10)",
              "library": {"sha": LIB_SHA}, "steps": mf_case.STEPS, "spread_factor": SPREAD_FACTOR,
              "shim": {p.name: sha256(p) for p in sorted(SHIM.iterdir())}, "builds": {}, "cases": {},
              "host_cpu": next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), ""),
              "variants": {}}
    results: dict[str, dict] = {}
    rms_all: dict[str, dict] = {}
    for variant in VARIANTS:
        exe, how = cpu_build(tree, variant)
        record["builds"][variant] = how
        results[variant] = {}
        for case in CASES:
            m, rms, rec = cpu_run(exe, tree, variant, case, env)
            results[variant].update(m)
            if variant == "dp":
                rms_all[case] = rms
                record["cases"][case] = rec
            record["variants"].setdefault(variant, {})[case] = {"field_sha256": rec["field_sha256"]}
    values = results["dp"]
    alternatives = ALTERNATIVES
    metrics, dropped, calib = [], [], {}
    for precision in ("dp", "sp"):
        spread: dict[str, float] = {}
        kinds = {}
        for name, ref in values.items():
            case = name.split(".")[0]
            base, kind = base_tolerance(name, values, rms_all[case], precision)
            kinds[name] = (base, kind)
            for alt in alternatives[precision]:
                d = abs(results[alt][name] - ref)
                if kind == "rel":
                    d = d / abs(ref) if ref else (0.0 if d == 0 else float("inf"))
                g = group_of(name)
                spread[g] = max(spread.get(g, 0.0), d)
        for name, ref in values.items():
            case = name.split(".")[0]
            base, kind = kinds[name]
            tol = max(base, SPREAD_FACTOR * spread[group_of(name)])
            full = f"{precision}.{name}"
            if tol > judgeable_limit(name, kind, rms_all[case], values):
                dropped.append({"name": full, "tolerance_needed": tol, "kind": kind,
                                "reason": "correct builds disagree beyond what this metric can judge"})
                continue
            metrics.append({"name": full, "reference": ref, "tolerance": tol, "kind": kind})
        calib[precision] = {g: v for g, v in sorted(spread.items())}
    out.mkdir(parents=True, exist_ok=True)
    (out / "expected.json").write_text(json.dumps(
        {"schema_version": "reference_expected.v1", "metrics": metrics}, indent=1) + "\n")
    record["values"] = values
    record["field_rms"] = rms_all
    record["alternative_values"] = {v: results[v] for v in VARIANTS if v != "dp"}
    record["group_spread"] = calib
    record["dropped_metrics"] = dropped
    (out / "reference_values.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    NOT_JUDGEABLE.write_text(json.dumps(sorted(d["name"] for d in dropped), indent=1) + "\n")
    print(f"reference: {len(metrics)} metrics written to {out / 'expected.json'}; {len(dropped)} not "
          f"judgeable, listed in reference_values.json")
    return 0


# ------------------------------------------------------------------ run (GPU, the port)

def do_run(out: Path, target: str, tree: Path) -> int:
    run_dir = out.parent.resolve()
    build_dir = PROJECT / "work" / "mfrun" / target / "build"
    measured: list[dict] = []
    try:
        not_judgeable = set(json.loads(NOT_JUDGEABLE.read_text()))
    except (OSError, ValueError) as e:
        raise CouldNotRun(f"cannot read {NOT_JUDGEABLE.name}, written by the reference build: {e}")
    prof = shutil.which("rocprofv3")
    # The runtime's own list of the agents this run can see (same environment, so the same card
    # mask): the provenance adapter takes the device UUID from it.
    rocminfo = shutil.which("rocminfo") or "/opt/rocm/bin/rocminfo"
    try:
        ri = subprocess.run([rocminfo], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            timeout=120)
        (run_dir / "rocminfo.txt").write_text(ri.stdout)
    except (OSError, subprocess.TimeoutExpired) as e:
        (run_dir / "rocminfo.txt").write_text(f"rocminfo could not run: {e}\n")
    for precision in ("sp", "dp"):
        ok, log, exe = mf_build.build(tree, build_dir, target, precision)
        (run_dir / f"build-{precision}.log").write_text(log)
        if not ok:
            raise CouldNotRun(f"the {precision} build failed (see build-{precision}.log); the build gate "
                              f"comes first")
        for case in CASES:
            params = mf_case.case_params(tree, case, precision)
            run = PROJECT / "work" / "mfrun" / target / precision / case
            if run.exists():
                shutil.rmtree(run)
            mf_case.write_cuda_run(run, params)
            trace = run_dir / f"trace-{precision}-{case}"
            if trace.exists():
                shutil.rmtree(trace)
            cmd = [str(exe)]
            if prof:
                cmd = [prof, "--kernel-trace", "--output-format", "csv", "-d", str(trace),
                       "-o", "kernels", "--", str(exe)]
            r = subprocess.run(cmd, cwd=run, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            output = r.stdout
            fp = field_path(run, cuda=True)
            if prof and (r.returncode != 0 or not fp.is_file()):
                # The profiler itself may not work where the run is (a sandbox without its
                # interfaces): run once more without it. The program's result then stands on its
                # own, and the provenance adapter finds no trace for this run.
                shutil.rmtree(run)
                mf_case.write_cuda_run(run, params)
                if trace.exists():
                    shutil.rmtree(trace)
                first = f"--- under rocprofv3: exit {r.returncode}, reran without the profiler ---\n"
                r = subprocess.run([str(exe)], cwd=run, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True)
                output = first + "\n".join(output.splitlines()[-40:]) + "\n--- without the profiler ---\n" + r.stdout
            logf = run_dir / f"run-{precision}-{case}.log"
            logf.write_text(output)
            if r.returncode != 0 or not fp.is_file():
                tail = "\n".join(r.stdout.splitlines()[-30:])  # the last attempt's
                raise RunFailed(f"{precision} {case}: exit {r.returncode}, field file "
                                f"{'present' if fp.is_file() else 'absent'}\n{tail}")
            if mf_build.PRECISION_LINE[precision] not in r.stdout:
                raise RunFailed(f"{precision} {case}: the program did not report "
                                f"'{mf_build.PRECISION_LINE[precision]}': the precision switch did not "
                                f"take effect")
            try:
                m = mf_metrics.metrics(mf_case.read_vtk_fields(fp), Path(params["_geometry"]), case,
                                       *N_EXCLUDE)
            except ValueError as e:
                raise RunFailed(f"{precision} {case}: {e}")
            m.pop(f"{case}._rms")
            measured += [{"name": f"{precision}.{k}", "measured": v} for k, v in m.items()
                         if f"{precision}.{k}" not in not_judgeable]
            shutil.rmtree(run)  # the fields (GBs for bentheimer) are read: keep work/ small
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"schema_version": "reference_measured.v1", "metrics": measured}, indent=1) + "\n")
    tmp.replace(out)
    return 0


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="reference.py")
    p.add_argument("tree", type=Path, help="the core's {tree:mf}; build reads the pinned clone instead")
    sub = p.add_subparsers(dest="verb", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--target", required=True)
    try:
        a = p.parse_args(argv)
    except SystemExit:
        return 2
    try:
        if a.verb == "build":
            return do_build(a.out, None)
        return do_run(a.out, a.target, a.tree)
    except (CouldNotRun, mf_build.CouldNotRun, subprocess.CalledProcessError, OSError) as e:
        print(f"reference adapter: could not run: {e}", file=sys.stderr)
        return 2
    except RunFailed as e:
        print(f"reference adapter: the program under test failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
