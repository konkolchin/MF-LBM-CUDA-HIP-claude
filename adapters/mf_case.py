#!/usr/bin/env python3.10
"""The cases of the mf port, written once for both codes.

The workload (scope.yaml library.workload, D01) is the library's shipped deck
input/simulation_control.txt, run for a bounded number of steps. This module
turns that deck into the two run directories the project needs:

* a run directory for MF-LBM-CUDA (the library under port, HIP build), and
* a run directory for LANL MF-LBM (the independent CPU reference, D02),

with the same physics and only the run-control keys overridden (step count,
output timers, field-data precision). Nothing here reads or writes the
library's tree except to read its shipped deck and geometry.
"""
from __future__ import annotations

import re
import shutil
import struct
from pathlib import Path

STEPS = 1000

# Run control only: nothing here changes the physics of the shipped deck.
RUN_CONTROL = {
    "benchmark_cmd": "0",
    "steady_state_option": "0",          # complete on ntime_max, never on a convergence test
    "breakthrough_check": "0",
    "max_time_step": str(STEPS),
    "ntime_visual": str(STEPS),           # the full flow field at the last step
    "ntime_animation": "1000000000",
    "monitor_timer": str(STEPS),
    "monitor_profile_timer_ratio": "1000000",
    "computation_time_timer": str(STEPS),
    "display_steps_timer": "100",
    "checkpoint_save_timer": "1000.0",
    "checkpoint_2rd_save_timer": "1000.0",
    "simulation_duration_timer": "1000.0",
    "target_inject_pore_volume": "-1.0",
    "d_vol_animation": "-1.0",
    "d_vol_detail": "-1.0",
    "d_vol_monitor": "-1.0",
}

# name -> (geometry file stem in input/geometry, lattice dims nx, ny, nz)
CASES = {
    "tube_sphere": "tube_sphere",
    "bentheimer": "bentheimer_in10_240_240_240_out10",
}


def read_deck(path: Path) -> list[tuple[str, str]]:
    """The deck's key/value pairs in order (comments and blank lines dropped)."""
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split(None, 1)
        out.append((parts[0], parts[1].strip() if len(parts) > 1 else ""))
    return out


def geometry_dims(path: Path) -> tuple[int, int, int]:
    with path.open("rb") as fh:
        return struct.unpack("<3i", fh.read(12))


def case_params(tree: Path, case: str, precision: str = "dp") -> dict[str, str]:
    """The shipped deck with the run-control overrides and the case's geometry.

    output_fieldData_precision_cmd follows the build's precision: MF-LBM-CUDA writes every field
    value with sizeof(T_P) whatever the flag, but labels it by the flag (IO_multiphase.cpp
    vtk_type 1), so a single-precision build with the flag at 1 writes a malformed file (an
    upstream bug, notes/upstream-issues.md). 0 for sp, 1 for dp keeps label and data in step.
    """
    stem = CASES[case]
    geo = tree / "input" / "geometry" / f"{stem}.dat"
    nx, ny, nz = geometry_dims(geo)
    params = dict(read_deck(tree / "input" / "simulation_control.txt"))
    params.update(RUN_CONTROL)
    if precision not in ("sp", "dp"):
        raise ValueError(f"precision {precision!r}")
    params["output_fieldData_precision_cmd"] = "1" if precision == "dp" else "0"
    params.update({"nxGlobal": str(nx), "nyGlobal": str(ny), "nzGlobal": str(nz),
                   "external_geometry_read_cmd": "1", "geometry_dims_type_size": "4",
                   "geometry_preprocess_cmd": "0"})
    # The shipped deck places the porous plate for its 260-layer domain; keep it inside the domain
    # with the same offset from the outlet for a smaller case.
    zpp = int(params["Z_porous_plate"])
    shipped_nz = 260
    if nz != shipped_nz:
        params["Z_porous_plate"] = str(nz - (shipped_nz - zpp))
    params["_geometry"] = str(geo)
    # MF-LBM-CUDA requires the geometry name to end in a number (README, "Usage"): it strips
    # trailing non-digits from the path. A shipped name that does not is given its dimensions.
    params["_geometry_stem"] = stem if stem[-1].isdigit() else f"{stem}_{nx}_{ny}_{nz}"
    return params


def write_cuda_run(run: Path, params: dict[str, str]) -> None:
    """A run directory for MF-LBM-CUDA: it reads input/ relative to its cwd and writes results/."""
    (run / "input" / "geometry").mkdir(parents=True, exist_ok=True)
    (run / "results").mkdir(exist_ok=True)
    geo_dst = run / "input" / "geometry" / f"{params['_geometry_stem']}.dat"
    if not geo_dst.exists():
        shutil.copyfile(params["_geometry"], geo_dst)
    lines = [f"{k} {v}" for k, v in params.items() if not k.startswith("_")]
    (run / "input" / "simulation_control.txt").write_text("\n".join(lines) + "\n")
    rel = f"input/geometry/{params['_geometry_stem']}"
    (run / "input" / "Geometry_File_Path.txt").write_text(
        f"geo_file_path_\t{rel}\n\ngeo_boundary_file_path_\t{rel}\n")
    (run / "input" / "job_status.txt").write_text("new_simulation")  # compared whole: no newline


# LANL MF-LBM spells some keys as comma-joined groups.
LANL_GROUPS = {
    "lattice_dimensions": ("nxGlobal", "nyGlobal", "nzGlobal"),
    "excluded_layers": ("n_exclude_inlet", "n_exclude_outlet"),
    "domain_wall_status_x": ("domain_wall_status_x_min", "domain_wall_status_x_max"),
    "domain_wall_status_y": ("domain_wall_status_y_min", "domain_wall_status_y_max"),
    "domain_wall_status_z": ("domain_wall_status_z_min", "domain_wall_status_z_max"),
    "periodic_indicator": ("iper", "jper", "kper"),
    "MPI_process_num": ("npx", "npy", "npz"),
    "MPI_async_layers_num": ("ix_async", "iy_async", "iz_async"),
}
# Keys only MF-LBM-CUDA reads. rho_in_new and rho_out_BC act on a restart and on the outlet
# density; with rho_out_BC 0 both codes set rho_out = 1 (checked by the reference build).
CUDA_ONLY = {"block_Threads_X", "block_Threads_Y", "block_Threads_Z", "geometry_dims_type_size",
             "rho_in_new", "rho_out_BC"}


def write_lanl_run(run: Path, params: dict[str, str], exe: Path) -> None:
    """A run directory for LANL MF-LBM: simulation_control.txt, path_info.txt, job_status.txt."""
    run.mkdir(parents=True, exist_ok=True)
    if params.get("rho_out_BC", "0").strip() not in ("0", ""):
        raise ValueError("rho_out_BC != 0 has no LANL counterpart")
    grouped = {k for keys in LANL_GROUPS.values() for k in keys}
    lines = []
    for k, v in params.items():
        if k.startswith("_") or k in CUDA_ONLY or k in grouped:
            continue
        lines.append(f"{k} {v}")
    for name, keys in LANL_GROUPS.items():
        lines.append(f"{name} " + ",".join(params[k] for k in keys))
    (run / "simulation_control.txt").write_text("\n".join(lines) + "\n")
    (run / "path_info.txt").write_text(
        f"# executable location\n{exe}\n# geometry file\n{params['_geometry']}\n"
        f"# preprocessed boundary nodes info file\n{params['_geometry']}\n")
    (run / "job_status.txt").write_text("new_simulation\n")
    for d in ("out1.output", "out2.checkpoint/2rd_backup", "out3.field_data/full_flow_field",
              "out3.field_data/phase_distribution", "out1.output/profile"):
        (run / d).mkdir(parents=True, exist_ok=True)


def read_vtk_fields(path: Path) -> dict:
    """The full flow field of either code: legacy VTK, binary, big-endian.

    Returns {"dims": (nx, ny, nz), "fields": {name: bytes-as-array}} with every SCALARS block,
    as Python floats (array('d')), x fastest.
    """
    from array import array
    data = path.read_bytes()
    m = re.search(rb"DIMENSIONS\s+(\d+)\s+(\d+)\s+(\d+)", data)
    if not m:
        raise ValueError(f"{path}: no DIMENSIONS line")
    dims = tuple(int(x) for x in m.groups())
    n = dims[0] * dims[1] * dims[2]
    fields = {}
    pos = 0
    pat = re.compile(rb"SCALARS\s+(\S+)\s+(float|double)[^\n]*\n\s*LOOKUP_TABLE\s+\S+\n")
    while True:
        m = pat.search(data, pos)
        if not m:
            break
        name, typ = m.group(1).decode(), m.group(2).decode()
        size = 8 if typ == "double" else 4
        start = m.end()
        arr = array("d" if size == 8 else "f")
        arr.frombytes(data[start:start + n * size])
        arr.byteswap()  # big-endian on disk
        if size == 4:
            arr = array("d", arr)
        fields[name] = arr
        pos = start + n * size
    if not fields:
        raise ValueError(f"{path}: no SCALARS block")
    return {"dims": dims, "fields": fields}
