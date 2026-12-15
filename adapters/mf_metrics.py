#!/usr/bin/env python3.10
"""Scalar metrics of one full flow field, for the core's reference judge (D08).

The same function runs on the LANL CPU reference's field (reference build) and on
the ported library's field (reference run): the core compares the two sets
itself, against refs/expected.json. Nothing here reads refs/.

Every statistic is taken over the FLUID nodes of the geometry (walls byte 0),
which both codes share, so solid-node conventions never enter a metric.

Per case and field:
  sum, l2                     over all fluid nodes
  slabNN_mean                 mean over the fluid nodes of slab NN of N_SLABS along z
  probeNN                     the value at fixed fluid nodes, chosen from the
                              geometry alone by a fixed generator
and per case:
  saturation_fluid1           mean of (1+phi)/2 over the fluid nodes between the
                              excluded inlet and outlet layers
  mean_velocity_Z             mean of velocity_Z over the same nodes
"""
from __future__ import annotations

import math
from pathlib import Path

FIELDS = ("phi", "density", "velocity_X", "velocity_Y", "velocity_Z")
SLAB_FIELDS = ("phi", "density", "velocity_Z")
PROBE_FIELDS = ("phi", "density", "velocity_Z")
N_SLABS = 8
N_PROBES = 32


def fluid_mask(geometry: Path, dims: tuple[int, int, int]) -> bytes:
    data = geometry.read_bytes()
    n = dims[0] * dims[1] * dims[2]
    walls = data[12:12 + n]
    if len(walls) != n:
        raise ValueError(f"{geometry}: {len(walls)} wall bytes, expected {n}")
    return bytes(1 if b == 0 else 0 for b in walls)


def probe_nodes(mask: bytes, count: int = N_PROBES) -> list[int]:
    """Fixed fluid nodes: a 64-bit LCG over the node index, deterministic for a geometry."""
    fluid = [i for i, m in enumerate(mask) if m]
    if not fluid:
        raise ValueError("no fluid node")
    state = 0x9E3779B97F4A7C15
    chosen: list[int] = []
    seen = set()
    while len(chosen) < min(count, len(fluid)):
        state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        idx = fluid[(state >> 11) % len(fluid)]
        if idx not in seen:
            seen.add(idx)
            chosen.append(idx)
    return chosen


def metrics(field: dict, geometry: Path, case: str, n_exclude_inlet: int, n_exclude_outlet: int) -> dict:
    """{metric_name: value} for one field file read by mf_case.read_vtk_fields."""
    nx, ny, nz = field["dims"]
    plane = nx * ny
    mask = fluid_mask(geometry, (nx, ny, nz))
    out: dict[str, float] = {}
    f = field["fields"]
    for name in FIELDS:
        if name not in f:
            raise ValueError(f"field {name} missing")
    rms = {}
    for name in FIELDS:
        a = f[name]
        s = 0.0
        q = 0.0
        n = 0
        for i, m in enumerate(mask):
            if m:
                v = a[i]
                if not math.isfinite(v):
                    raise ValueError(f"{name}: non-finite value at node {i}")
                s += v
                q += v * v
                n += 1
        out[f"{case}.{name}.sum"] = s
        out[f"{case}.{name}.l2"] = math.sqrt(q)
        rms[name] = math.sqrt(q / n)
    slab = max(1, nz // N_SLABS)
    for name in SLAB_FIELDS:
        a = f[name]
        for s_i in range(N_SLABS):
            k0 = s_i * slab
            k1 = nz if s_i == N_SLABS - 1 else (s_i + 1) * slab
            tot = 0.0
            n = 0
            for i in range(k0 * plane, k1 * plane):
                if mask[i]:
                    tot += a[i]
                    n += 1
            out[f"{case}.{name}.slab{s_i:02d}_mean"] = tot / n if n else 0.0
    probes = probe_nodes(mask)
    for name in PROBE_FIELDS:
        a = f[name]
        for p_i, idx in enumerate(probes):
            out[f"{case}.{name}.probe{p_i:02d}"] = a[idx]
    phi = f["phi"]
    w = f["velocity_Z"]
    tot_s = tot_w = 0.0
    n = 0
    for i in range(n_exclude_inlet * plane, (nz - n_exclude_outlet) * plane):
        if mask[i]:
            tot_s += (1.0 + phi[i]) / 2.0
            tot_w += w[i]
            n += 1
    out[f"{case}.saturation_fluid1"] = tot_s / n
    out[f"{case}.mean_velocity_Z"] = tot_w / n
    out[f"{case}._rms"] = rms  # not a metric: the scale for abs tolerances of velocity values
    return out
