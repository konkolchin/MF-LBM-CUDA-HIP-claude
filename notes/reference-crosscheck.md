# Reference cross-check before the freeze (2026-12-15, development host amd-rx7900xtx)

Purpose: before freezing a bar, show that the reference and the library compute
the same thing, so a correct port can meet the bar and a wrong one cannot.
Every GPU run here used the throwaway mechanical HIP build (hipify + BOM and
launch-syntax normalisation, intake capture 22), never a delivered patch, on
the RX 7900 XTX only (ROCR_VISIBLE_DEVICES=GPU-3b0e1119eaef27ea), under the
announced series ann-8df5a5716364 (person: wait).

## 1. LANL MF-LBM (Fortran, CPU) is not the same computation (D02 reverted)

LANL MF-LBM 11be324a, built gfortran/MPI/OpenMP `-O3`, with the one documented
alignment (zero body force under the pressure inlet, MF-LBM-CUDA
Init_multiphase.cpp:202). Same deck, `tube_sphere`, double precision:

| step | phi max abs | density max abs | velocity_Z rel L2 |
|---|---|---|---|
| 1 | 0 | 4.7e-4 | 8.6e-3 |
| 10 | 1.2e-2 | 4.2e-4 | 3.0e-2 |
| 100 | 3.1e-2 | 2.9e-4 | 2.9e-2 |
| 1000 | 1.2e-1 | 4.2e-4 | 1.9e-2 |

At step 1 the differences sit only at the initial interface (z 5-10) and the
outlet layers (z 78-79); the bulk agrees exactly. The two codes differ in their
interface and outlet treatment beyond the one marked deviation. LANL is a
physical sanity check (same flow to ~1e-2), not a round-off bar.

## 2. The unmodified source on the CPU agrees with the HIP build to round-off (D09)

The pinned MF-LBM-CUDA source, built by g++ through `adapters/reference/cpu_shim/`
(each launch run per (block, thread); the kernels share no memory, no sync, no
atomics, no warp operations), versus the mechanical HIP build on gfx1100,
`tube_sphere`, 1000 steps, double precision:

| field | max abs | rel L2 |
|---|---|---|
| phi | 5.7e-14 | 6.8e-15 |
| density | 1.3e-15 | 2.9e-16 |
| velocity_X | 3.3e-16 | 7.2e-14 |
| velocity_Y | 4.0e-16 | 7.2e-14 |
| velocity_Z | 9.6e-16 | 1.1e-14 |

The double-precision bar of D03 (phi 1e-9, density 1e-9, velocity 1e-8) holds
with four to five orders of margin.

## 3. Bentheimer amplifies round-off: the bar is calibrated on correct builds (D10)

The mechanical HIP build on Bentheimer (DP) differed from the CPU reference by
phi 1.2e-4 at step 1000. Before calling that a defect, the reference was
checked against itself:

- The CPU reference is deterministic: 8 and 16 OpenMP threads give
  bit-identical fields. The GPU run is deterministic: two runs bit-identical.
- Alternative correct CPU builds of the same unmodified source (g++ `-O2`,
  with or without FMA contraction; double or single precision), max |diff| of
  phi and relative L2 of density / velocity_Z against the DP reference:

| case, build | step 100 | step 500 | step 1000 |
|---|---|---|---|
| tube_sphere, DP + FMA | 1.8e-14 / 4.7e-16 / 1.3e-13 | 2.2e-14 / 2.9e-16 / 1.8e-14 | 1.7e-14 / 2.8e-16 / 9.3e-15 |
| tube_sphere, SP | 3.1e-5 / 2.2e-7 / 2.4e-4 | 1.2e-4 / 1.4e-7 / 1.8e-5 | 1.3e-4 / 1.8e-7 / 2.4e-5 |
| Bentheimer, DP + FMA | 3.7e-5 / 2.5e-9 / 1.3e-6 | 2.1e-4 / 1.5e-8 / 4.0e-6 | 2.9e-4 / 1.9e-8 / 9.5e-6 |
| Bentheimer, SP | 1.3 / 5.8e-4 / 2.8e-1 | 2.0 / 1.1e-3 / 3.9e-1 | 2.0 / 1.4e-3 / 5.0e-1 |

Bentheimer is chaotic from the first 100 steps: no correct build reproduces
another to round-off there, and in single precision the interfaces end up in
other places (pointwise phi differences up to 2). The GPU sits inside the
DP spread (GPU vs reference 1.2e-4; GPU vs the FMA build 2.6e-4).

Rule (D10): each metric's tolerance is max(D03 floor, 10 x the largest
difference the alternative correct builds show in its group:
case x precision x field x statistic class); a metric that would need more
than 5 % relative, or a tenth of its own scale, is not frozen.

Alternative builds (D11): with one alternative per precision the GPU
prototype reached 0.96 of tolerance on dp.bentheimer.phi.sum, too thin a
margin for a bar resting on a single sample of the chaotic spread. The
reference build now uses three alternatives for DP (g++ FMA for baseline
x86-64, g++ FMA with -march=native, AMD clang++ FMA) and the same three
plus the plain g++ SP build for SP. `adapters/reference.py build` computes
the spread itself and records every group spread, every build and every
dropped metric in `refs/reference_values.json`.

Result: 429 metrics frozen. The 99 dropped are all SP Bentheimer: the 96
probe nodes and the three velocity L2 norms (interfaces move between SP
builds). SP Bentheimer keeps its 33 aggregate metrics.

Check, not calibration: the GPU prototype (mechanical HIP tree plus an
overridable PRECISION) passes all 429 frozen metrics; worst
diff/tolerance sp.bentheimer 0.08, sp.tube_sphere 0.07, dp.bentheimer 0.06,
dp.tube_sphere < 1e-3.
