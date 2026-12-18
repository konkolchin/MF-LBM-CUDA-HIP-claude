# Handoff: MF-LBM-CUDA on AMD ROCm/HIP

Verdict: **pass on gfx1100 (Radeon RX 7900 XTX, GPU-3b0e1119eaef27ea), a development
card: a working claim, not the result that counts.** No Instinct card was available; the
person decided on 2026-12-17 to stop at the development-card result. The remote pass on an
AMD Instinct card is owed and was not run.

Reproduced: `core.reproduce replay` in a fresh clone of commit cbdde2c exited 0 ("the
verdict reproduced: pass"), on GPU series sha256:b51d9a26f6a03672 pass 2 of 2.

Anchor: freeze 9d0db4649c3a5a2ee5eaf27a379e0edf777d5061, SHA256SUMS
fc3a74776727c048c230dbcc557e4f2d7a0499767e25da00f2c2ff79778bbcd0.

## Matrix (target gfx1100, the only target)

| gate | gfx1100 / common |
|---|---|
| build | green |
| delivery_isolated | green |
| delivery_structure | green (common) |
| preflight | green |
| provenance | green |
| reference | green: 429 frozen metrics, worst at 0.08 of tolerance |
| reference_freeze | green |
| selftest | green (common), all 4 cases red as required |
| tests | green |
| weakening | green (common) |

Unverified targets: every AMD Instinct target (no card available; scope rental $0).

## Patch series (patches/mf/, over upstream ad6073c)

- 0001-launch-syntax-and-bom: strips the UTF-8 BOM from 5 files; `<< <g, b >> >` to `<<<g, b>>>` (29 launches).
- 0002-gpu-runtime-header: adds includes/gpu_runtime.h, mapping the CUDA runtime calls used to HIP under hipcc; CUDA unchanged otherwise.
- 0003-precision-overridable: PRECISION can be set from the compiler command line.
- 0004-hip-makefile: new Makefile.hip (hipcc, --offload-arch, -fgpu-rdc) and a README section; the upstream Makefile is untouched.

## Where the ported code is

The HIP port is published in the GitHub repository
https://github.com/konkolchin/MF-LBM-CUDA-HIP-claude (branch `main`). The repository holds
the enablement project; the port itself is the patch series in `patches/mf/`, applied over
upstream MF-LBM-CUDA (https://github.com/Mahmoud-Sedahmed/MF-LBM-CUDA) at commit
ad6073c16d60567061314a6ad2da6922b421a1e1. To get the ported source:

- `git clone https://github.com/Mahmoud-Sedahmed/MF-LBM-CUDA && cd MF-LBM-CUDA && git checkout ad6073c16d60567061314a6ad2da6922b421a1e1`
- `git apply PATH/patches/mf/*.patch` (in order 0001 to 0004)
- `make -f Makefile.hip OFFLOAD_ARCH=gfx1100 PRECISION=SINGLE_PRECISION` (or `DOUBLE_PRECISION`); see the README section "Building for AMD GPUs (ROCm / HIP)".

## Comparison with the NVIDIA RTX 4080

Both cards are development cards; neither is the result that counts. The RTX 4080
(sm_89, CUDA 13.2) ran the unmodified upstream CUDA code; the RX 7900 XTX ran the HIP port.

### Accuracy

The RX 7900 XTX results are those of the reference gate: each frozen metric of the flow
field after 1000 steps compared against the unmodified source run on the CPU in double
precision (tolerances as decided in D10/D11). "Worst error / tolerance" is the largest
ratio in the group; below 1 passes. **The RTX 4080's accuracy was not measured**: the
timing runs on it kept no flow fields, and the NVIDIA machine was not reachable
from this host (SSH timed out) when this report was written. Those cells are left as
"not measured" rather than filled in.

| Workload | Precision | Quantity | Frozen metrics | RX 7900 XTX: passed | RX 7900 XTX: worst error / tolerance | RTX 4080: accuracy |
|---|---|---|---:|---:|---:|---|
| tube_sphere | SP | phase field phi | 42 | 42 | 0.027 | not measured |
| tube_sphere | SP | density | 42 | 42 | 0.039 | not measured |
| tube_sphere | SP | velocity (X, Y, Z) | 46 | 46 | 0.06 | not measured |
| tube_sphere | SP | saturation of fluid 1 | 1 | 1 | 0.023 | not measured |
| tube_sphere | SP | mean flow velocity (Z) | 1 | 1 | 0.073 | not measured |
| tube_sphere | DP | phase field phi | 42 | 42 | 1.3e-05 | not measured |
| tube_sphere | DP | density | 42 | 42 | 8.9e-07 | not measured |
| tube_sphere | DP | velocity (X, Y, Z) | 46 | 46 | 2.3e-06 | not measured |
| tube_sphere | DP | saturation of fluid 1 | 1 | 1 | 1.1e-07 | not measured |
| tube_sphere | DP | mean flow velocity (Z) | 1 | 1 | 7.2e-07 | not measured |
| Bentheimer | SP | phase field phi | 10 | 10 | 0.079 | not measured |
| Bentheimer | SP | density | 10 | 10 | 0.059 | not measured |
| Bentheimer | SP | velocity (X, Y, Z) | 11 | 11 | 0.054 | not measured |
| Bentheimer | SP | saturation of fluid 1 | 1 | 1 | 0.082 | not measured |
| Bentheimer | SP | mean flow velocity (Z) | 1 | 1 | 0.039 | not measured |
| Bentheimer | DP | phase field phi | 42 | 42 | 0.054 | not measured |
| Bentheimer | DP | density | 42 | 42 | 0.059 | not measured |
| Bentheimer | DP | velocity (X, Y, Z) | 46 | 46 | 0.063 | not measured |
| Bentheimer | DP | saturation of fluid 1 | 1 | 1 | 0.0004 | not measured |
| Bentheimer | DP | mean flow velocity (Z) | 1 | 1 | 0.036 | not measured |

Bulk quantities after 1000 steps:

| Workload | Precision | Quantity | CPU reference | RX 7900 XTX, HIP port | Relative difference | Tolerance (rel) | RTX 4080 |
|---|---|---|---:|---:|---:|---:|---|
| tube_sphere | SP | saturation of fluid 1 | 0.9429315696 | 0.942933752 | 2.3e-06 | 0.0001 | not measured |
| tube_sphere | SP | mean flow velocity (Z) | 0.009360826586 | 0.009361005102 | 1.9e-05 | 0.00026 | not measured |
| tube_sphere | DP | saturation of fluid 1 | 0.9429315696 | 0.9429315696 | 1.1e-15 | 1e-08 | not measured |
| tube_sphere | DP | mean flow velocity (Z) | 0.009360826586 | 0.009360826586 | 7.2e-15 | 1e-08 | not measured |
| Bentheimer | SP | saturation of fluid 1 | 0.9969926269 | 0.9969679212 | 2.5e-05 | 0.0003 | not measured |
| Bentheimer | SP | mean flow velocity (Z) | 0.0004945803585 | 0.0004939901715 | 0.0012 | 0.03 | not measured |
| Bentheimer | DP | saturation of fluid 1 | 0.9969926269 | 0.9969926269 | 4e-12 | 1e-08 | not measured |
| Bentheimer | DP | mean flow velocity (Z) | 0.0004945803585 | 0.0004945803559 | 5.2e-09 | 1.5e-07 | not measured |

The 99 single-precision Bentheimer metrics not frozen (spread of correct builds too wide)
are not in these tables.

### Execution time

Wall clock from process start to exit, including geometry read and the final field write;
median of runs 2-4 after a warm-up run. Full per-run tables: `notes/timing/amd-vs-nvidia.md`.

| Workload (1000 steps) | Precision | RX 7900 XTX, HIP port: median (s) | RTX 4080, original CUDA: median (s) | Faster card | Speed-up |
|---|---|---:|---:|---|---:|
| tube_sphere | SP | 0.73 | 0.57 | RTX 4080 | 1.28x |
| tube_sphere | DP | 2.04 | 1.54 | RTX 4080 | 1.32x |
| Bentheimer | SP | 16.87 | 16.41 | RTX 4080 | 1.03x |
| Bentheimer | DP | 42.72 | 47.85 | RX 7900 XTX | 1.12x |

## Not verified

- The remote pass on an AMD Instinct card (required by the core before handover; not run).
- The weakening detector is a check, not proof that no test was weakened.
- 99 single-precision Bentheimer metrics are not frozen: their correct-build spread is too wide to judge (refs/reference_values.json, notes/reference-crosscheck.md).
- The core copy is "not independently verified" for every cell.
- The accuracy of the RTX 4080 (original CUDA) run was not measured.

## Core defect found

In a replay from a fresh clone, the replay counts its GPU-series pass in the PROJECT's
evidence/gpu_series_passes.jsonl (as handoff.md says), but `approved_peers`
(.core/core/loop/gpu_series.py:851) reads the CLONE's log, sees no counted pass, and refuses
the KFD peer to delivery_isolated. Worked around by committing the project's log (with a real
counted pass) before cloning.

## What the AI decided for you


- `scope:library.workload`: library.workload = "MF-LBM-CUDA multiphase color-gradient LBM (D3Q19, MRT, AA streaming) as shipped in input/simulation_control.txt - imbibition (initial_fluid_distribution_option 2) through the Bentheimer sandstone geometry bentheimer_in10_240_240_240_out10 (240x240x260), pressure inlet/outlet BC, 1000 time steps, built in both SINGLE_PRECISION and DOUBLE_PRECISION; plus the small tube_sphere geometry as a fast smoke case" (delegated: level full, set by kkolchin4 at 2026-12-15T21:18:11+00:00 (confirmed; was repo: README.md, input/simulation_control.txt, input/Geometry_File_Path.txt, includes/solver_precision.h)). To revert: core.scope set . library.workload VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `scope:library.out_of_scope`: library.out_of_scope = ["Windows / MS Visual Studio build (MF-LBM-CUDA.sln, MF-LBM-CUDA.vcxproj)", "multi-GPU / MPI decomposition (npx=npy=npz=1; not implemented upstream)", "full-length production runs (max_time_step 500000)"] (delegated: level full, set by kkolchin4 at 2026-12-15T21:18:11+00:00 (confirmed; was repo: README.md (Potential future upgrades: Multi-GPU), input/simulation_control.txt)). To revert: core.scope set . library.out_of_scope VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `scope:delivery.per_target`: delivery.per_target = false (delegated: level full, set by kkolchin4 at 2026-12-15T21:18:11+00:00 (confirmed; was default: one delivery for all targets)). To revert: core.scope set . delivery.per_target VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `scope:delivery.form`: delivery.form = "patch_series" (delegated: level full, set by kkolchin4 at 2026-12-15T21:18:11+00:00 (confirmed; was default: a patch series over the pinned upstream revision)). To revert: core.scope set . delivery.form VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `scope:delivery.third_party_compat_layers`: delivery.third_party_compat_layers = false (delegated: level full, set by kkolchin4 at 2026-12-15T21:18:11+00:00 (confirmed; was default: the project enables AMD's own stack; a third-party CUDA-on-AMD layer is not tried)). To revert: core.scope set . delivery.third_party_compat_layers VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `scope:correctness.reference_source`: correctness.reference_source = "cpu" (delegated: level full, set by kkolchin4 at 2026-12-15T21:18:11+00:00 (confirmed; was repo: adapters/reference.py and notes/reference-crosscheck.md (MF-LBM-CUDA ad6073c unmodified source executed on the CPU through adapters/reference/cpu_shim; D09))). To revert: core.scope set . correctness.reference_source VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `scope:correctness.tolerances`: correctness.tolerances = "Judged on scalar metrics of the full flow field after 1000 steps (per field sum, L2 norm, z-slab means, fixed probe points; saturation and mean flow), against the library unmodified source run on the CPU in double precision. Per metric the tolerance is the larger of a floor and 10x the largest difference that alternative correct CPU builds of the same source (FMA contraction; single precision) show in that metric group. Floors - DOUBLE build: phi 1e-9 abs, density 1e-9 rel, velocity 1e-8 (rel for norms, on the field RMS scale otherwise), bulk 1e-8 rel; SINGLE build vs the double reference: phi 1e-3, density 1e-5, velocity 1e-3, bulk 1e-4. A metric whose tolerance would exceed 5% rel or a tenth of its own scale is not frozen (listed in refs/reference_values.json)" (delegated: level full, set by kkolchin4 at 2026-12-15T21:18:11+00:00 (confirmed; was repo: notes/reference-crosscheck.md (correct-build spread measured 2026-12-16 on CPU builds of MF-LBM-CUDA ad6073c); agent proposal D10)). To revert: core.scope set . correctness.tolerances VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `scope:correctness.nvidia_available`: correctness.nvidia_available = false (delegated: level full, set by kkolchin4 at 2026-12-15T21:18:11+00:00 (confirmed; was probe: lspci on this host, 2026-12-15: only AMD Navi 31 (RX 7900 XTX) and Raphael iGPU, no NVIDIA device)). To revert: core.scope set . correctness.nvidia_available VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `scope:optimization.metric`: optimization.metric = "none" (delegated: level full, set by kkolchin4 at 2026-12-15T21:18:11+00:00 (confirmed; was default: no optimisation, so no metric)). To revert: core.scope set . optimization.metric VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `scope:data.sets`: data.sets = ["input/geometry/bentheimer_in10_240_240_240_out10.dat", "input/geometry/tube_sphere.dat"] (delegated: level full, set by kkolchin4 at 2026-12-15T21:18:11+00:00 (confirmed; was repo: input/geometry/, input/simulation_control.txt geo_file_path_)). To revert: core.scope set . data.sets VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `scope:machine.containers`: machine.containers = true (delegated: level full, set by kkolchin4 at 2026-12-15T21:18:11+00:00 (confirmed; was probe: core.probe_host --tools, docker present)). To revert: core.scope set . machine.containers VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `scope:machine.network`: machine.network = true (delegated: level full, set by kkolchin4 at 2026-12-15T21:18:11+00:00 (confirmed; was probe: git ls-remote and git clone of https://github.com/Mahmoud-Sedahmed/MF-LBM-CUDA succeeded from this host, 2026-12-15)). To revert: core.scope set . machine.network VALUE --source 'person: ...' (after the freeze, a re-freeze the person approves)
- `ann-b6c8d66d901e`: announced GPU use of GPU-3b0e1119eaef27ea (gfx1100) at 2026-12-15T22:13:24+00:00; no answer, so it ran after 30 minutes if the level was full, alongside any other work. To revert: core.loop.gpu_announce answer --id ann-b6c8d66d901e --choice deny --decided-by NAME (stops the passes not yet run)
- `ann-c64afac6b251`: announced GPU use of GPU-3b0e1119eaef27ea (gfx1100) at 2026-12-15T23:17:49+00:00; no answer, so it ran after 30 minutes if the level was full, alongside any other work. To revert: core.loop.gpu_announce answer --id ann-c64afac6b251 --choice deny --decided-by NAME (stops the passes not yet run)
- `ann-31a87c2b4f2b`: announced GPU use of GPU-3b0e1119eaef27ea (gfx1100) at 2026-12-16T01:41:35+00:00; no answer, so it ran after 30 minutes if the level was full, alongside any other work. To revert: core.loop.gpu_announce answer --id ann-31a87c2b4f2b --choice deny --decided-by NAME (stops the passes not yet run)
- `ann-72b56d6b76b5`: announced GPU use of GPU-3b0e1119eaef27ea (gfx1100) at 2026-12-16T08:51:39+00:00; no answer, so it ran after 30 minutes if the level was full, alongside any other work. To revert: core.loop.gpu_announce answer --id ann-72b56d6b76b5 --choice deny --decided-by NAME (stops the passes not yet run)
- `ann-ab6de7d2c8a6`: announced GPU use of GPU-3b0e1119eaef27ea (gfx1100) at 2026-12-17T10:08:16+00:00; no answer, so it ran after 30 minutes if the level was full, alongside any other work. To revert: core.loop.gpu_announce answer --id ann-ab6de7d2c8a6 --choice deny --decided-by NAME (stops the passes not yet run)
- `D01`: D01: Which workload does the port run?: chose a (shipped Bentheimer imbibition deck, 1000 steps, SP+DP builds, plus tube_sphere smoke case) from a/b/c; say revert D01. To revert: core.choices revert D01
- `D03`: D03: Which tolerances decide a correct port?: chose a (DP: phi 1e-9 abs, rho 1e-9 / u 1e-8 rel L2, bulk 1e-8; SP vs DP ref: phi 1e-3, rho 1e-5, u 1e-3, bulk 1e-4 at step 1000) from a/b; say revert D03. To revert: core.choices revert D03
- `D04`: D04: Which data sets are used?: chose a (bentheimer_in10_240_240_240_out10 and tube_sphere) from a/b; say revert D04. To revert: core.choices revert D04
- `D05`: D05: What is out of scope?: chose a (Windows/MSVC build, multi-GPU/MPI, full-length 500000-step runs) from a/b; say revert D05. To revert: core.choices revert D05
- `D06`: D06: Is correctness.nvidia_available true?: chose a (false) from a/b; say revert D06. To revert: core.choices revert D06
- `D08`: D08: How are the field tolerances (D03) expressed as frozen scalar metrics, which the core judges itself?: chose a (per field: sum and L2 norm (rel), z-slab means and fixed probe-point values (abs, scaled by the field's RMS), plus saturation and flow rate) from a/b; say revert D08. To revert: core.choices revert D08
- `D09`: D09: What is the correctness reference, now that LANL MF-LBM is not round-off equivalent to MF-LBM-CUDA?: chose a (the library's own unmodified CUDA source at ad6073c, executed on the CPU (g++, OpenMP) through a CUDA-runtime shim; kernels run per (block, thread), exact since they share no memory and never synchronise; double precision) from a/b/c; say revert D09. To revert: core.choices revert D09
- `D10`: D10: The D03 double-precision bar (1e-9) cannot hold on Bentheimer: correct CPU builds of the unmodified source differ by phi 3e-4 there after 1000 steps (from step 100 on), and single precision diverges O(1) pointwise. How is the bar set?: chose a (per metric: max(D03 floor, 10x the largest difference alternative correct CPU builds show in its group); metrics needing more than 5% rel or a tenth of their scale are not frozen) from a/b/c; say revert D10. To revert: core.choices revert D10
- `D11`: D11: The first calibration rested on one alternative build per precision; on the GPU prototype one Bentheimer metric then sat at 0.96 of its tolerance. How many alternative correct builds calibrate the spread?: chose a (three per precision (g++ FMA baseline x86-64, g++ FMA tuned for the host, AMD clang FMA), plus the plain SP build for SP; factor stays 10) from a/b/c; say revert D11. To revert: core.choices revert D11
