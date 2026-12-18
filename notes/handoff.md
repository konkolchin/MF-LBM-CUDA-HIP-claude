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

## Not verified

- The remote pass on an AMD Instinct card (required by the core before handover; not run).
- The weakening detector is a check, not proof that no test was weakened.
- 99 single-precision Bentheimer metrics are not frozen: their correct-build spread is too wide to judge (refs/reference_values.json, notes/reference-crosscheck.md).
- The core copy is "not independently verified" for every cell.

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
