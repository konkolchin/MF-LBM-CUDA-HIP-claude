<!-- rendered from notes/choices.jsonl by core.choices: edit the log, not this file; sha256 66cfa69e108a81add59b9ccc69c2505d7f498ea1da67bc038b348eea944e1a73 -->
# Decisions

The agent's choices, newest last. Each is one the agent made itself; to overturn one, say `revert Dnn`. The person's reserved decisions are not here: they are signed and recorded by the approve commands.

## D01: Which workload does the port run?

- at: 2026-12-15T21:19:20Z, phase: -, gate: initial-choices at level full, decided by: agent
- option a: shipped Bentheimer imbibition deck, 1000 steps, SP+DP builds, plus tube_sphere smoke case  **(chosen)**
- option b: full shipped deck (500000 steps)
- option c: benchmark mode only (benchmark_cmd 1)
- why: upstream has no test suite; the shipped deck is the author's own case, and 1000 steps exercises every kernel and BC while staying minutes long
- consequence: the reference is generated once for 1000 steps; longer runs are out of scope
- to overturn: say `revert D01`

## D02: What is the correctness reference?

- at: 2026-12-15T21:19:20Z, phase: -, gate: initial-choices at level full, decided by: agent
- option a: original LANL MF-LBM (Fortran) on the CPU, double precision  **(chosen)**
- option b: CUDA build on an NVIDIA card
- option c: a CPU re-implementation of the CUDA kernels written by the agent
- why: no NVIDIA card on this host (lspci); LANL MF-LBM is an independent code of the same model and is BSD-3
- consequence: the reference build is part of the adapt phase; if the two codes differ in a deck option, the reference adapter maps the deck, not the library
- to overturn: say `revert D02`

## D03: Which tolerances decide a correct port?

- at: 2026-12-15T21:19:20Z, phase: -, gate: initial-choices at level full, decided by: agent
- option a: DP: phi 1e-9 abs, rho 1e-9 / u 1e-8 rel L2, bulk 1e-8; SP vs DP ref: phi 1e-3, rho 1e-5, u 1e-3, bulk 1e-4 at step 1000  **(chosen)**
- option b: one loose tolerance for both precisions (1e-3)
- why: upstream defines none; DP round-off over 1000 steps stays far below 1e-9, FP32 round-off near 1e-4..1e-3
- consequence: tight DP bar catches real port defects; if the CPU reference diverges by ordering alone, that shows up at adapt before the freeze
- to overturn: say `revert D03`

## D04: Which data sets are used?

- at: 2026-12-15T21:19:20Z, phase: -, gate: initial-choices at level full, decided by: agent
- option a: bentheimer_in10_240_240_240_out10 and tube_sphere  **(chosen)**
- option b: all four shipped geometries
- why: the first is the deck's default, the second is small and fast; the others need other deck settings
- consequence: two data sets, no test-surface change
- to overturn: say `revert D04`

## D05: What is out of scope?

- at: 2026-12-15T21:19:20Z, phase: -, gate: initial-choices at level full, decided by: agent
- option a: Windows/MSVC build, multi-GPU/MPI, full-length 500000-step runs  **(chosen)**
- option b: nothing excluded
- why: the target is Linux ROCm; multi-GPU is not implemented upstream
- consequence: the .sln/.vcxproj are not touched by the patch series
- to overturn: say `revert D05`

## D06: Is correctness.nvidia_available true?

- at: 2026-12-15T21:19:20Z, phase: -, gate: scope-provisional at level full, decided by: agent
- option a: false  **(chosen)**
- option b: true
- why: lspci shows no NVIDIA device on this host
- consequence: no CUDA comparison run; the CPU reference is the only judge
- to overturn: say `revert D06`
