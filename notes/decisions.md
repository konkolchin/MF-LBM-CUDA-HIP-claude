<!-- rendered from notes/choices.jsonl by core.choices: edit the log, not this file; sha256 0ca4a1ad6820f7aef9f8b733782549415b90a62a4be3fdf2f8b74b405ac83414 -->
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

## D02: What is the correctness reference? -- REVERTED 2026-12-15T22:13:39Z

- at: 2026-12-15T21:19:20Z, phase: -, gate: initial-choices at level full, decided by: agent
- option a: original LANL MF-LBM (Fortran) on the CPU, double precision  **(chosen)**
- option b: CUDA build on an NVIDIA card
- option c: a CPU re-implementation of the CUDA kernels written by the agent
- why: no NVIDIA card on this host (lspci); LANL MF-LBM is an independent code of the same model and is BSD-3
- consequence: the reference build is part of the adapt phase; if the two codes differ in a deck option, the reference adapter maps the deck, not the library
- reverted by person: cross-check 2026-12-15: LANL MF-LBM and MF-LBM-CUDA differ beyond round-off from step 1 at the fluid interface (z 5-10) and the outlet (phi max diff 0.12, rel L2 1e-2 at step 1000 on tube_sphere), besides the documented body-force deviation; the two codes are not the same computation, so LANL cannot carry a round-off bar; choices that depend on it, to look at again: D07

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

## D07: LANL MF-LBM sets a body force under the pressure inlet; MF-LBM-CUDA zeroes it (author's marked deviation, Init_multiphase.cpp:202). How does the reference handle it? -- REVERTED 2026-12-15T22:13:39Z

- at: 2026-12-15T21:57:12Z, phase: -, gate: initial-choices at level full, decided by: agent
- option a: align the LANL reference with a one-line, documented reference-side patch (force_Z = 0 under inlet_BC 2)  **(chosen)**
- option b: change the workload to the velocity inlet (inlet_BC 1)
- option c: write an own CPU re-implementation instead of LANL
- why: keeps the shipped deck (D01) and an independent code; the deviation is the library author's deliberate, documented choice
- consequence: adapters/reference/lanl-0001-pressure-inlet-zero-body-force.patch is part of the frozen reference build; any further unmarked deviation is found by the pre-freeze cross-check
- depends on: D02
- reverted by person: D02 reverted: the LANL alignment patch is no longer part of the reference; choices that depend on it, to look at again: none

## D08: How are the field tolerances (D03) expressed as frozen scalar metrics, which the core judges itself?

- at: 2026-12-15T21:57:12Z, phase: -, gate: initial-choices at level full, decided by: agent
- option a: per field: sum and L2 norm (rel), z-slab means and fixed probe-point values (abs, scaled by the field's RMS), plus saturation and flow rate  **(chosen)**
- option b: the run adapter reads refs/ fields and reports the max diff itself
- why: every comparison stays in the core against the hashed refs/; an adapter that reads refs/ is not covered by the freeze checks
- consequence: the frozen expected.json lists a few hundred scalar metrics per precision; no adapter reads refs/
- depends on: D03
- to overturn: say `revert D08`

## D09: What is the correctness reference, now that LANL MF-LBM is not round-off equivalent to MF-LBM-CUDA?

- at: 2026-12-15T22:13:39Z, phase: -, gate: initial-choices at level full, decided by: agent
- option a: the library's own unmodified CUDA source at ad6073c, executed on the CPU (g++, OpenMP) through a CUDA-runtime shim; kernels run per (block, thread), exact since they share no memory and never synchronise; double precision  **(chosen)**
- option b: LANL MF-LBM with tolerances widened to the observed model difference (~1e-2)
- option c: an NVIDIA run of the original
- why: no NVIDIA card here; a 1e-2 bar would miss real port defects; the CPU execution of the unmodified upstream source agrees with a mechanical HIP build on gfx1100 to 5.7e-14 (phi) and 1.3e-15 (density) after 1000 steps, so the D03 bar is both reachable and tight
- consequence: the reference is independent of the GPU and of the patch series (built from the pinned, unpatched source with only a runtime shim and a launch-syntax rewrite), but not of the upstream algorithm: it judges the port, not the physics. LANL stays as a physical sanity check in notes/, outside the frozen bar
- to overturn: say `revert D09`

## D10: The D03 double-precision bar (1e-9) cannot hold on Bentheimer: correct CPU builds of the unmodified source differ by phi 3e-4 there after 1000 steps (from step 100 on), and single precision diverges O(1) pointwise. How is the bar set?

- at: 2026-12-15T23:17:12Z, phase: -, gate: initial-choices at level full, decided by: agent
- option a: per metric: max(D03 floor, 10x the largest difference alternative correct CPU builds show in its group); metrics needing more than 5% rel or a tenth of their scale are not frozen  **(chosen)**
- option b: shorten the Bentheimer run
- option c: drop Bentheimer from the reference
- why: the spread starts within 100 steps, so shortening does not help; the rule keeps the D03 floor wherever correct builds agree to round-off (tube_sphere DP stays at 1e-9) and is calibrated on reference-vs-reference evidence only, never on the port
- consequence: 461 frozen metrics, 67 not frozen (single-precision Bentheimer point values and velocity norms, listed in refs/reference_values.json); the GPU prototype passes all 461, worst at 0.60 of its tolerance
- depends on: D09
- to overturn: say `revert D10`

## D11: The first calibration rested on one alternative build per precision; on the GPU prototype one Bentheimer metric then sat at 0.96 of its tolerance. How many alternative correct builds calibrate the spread?

- at: 2026-12-15T23:34:31Z, phase: -, gate: initial-choices at level full, decided by: agent
- option a: three per precision (g++ FMA baseline x86-64, g++ FMA tuned for the host, AMD clang FMA), plus the plain SP build for SP; factor stays 10  **(chosen)**
- option b: keep one alternative build
- option c: raise the factor from 10
- why: a spread estimated from one build is a sample of one; more legitimate rounding orders estimate it better without changing the rule; said plainly: the GPU prototype's margin prompted this, but the calibration itself still uses CPU builds only
- consequence: the reference build takes about 35 minutes (8 CPU builds x 2 cases); the tolerances come out from more evidence and may move either way
- depends on: D10
- to overturn: say `revert D11`
