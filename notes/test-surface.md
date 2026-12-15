# Test surface and test inventory (mf, MF-LBM-CUDA at ad6073c)

## The library's own tests

MF-LBM-CUDA ships **no test suite**: no test sources, no test runner, no CTest
or make test target (intake capture `01-files-at-revision.txt`). What it ships
is one worked example: the input deck `input/simulation_control.txt` with
`input/job_status.txt`, `input/Geometry_File_Path.txt`, `input/comments.txt`
and four geometries in `input/geometry/`.

## What the `test_runner` adapter runs (PROPOSAL, the person's decision)

`adapters/test_runner.py` runs the shipped deck (run control per
`adapters/mf_case.py`: 1000 steps, full field at the last step) on the shipped
geometry `tube_sphere` (60x60x80), once per precision the library offers:

| test id | what passes |
|---|---|
| `shipped_deck::tube_sphere::sp` | exit 0, "Solver precision: Single precision", "reached the maximum time step", a full flow field at step 1000 with finite values |
| `shipped_deck::tube_sphere::dp` | the same, double precision |

2 tests. Correctness against the reference is the `reference` gate's (both
precisions, `tube_sphere` and `bentheimer_in10_240_240_240_out10`), not this
gate's. Intake ran nothing (the unmodified library does not build for AMD),
so no test was observed failing or skipped there.

Whether this shipped example counts as the library's tests is the person's
decision (adapt step 3). Until then the `tests` gate cannot pass on a library
with zero tests.

## The fenced test surface (`project.yaml`, `test_surface`)

The template's common test patterns, plus `input/**`: the deck, the job-status
and geometry-path files and the geometries, which decide what the tests and the
reference run. `**/Makefile` stays fenced (judged by changed lines; the
library's Makefile defines no test). `core.weakening.suggest` could not trace
the runner: on the baseline tree the library does not build for AMD, so the
runner exits 2 (said, not hidden).

## Selftest weakening case

`selftest/weakening.patch` raises `convergence_criteria` in the shipped deck
from 1e-4 to 1e-1: a loosened acceptance criterion on a fenced file.
