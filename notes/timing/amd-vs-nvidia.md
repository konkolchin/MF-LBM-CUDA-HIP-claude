# Execution times: RX 7900 XTX (HIP port) vs RTX 4080 (original CUDA)

Development cards only, not the result that counts (no AMD Instinct card was measured).
Generated from the raw results in `raw/` (one JSON line per workload, as printed by
`time_mf.py`); method and limits as in `dev-cards-2026-12-17.md`. Each workload ran 4
times: run 1 is the warm-up, the measure is the median of runs 2-4. Times are wall clock
from process start to exit, including geometry read and the final field write.

## Comparison

| Workload (1000 steps) | Precision | RX 7900 XTX, HIP port: median (s) | RTX 4080, original CUDA: median (s) | Faster card | Speed-up of the faster card |
|---|---|---:|---:|---|---:|
| tube_sphere (tests) | SP | 0.73 | 0.57 | RTX 4080 | 1.28x |
| tube_sphere (tests) | DP | 2.04 | 1.54 | RTX 4080 | 1.32x |
| Bentheimer 240x240x260 (reference) | SP | 16.87 | 16.41 | RTX 4080 | 1.03x |
| Bentheimer 240x240x260 (reference) | DP | 42.72 | 47.85 | RX 7900 XTX | 1.12x |

## Per card

### AMD Radeon RX 7900 XTX (gfx1100), HIP port (patches 0001-0004), ROCm hipcc

| Workload (1000 steps) | Precision | Warm-up (s) | Runs 2-4 (s) | Median (s) | Min (s) | Max (s) | Program's own speed (MLUPS) |
|---|---|---:|---|---:|---:|---:|---:|
| tube_sphere (tests) | SP | 0.76 | 0.72, 0.73, 0.73 | 0.73 | 0.72 | 0.73 | 670 |
| tube_sphere (tests) | DP | 2.05 | 2.05, 2.03, 2.04 | 2.04 | 2.03 | 2.05 | 172 |
| Bentheimer 240x240x260 (reference) | SP | 16.91 | 16.87, 16.92, 16.87 | 16.87 | 16.87 | 16.92 | 1559 |
| Bentheimer 240x240x260 (reference) | DP | 42.54 | 42.72, 42.66, 42.73 | 42.72 | 42.66 | 42.73 | 473 |

### NVIDIA GeForce RTX 4080 (sm_89), unmodified upstream CUDA, CUDA 13.2

| Workload (1000 steps) | Precision | Warm-up (s) | Runs 2-4 (s) | Median (s) | Min (s) | Max (s) | Program's own speed (MLUPS) |
|---|---|---:|---|---:|---:|---:|---:|
| tube_sphere (tests) | SP | 0.68 | 0.57, 0.57, 0.57 | 0.57 | 0.57 | 0.57 | 1478 |
| tube_sphere (tests) | DP | 1.53 | 1.54, 1.54, 1.55 | 1.54 | 1.54 | 1.55 | 264 |
| Bentheimer 240x240x260 (reference) | SP | 16.41 | 16.39, 16.41, 16.45 | 16.41 | 16.39 | 16.45 | 1890 |
| Bentheimer 240x240x260 (reference) | DP | 47.82 | 47.84, 48.12, 47.85 | 47.85 | 47.84 | 48.12 | 419 |

MLUPS is the program's own "Code speed" line (solver only, excludes I/O); it is the
program's claim, not the measure.
