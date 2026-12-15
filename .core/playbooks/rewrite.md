# Rewrite: level L3, any change the frozen judge passes

This playbook is not yet written: this page holds only the entry condition,
what the phase may change and the command that closes it. If `core.phase`
sends you here, [blocker] stop and tell the human that the rewrite playbook is
not yet written; do not improvise the phase from this page or from memory.

**Entry condition:** `python3.10 -I CORE/bin/aec core.phase PROJECT` prints
`phase: rewrite`: levels L1 and L2 are closed (`evidence/milestones/`), L3 is
not, the scope's `optimization.level` is L3, and no reference cell is red.

**Allowed changes:** any change to the code that the frozen reference judge
passes within its tolerances: kernel bodies, kernels fused across launches,
the data layout, host-side pipeline work (asynchronous I/O, pinned buffers,
copies overlapped with compute), a library call swapped in the source, and a
restructured algorithm. The reference, its judge and its tolerances stay as
frozen, as at every level.

**Closing command:** NOT YET AVAILABLE (core.milestone close, task P9)
