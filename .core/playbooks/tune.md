# Tune: level L2, the port tuned without changing its logic

This playbook is not yet written: this page holds only the entry condition,
what the phase may change and the command that closes it. If `core.phase`
sends you here, [blocker] stop and tell the human that the tune playbook is
not yet written; do not improvise the phase from this page or from memory.

**Entry condition:** `python3.10 -I CORE/bin/aec core.phase PROJECT` prints
`phase: tune`: level L1 is closed (`evidence/milestones/L1.json`), L2 is not,
the scope's `optimization.level` is L2 or L3, and no reference cell is red.

**Allowed changes:** tuning that leaves the program's logic as it is: the
launch configuration and `__launch_bounds__`, environment and runtime
settings, compiler flags, and the library choice and its configuration. A
library is chosen here only through the build, link or runtime configuration;
an edit that swaps a library call in the source is L3. Any other change to
the source is level L3 (`rewrite.md`).

**Closing command:** NOT YET AVAILABLE (core.milestone close, task P9)
