# Targets

- `gfx1100` (Radeon RX 7900 XTX, PCI 03:00.0 on this host): **DEVELOPMENT** card.
  Declared the target by the person ("The target is the AMD GPU on this machine.",
  2026-12-15). The core's only profile today (`.core/amd/targets/gfx1100.yaml`,
  `role: development`). A pass on it is a working claim (exit 5), not the result
  that counts.
- The AMD Instinct target: not named yet. Its profile is captured on the card
  itself, never written from memory. Adding it later changes what was frozen and
  costs a re-freeze, which is the person's decision. The remote verification
  pass on an Instinct is required before handoff.
- The Raphael iGPU (PCI 10:00.0) is not a target; mask by UUID so only the
  7900 XTX is visible to GPU runs.

## GPU probe (core.probe_host --gpus, 2026-12-15, with the person's yes)

- gfx1100, Radeon RX 7900 XTX, UUID `GPU-3b0e1119eaef27ea`, wave 32, selectable.
  Mask GPU runs with `ROCR_VISIBLE_DEVICES=GPU-3b0e1119eaef27ea`.
- gfx1036, Raphael iGPU, not selectable (UUID `GPU-XX`).
