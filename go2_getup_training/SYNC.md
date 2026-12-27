# Fork sync notes — Go2 self-righting

- Repository: <https://github.com/LsqyRobot/IsaacLab>
- Branch: **`go2-getup-isaaclab31`**
- Base: official **Isaac Lab v3.1.0** (`ea68a5be7af4e4bc6d8f9d8d24f51c2a189af278`)
- Folder: <https://github.com/LsqyRobot/IsaacLab/tree/go2-getup-isaaclab31/go2_getup_training>
- Compare: <https://github.com/LsqyRobot/IsaacLab/compare/v3.1.0...go2-getup-isaaclab31>

This branch integrates **only the self-righting (翻身站立) work**:
`go2_getup/`, Go2 USD assets, get-up scripts, self-righting docs, checkpoints,
evaluations and videos.  `go2_getup/external_callback.py` imports only
`go2_getup`, so this branch has no dependency on `go2_locomotion`.

The blind-walking work is intentionally **not included** here.  The earlier
experimental branch `go2-locomotion-isaaclab31` has been **deleted** from the fork
because the user did not like those gait versions.  Only the latest natural-trot
v5 walking experiment remains in the original local workspace (not integrated
into this branch).  The fork's original `release/3.0.0-beta2` branch was never
modified.  Current remote branches are `go2-getup-isaaclab31` and
`release/3.0.0-beta2` only.

## Included

- `go2_getup/` — all self-righting task configs, rewards, events, curriculum,
  terminations (including slow speed-cap), Go2 robot config and external task registration
- `assets/unitree_go2/` — official Go2 USD dependency copy
- `scripts/` — get-up training/evaluation/playback scripts, diagnostics, report tools;
  `_env.ps1` auto-detects the parent Isaac Lab checkout as `ISAACLAB_ROOT`
- `artifacts/checkpoints/go2_getup_final.pt` — recommended final policy (94.5% strict success)
- `artifacts/checkpoints/slow_variant/go2_getup_slow_2149.pt` — optional slower variant
  (90.9% success, gentle 54.3%)
- exported `policy.pt` / `policy.onnx`, and the candidate checkpoints used in notes
- `artifacts/evaluation/final`, `artifacts/evaluation/slow_2149` — strict eval reports
- `artifacts/video/` — self-righting demos, GIF previews and keyframes
- `docs/` — `EXPERIMENTS_GETUP.md` (self-righting part of the experiment log),
  `SLOW_RECOVERY.md`, `CURRICULUM_4096.md`

## Not copied

Raw multi-GB `logs/rsl_rl` run snapshots, temporary logs/caches, and all
walking-only code/checkpoints/docs.  Selected checkpoints and final evaluations are
under `artifacts/`; original run names/seeds are in the docs.

## Validation done before pushing

- Fork-local import of `go2_getup`, task resolution for `Go2-GetUp-Mixed`,
  checking local USD path exists inside the fork copy.
- Markdown relative links in this folder validated against copied files.
- Pushed branch tip verified with `git ls-remote` after push.
- No new GPU training was run inside the fork clone; the checks were executed in
  the original installed Isaac Lab v3.1.0 environment.

Use `artifacts/checkpoints/go2_getup_final.pt` (or the slow variant) with
`scripts/evaluate.ps1` / `scripts/play.ps1`.  Simulation only; no real-Go2 validation.
