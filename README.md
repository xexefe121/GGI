# simnav2

MuJoCo-native Unitree G1 teleop sandbox using `unitree_rl_mjlab` locomotion policy, with:

- GTA-style chase camera
- FPV inset camera
- `WASD/QE` control
- fall detection + auto-reset
- optional stabilization assist / god mode
- episode logging + unattended self-test

## Why this backend

This project uses `unitree_rl_mjlab` (MuJoCo-native) instead of forcing an Isaac/PhysX-trained policy into MuJoCo. That removes the biggest sim-to-sim mismatch and makes the sim usable for gameplay and data collection.

## Setup (Windows)

1. Install Python 3.10+.
2. From `h:\simnav2`, install deps:

```powershell
python -m pip install -r requirements.txt
```

Or install as an editable package:

```powershell
python -m pip install -e .
```

3. Clone `unitree_rl_mjlab` (already done in this workspace, but command is here for completeness):

```powershell
git clone https://github.com/unitreerobotics/unitree_rl_mjlab vendor\unitree_rl_mjlab
```

## Run

Normal playable run (windowed, no timeout):

```powershell
cd h:\simnav2
python -m simnav2.main
```

Optional fullscreen:

```powershell
python -m simnav2.main --fullscreen
```

PowerShell helpers (same behavior):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_game.ps1
```

## Controls

- `W/A/S/D`: move relative to chase camera yaw
- `Q/E`: yaw rate
- Right mouse drag: orbit chase camera
- Mouse wheel: zoom chase camera
- `F`: toggle FPV inset
- `G`: toggle god mode (full stabilization assist)
- `R`: manual reset to standing pose
- `T`: toggle goal-tracking autopilot
- `N`: sample next goal (visible green marker)
- `ESC`: quit
- `Z/X`: hands open/close (if a hand-equipped G1 model is loaded; mjlab G1 default has no hands)

## Debug / Self-test (unattended)

This is the built-in verification loop for overnight runs and regression checks.

Run:

```powershell
python -m simnav2.main --headless --self-test
```

What it verifies automatically:

- policy loads and steps
- robot stands and moves through scripted commands
- path length exceeds threshold
- excessive collapse is rejected
- reset count stays within threshold
- backward (`S`) camera yaw drift stays within threshold (GTA camera regression guard)

Outputs:

- `logs\selftest\episode_...\meta.json`
- `logs\selftest\episode_...\steps.jsonl`
- `logs\selftest\episode_...\selftest_summary.json`

## Goal Tracking (beyond mimic)

This is a high-level goal layer on top of the mjlab G1 velocity locomotion policy. It does not replace walking control; it generates `vx / vy / yaw_rate` commands toward a target.

Run with autonomous goal tracking:

```powershell
python -m simnav2.main --goal-autopilot
```

Unattended goal verification (random goals + pass/fail summary):

```powershell
python -m simnav2.main --headless --goal-self-test
```

Useful flags:

- `--goal-reach-radius 0.45`
- `--goal-timeout-seconds 18`
- `--goal-bounds -5 5 -4 4`
- `--goal-seed 123`

The goal marker is rendered as a green sphere in the MuJoCo scene and moves when a new goal is sampled.

## Episode Logging (for data collection)

Enable logging on normal runs:

```powershell
python -m simnav2.main --log-dir h:\simnav2\logs\runs
```

Logged data includes:

- torso pose/yaw/height
- commands (`vx, vy, yaw`)
- chase and FPV camera poses
- policy step count
- goal status (`goal_id`, target xy, distance, heading error, reached/timeout counters)
- assist/god/reset/fall debug state

## Sim2Real positioning (important)

This project is a good **sim2real pipeline component** for:

- high-level navigation / obstacle avoidance data collection
- teleop demonstrations at velocity-command level
- sim2sim task validation and policy iteration in MuJoCo

It is **not** a claim of exact 1:1 real G1 behavior out of the box. You still need:

- model calibration
- domain randomization
- sensor noise / delay modeling
- real-robot validation and tuning

## Convenience scripts

- `scripts\setup_env.ps1`: install Python deps
- `scripts\clone_deps.ps1`: clone/update `unitree_rl_mjlab`
- `scripts\clean_repo.ps1`: remove generated logs / caches before publishing
- `scripts\run_game.ps1`: launch the game
- `scripts\selftest.ps1`: run headless self-test
- `scripts\goaltest.ps1`: run headless random-goal self-test

## Project layout

```text
simnav2/
  simnav2/          # app source
  assets/           # MuJoCo scene
  scripts/          # helper scripts
  vendor/           # local dependency checkout (ignored by git)
  logs/             # generated runs/self-tests (ignored by git)
```

## Publishing checklist

Before publishing:

1. Run `scripts\clean_repo.ps1` to remove generated caches/logs from your working tree.
2. Verify `vendor/` is not committed (it is ignored by default).
3. Keep `THIRD_PARTY_NOTICES.md` in sync with any added dependencies/assets.
4. Re-run `scripts\selftest.ps1` and `scripts\goaltest.ps1`.

## License

This repository is released under the MIT License. See `LICENSE`.

## Third-party notices

See `THIRD_PARTY_NOTICES.md` for upstream dependency/license notes (`unitree_rl_mjlab`, etc.).
