from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np


def _vec3(v: Any) -> list[float]:
    arr = np.asarray(v, dtype=np.float64).reshape(-1)
    out = [float(x) for x in arr[:3]]
    while len(out) < 3:
        out.append(0.0)
    return out


@dataclass
class EpisodeLogger:
    root_dir: Path
    rate_hz: float = 20.0

    def __post_init__(self) -> None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = self.root_dir / f"episode_{stamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.steps_path = self.run_dir / "steps.jsonl"
        self.meta_path = self.run_dir / "meta.json"
        self._step_f = self.steps_path.open("w", encoding="utf-8")
        self._last_log_wall = -1e9
        self._step_count = 0
        self._closed = False

    def write_meta(self, meta: dict[str, Any]) -> None:
        self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def should_log(self, wall_time: float) -> bool:
        period = 1.0 / max(1e-6, self.rate_hz)
        return (wall_time - self._last_log_wall) >= period

    def log_step(self, wall_time: float, record: dict[str, Any]) -> None:
        if self._closed:
            return
        self._last_log_wall = wall_time
        payload = {"step_index": self._step_count, "wall_time_s": float(wall_time), **record}
        self._step_f.write(json.dumps(payload) + "\n")
        self._step_count += 1

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._step_f.flush()
        finally:
            self._step_f.close()


def build_step_record(
    *,
    sim_time: float,
    torso_pos: Any,
    torso_yaw: float,
    torso_height: float,
    cmd_vx: float,
    cmd_vy: float,
    cmd_yaw: float,
    chase_control_yaw: float,
    chase_eye: Any | None,
    chase_lookat: Any | None,
    fpv_eye: Any | None,
    fpv_lookat: Any | None,
    show_fpv: bool,
    hands_loaded: bool,
    policy_step_count: int,
    backend: str = "MJLAB",
    assist_scale: float | None = None,
    god_mode: bool | None = None,
    reset_count: int | None = None,
    fall_count: int | None = None,
    in_reset_freeze: bool | None = None,
    reset_reason: str | None = None,
    goal: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record = {
        "sim_time_s": float(sim_time),
        "torso_pos": _vec3(torso_pos),
        "torso_yaw": float(torso_yaw),
        "torso_height": float(torso_height),
        "cmd": {
            "vx": float(cmd_vx),
            "vy": float(cmd_vy),
            "yaw_rate": float(cmd_yaw),
        },
        "camera": {
            "chase_control_yaw": float(chase_control_yaw),
            "chase_eye": _vec3(chase_eye) if chase_eye is not None else None,
            "chase_lookat": _vec3(chase_lookat) if chase_lookat is not None else None,
            "fpv_eye": _vec3(fpv_eye) if fpv_eye is not None else None,
            "fpv_lookat": _vec3(fpv_lookat) if fpv_lookat is not None else None,
            "fpv_enabled": bool(show_fpv),
        },
        "policy": {
            "active": True,
            "policy_step_count": int(policy_step_count),
            "backend": str(backend),
        },
        "hands_loaded": bool(hands_loaded),
        "fallen": bool(float(torso_height) < 0.45),
    }
    debug: dict[str, Any] = {}
    if assist_scale is not None:
        debug["assist_scale"] = float(assist_scale)
    if god_mode is not None:
        debug["god_mode"] = bool(god_mode)
    if reset_count is not None:
        debug["reset_count"] = int(reset_count)
    if fall_count is not None:
        debug["fall_count"] = int(fall_count)
    if in_reset_freeze is not None:
        debug["in_reset_freeze"] = bool(in_reset_freeze)
    if reset_reason:
        debug["last_reset_reason"] = str(reset_reason)
    if debug:
        record["debug"] = debug
    if goal is not None:
        record["goal"] = goal
    return record
