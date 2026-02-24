from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import yaml

from .util import clamp


# Unitree G1 body motors in Unitree motor-index order (0..28).
G1_BODY_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


@dataclass
class PolicyControlCommand:
    vx: float
    vy: float
    yaw_rate: float


class UnitreeG1VelocityPolicy:
    """Python runtime for Unitree RL-Lab G1 velocity ONNX policy."""

    def __init__(self, policy_dir: Path) -> None:
        self.policy_dir = policy_dir
        self.deploy_cfg_path = policy_dir / "params" / "deploy.yaml"
        self.policy_path = policy_dir / "exported" / "policy.onnx"

        if not self.deploy_cfg_path.exists():
            raise FileNotFoundError(f"Missing deploy config: {self.deploy_cfg_path}")
        if not self.policy_path.exists():
            raise FileNotFoundError(f"Missing policy file: {self.policy_path}")

        with self.deploy_cfg_path.open("r", encoding="utf-8") as f:
            self.cfg: dict[str, Any] = yaml.safe_load(f)

        self.joint_ids_map = [int(v) for v in self.cfg["joint_ids_map"]]
        self.step_dt = float(self.cfg["step_dt"])
        self.kp = np.asarray(self.cfg["stiffness"], dtype=np.float64)
        self.kd = np.asarray(self.cfg["damping"], dtype=np.float64)
        self.default_joint_pos = np.asarray(self.cfg["default_joint_pos"], dtype=np.float64)
        self.action_scale = np.asarray(self.cfg["actions"]["JointPositionAction"]["scale"], dtype=np.float64)
        self.action_offset = np.asarray(self.cfg["actions"]["JointPositionAction"]["offset"], dtype=np.float64)

        # Unitree deploy defaults to non-gym history order:
        # for each term: concat full history; then next term.
        self.term_order = list(self.cfg["observations"].keys())
        self.term_history = {
            k: int(v.get("history_length", 1))
            for k, v in self.cfg["observations"].items()
        }
        self.term_scales = {
            k: np.asarray(v.get("scale", 1.0), dtype=np.float32)
            for k, v in self.cfg["observations"].items()
        }
        self.term_clips = {k: v.get("clip", None) for k, v in self.cfg["observations"].items()}
        self.term_buffers: dict[str, deque[np.ndarray]] = {}

        self.command_ranges = self.cfg["commands"]["base_velocity"]["ranges"]

        providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(self.policy_path.as_posix(), providers=providers)
        input_meta = self.session.get_inputs()[0]
        output_meta = self.session.get_outputs()[0]
        self.input_name = input_meta.name
        self.output_name = output_meta.name
        self.input_shape = tuple(input_meta.shape)
        self.output_shape = tuple(output_meta.shape)
        self.input_dim = int(np.prod(input_meta.shape[1:]))
        self.inference_count = 0

        self.last_action_raw = np.zeros(29, dtype=np.float32)
        self.last_action_processed = self.action_offset.astype(np.float32).copy()
        self.elapsed_since_action = 1e9
        self.enabled = True

        self._reset_buffers(
            base_ang_vel=np.zeros(3, dtype=np.float32),
            projected_gravity=np.array([0.0, 0.0, -1.0], dtype=np.float32),
            velocity_commands=np.zeros(3, dtype=np.float32),
            joint_pos_rel=np.zeros(29, dtype=np.float32),
            joint_vel_rel=np.zeros(29, dtype=np.float32),
            last_action=np.zeros(29, dtype=np.float32),
        )

    def _reset_buffers(self, **term_values: np.ndarray) -> None:
        self.term_buffers.clear()
        for name in self.term_order:
            val = self._process_term(name, term_values[name])
            hist = self.term_history[name]
            dq: deque[np.ndarray] = deque(maxlen=hist)
            for _ in range(hist):
                dq.append(val.copy())
            self.term_buffers[name] = dq

    def _process_term(self, name: str, value: np.ndarray) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float32)
        scale = self.term_scales.get(name)
        if scale is not None:
            arr = arr * scale
        clip_cfg = self.term_clips.get(name)
        if clip_cfg is not None:
            if isinstance(clip_cfg, (int, float)):
                c = float(clip_cfg)
                arr = np.clip(arr, -c, c)
            elif isinstance(clip_cfg, (list, tuple)) and len(clip_cfg) == 2:
                arr = np.clip(arr, float(clip_cfg[0]), float(clip_cfg[1]))
        return arr.astype(np.float32, copy=False)

    def reset(self, joint_pos_motors: np.ndarray, joint_vel_motors: np.ndarray, projected_gravity: np.ndarray) -> None:
        q_rel = np.zeros(29, dtype=np.float32)
        dq_rel = np.zeros(29, dtype=np.float32)
        for i, motor_idx in enumerate(self.joint_ids_map):
            q_rel[i] = float(joint_pos_motors[motor_idx] - self.default_joint_pos[i])
            dq_rel[i] = float(joint_vel_motors[motor_idx])

        self.last_action_raw[:] = 0.0
        self.last_action_processed[:] = self.action_offset.astype(np.float32)
        self.elapsed_since_action = 1e9

        self._reset_buffers(
            base_ang_vel=np.zeros(3, dtype=np.float32),
            projected_gravity=np.asarray(projected_gravity, dtype=np.float32),
            velocity_commands=np.zeros(3, dtype=np.float32),
            joint_pos_rel=q_rel,
            joint_vel_rel=dq_rel,
            last_action=self.last_action_raw.copy(),
        )

    def _clamp_velocity_command(self, cmd: PolicyControlCommand) -> np.ndarray:
        x_rng = self.command_ranges["lin_vel_x"]
        y_rng = self.command_ranges["lin_vel_y"]
        z_rng = self.command_ranges["ang_vel_z"]
        return np.array(
            [
                clamp(cmd.vx, float(x_rng[0]), float(x_rng[1])),
                clamp(cmd.vy, float(y_rng[0]), float(y_rng[1])),
                clamp(cmd.yaw_rate, float(z_rng[0]), float(z_rng[1])),
            ],
            dtype=np.float32,
        )

    def _push_term(self, name: str, value: np.ndarray) -> None:
        self.term_buffers[name].append(self._process_term(name, value))

    def _build_obs_vector(self) -> np.ndarray:
        obs: list[np.ndarray] = []
        for name in self.term_order:
            # Unitree deploy stacks per-term histories newest-to-oldest.
            for chunk in reversed(self.term_buffers[name]):
                obs.append(chunk)
        vec = np.concatenate(obs, dtype=np.float32)
        if vec.size != self.input_dim:
            raise RuntimeError(f"Policy input size mismatch: got {vec.size}, expected {self.input_dim}")
        return vec

    def update(
        self,
        dt: float,
        base_ang_vel_b: np.ndarray,
        projected_gravity_b: np.ndarray,
        command: PolicyControlCommand,
        joint_pos_motors: np.ndarray,
        joint_vel_motors: np.ndarray,
    ) -> np.ndarray:
        if not self.enabled:
            return self.last_action_processed.copy()

        q_rel = np.zeros(29, dtype=np.float32)
        dq_rel = np.zeros(29, dtype=np.float32)
        for i, motor_idx in enumerate(self.joint_ids_map):
            q_rel[i] = float(joint_pos_motors[motor_idx] - self.default_joint_pos[i])
            dq_rel[i] = float(joint_vel_motors[motor_idx])

        vel_cmd = self._clamp_velocity_command(command)

        self._push_term("base_ang_vel", np.asarray(base_ang_vel_b, dtype=np.float32))
        self._push_term("projected_gravity", np.asarray(projected_gravity_b, dtype=np.float32))
        self._push_term("velocity_commands", vel_cmd)
        self._push_term("joint_pos_rel", q_rel)
        self._push_term("joint_vel_rel", dq_rel)
        self._push_term("last_action", self.last_action_raw.copy())

        self.elapsed_since_action += dt
        if self.elapsed_since_action + 1e-9 >= self.step_dt:
            obs = self._build_obs_vector().reshape(1, -1).astype(np.float32)
            raw = self.session.run([self.output_name], {self.input_name: obs})[0]
            raw = np.asarray(raw, dtype=np.float32).reshape(-1)
            if raw.size != 29:
                raise RuntimeError(f"Unexpected policy output size: {raw.size}")
            self.last_action_raw = raw.copy()
            self.last_action_processed = raw * self.action_scale.astype(np.float32) + self.action_offset.astype(np.float32)
            self.elapsed_since_action = 0.0
            self.inference_count += 1

        return self.last_action_processed.copy()
