from __future__ import annotations

import math

import mujoco
import numpy as np

from .input import InputFrame
from .util import (
    body_yaw_from_xmat,
    clamp,
    exp_smooth_vec,
    forward_from_yaw_pitch,
    make_free_camera,
    smooth_angle,
    wrap_to_pi,
    yaw_pitch_from_forward,
)


class ChaseCamera:
    def __init__(self) -> None:
        self.distance = 3.0
        self.height = 1.3
        self.target_up = 0.85
        self.orbit_yaw = 0.0
        self.orbit_pitch = math.radians(18.0)
        self.follow_yaw = 0.0
        self.eye: np.ndarray | None = None
        self.lookat: np.ndarray | None = None
        self.control_yaw = 0.0
        self._autofollow_cooldown = 0.0

    def update(
        self,
        data: mujoco.MjData,
        torso_body_id: int,
        frame: InputFrame,
        dt: float,
        cmd_forward: float = 0.0,
        cmd_strafe: float = 0.0,
        cmd_yaw: float = 0.0,
    ) -> mujoco.MjvCamera:
        if abs(frame.scroll_delta) > 1e-6:
            self.distance = clamp(self.distance - frame.scroll_delta * 0.25, 1.3, 7.0)
        orbit_delta_norm = float(np.linalg.norm(frame.orbit_delta))
        if orbit_delta_norm > 0.0:
            self.orbit_yaw += float(frame.orbit_delta[0]) * 0.005
            self.orbit_pitch = clamp(
                self.orbit_pitch + float(frame.orbit_delta[1]) * 0.004,
                math.radians(-8.0),
                math.radians(55.0),
            )
            self._autofollow_cooldown = 0.8
        elif frame.orbit_active:
            self._autofollow_cooldown = max(self._autofollow_cooldown, 0.25)
        else:
            self._autofollow_cooldown = max(0.0, self._autofollow_cooldown - dt)

        torso_pos = data.xpos[torso_body_id].copy()
        torso_yaw = body_yaw_from_xmat(data.xmat[torso_body_id])
        if self.eye is None:
            self.follow_yaw = torso_yaw

        # GTA-style chase: camera follows robot facing, not movement vector.
        # Backpedal (S) and strafe (A/D) should not rotate the chase yaw.
        desired_follow_yaw = torso_yaw
        if self._autofollow_cooldown <= 0.0 and not frame.orbit_active:
            yaw_alpha = 1.0 - math.exp(-dt * 6.0)
            self.follow_yaw = smooth_angle(self.follow_yaw, desired_follow_yaw, yaw_alpha)
        view_yaw = self.follow_yaw + self.orbit_yaw

        horiz = math.cos(self.orbit_pitch) * self.distance
        vert = math.sin(self.orbit_pitch) * self.distance + self.height

        desired_lookat = torso_pos + np.array([0.0, 0.0, self.target_up], dtype=np.float64)
        desired_eye = desired_lookat - np.array(
            [
                math.cos(view_yaw) * horiz,
                math.sin(view_yaw) * horiz,
                -vert,
            ],
            dtype=np.float64,
        )
        desired_eye[2] = max(desired_eye[2], 0.55)
        desired_lookat[2] = max(desired_lookat[2], 0.45)

        alpha = 1.0 - math.exp(-dt * 8.0)
        self.eye = exp_smooth_vec(self.eye, desired_eye, alpha)
        self.lookat = exp_smooth_vec(self.lookat, desired_lookat, alpha)
        self.eye[2] = max(self.eye[2], 0.55)
        self.lookat[2] = max(self.lookat[2], 0.45)

        view_forward = self.lookat - self.eye
        self.control_yaw = math.atan2(view_forward[1], view_forward[0])
        return make_free_camera(self.eye, self.lookat)


class FPVCamera:
    def __init__(self, torso_body_id: int, head_body_id: int, fpv_camera_id: int = -1) -> None:
        self.torso_body_id = torso_body_id
        self.head_body_id = head_body_id
        self.fpv_camera_id = fpv_camera_id
        self.filtered_yaw = 0.0
        self.filtered_pitch = 0.0
        self.initialized = False
        self.eye: np.ndarray | None = None
        self.lookat: np.ndarray | None = None
        self._last_eye: np.ndarray | None = None

    def update(self, data: mujoco.MjData, dt: float) -> mujoco.MjvCamera:
        torso_mat = np.asarray(data.xmat[self.torso_body_id], dtype=np.float64).reshape(3, 3)
        torso_yaw = body_yaw_from_xmat(data.xmat[self.torso_body_id])
        anchor_mat = np.asarray(data.xmat[self.head_body_id], dtype=np.float64).reshape(3, 3)
        anchor_pos = data.xpos[self.head_body_id].copy()

        if self.fpv_camera_id >= 0:
            # True FPV path: render the fixed camera exactly as mounted in the MJCF.
            eye = data.cam_xpos[self.fpv_camera_id].copy()
            cam_mat = np.asarray(data.cam_xmat[self.fpv_camera_id], dtype=np.float64).reshape(3, 3)
            forward = -cam_mat[:, 2]
            lookat = eye + forward * 2.8
            self._last_eye = eye.copy()
            self.eye = eye.copy()
            self.lookat = lookat.copy()
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            cam.fixedcamid = int(self.fpv_camera_id)
            cam.trackbodyid = -1
            return cam
        else:
            # Head fallback mount; if there is no head body, head_body_id==torso_body_id.
            local_off = np.array([0.18, 0.0, 0.18], dtype=np.float64) if self.head_body_id == self.torso_body_id else np.array([0.07, 0.0, 0.10], dtype=np.float64)
            eye = anchor_pos + anchor_mat @ local_off

        # Fallback FPV (no MJCF camera): roll-free heading from torso frame (stable),
        # pitch from torso/head tilt only.
        torso_forward = torso_mat[:, 0]
        _yaw_torso, pitch_torso = yaw_pitch_from_forward(torso_forward)
        head_forward = anchor_mat[:, 0]
        _yaw_head, pitch_head = yaw_pitch_from_forward(head_forward)
        yaw_target = torso_yaw
        pitch_target = clamp(0.35 * pitch_torso + 0.20 * pitch_head, math.radians(-12.0), math.radians(16.0))

        # Small forward bias so torso-mounted fallback does not stare at the chest/legs.
        if self.head_body_id == self.torso_body_id:
            eye = eye + torso_mat[:, 0] * 0.05 + torso_mat[:, 2] * 0.02
        eye[2] = max(eye[2], 0.60)

        alpha = 1.0 - math.exp(-dt * 14.0)
        if not self.initialized:
            self.filtered_yaw = yaw_target
            self.filtered_pitch = pitch_target
            self.initialized = True
        else:
            self.filtered_yaw = smooth_angle(self.filtered_yaw, yaw_target, alpha)
            self.filtered_pitch = smooth_angle(self.filtered_pitch, pitch_target, alpha)

        forward = forward_from_yaw_pitch(self.filtered_yaw, self.filtered_pitch)
        lookat = eye + forward * 2.8
        if self._last_eye is not None:
            pos_alpha = 1.0 - math.exp(-dt * 20.0)
            eye = exp_smooth_vec(self._last_eye, eye, pos_alpha)
        self._last_eye = eye.copy()
        self.eye = eye.copy()
        self.lookat = lookat.copy()
        return make_free_camera(eye, lookat)
