from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import mujoco
import numpy as np

from .policy import G1_BODY_JOINT_NAMES, PolicyControlCommand, UnitreeG1VelocityPolicy
from .util import ControlCommand, body_roll_pitch_from_xmat, body_yaw_from_xmat, clamp, exp_smooth_vec, wrap_to_pi


LEFT_HAND_CLOSE = np.array([0.0, 0.3, 1.0, -0.7, -1.0, -0.7, -1.0], dtype=np.float64)
RIGHT_HAND_CLOSE = np.array([0.0, -0.3, -1.0, 0.8, 1.0, 0.8, 1.0], dtype=np.float64)
HAND_OPEN = np.zeros(7, dtype=np.float64)

LEFT_HAND_JOINTS = [
    "left_hand_thumb_0_joint",
    "left_hand_thumb_1_joint",
    "left_hand_thumb_2_joint",
    "left_hand_middle_0_joint",
    "left_hand_middle_1_joint",
    "left_hand_index_0_joint",
    "left_hand_index_1_joint",
]

RIGHT_HAND_JOINTS = [
    "right_hand_thumb_0_joint",
    "right_hand_thumb_1_joint",
    "right_hand_thumb_2_joint",
    "right_hand_middle_0_joint",
    "right_hand_middle_1_joint",
    "right_hand_index_0_joint",
    "right_hand_index_1_joint",
]
LEFT_HAND_IDX = {name: i for i, name in enumerate(LEFT_HAND_JOINTS)}
RIGHT_HAND_IDX = {name: i for i, name in enumerate(RIGHT_HAND_JOINTS)}


@dataclass
class ActuatorInfo:
    actuator_id: int
    actuator_name: str
    joint_name: str
    qpos_adr: int
    qvel_adr: int
    ctrl_min: float
    ctrl_max: float


class GameController:
    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        torso_body_id: int,
        root_body_id: int | None = None,
        policy_dir: Path | None = None,
        assist_scale: float = 0.35,
        auto_reset: bool = True,
        reset_freeze_s: float = 0.5,
    ) -> None:
        self.model = model
        self.data = data
        self.torso_body_id = torso_body_id
        self.root_body_id = torso_body_id if root_body_id is None else root_body_id

        self.mode_notice = "Policy ACTIVE: Unitree RL Mjlab G1 velocity ONNX"

        self.nominal_torso_z = float(data.xpos[torso_body_id][2])
        self.nominal_root_z = float(data.xpos[self.root_body_id][2])
        self.total_mass = float(np.sum(model.body_mass))
        self.prev_torso_pos: np.ndarray | None = None
        self.current_torso_vel = np.zeros(3, dtype=np.float64)

        self.command = ControlCommand()
        self.command_smooth = np.zeros(3, dtype=np.float64)  # vx, vy, yaw_rate
        self.world_cmd = np.zeros(3, dtype=np.float64)

        self._actuators: list[ActuatorInfo] = []
        self._joint_to_actuator: dict[str, int] = {}
        self._stand_targets: dict[str, float] = {}
        self._gait_offsets: dict[str, float] = {}
        self._build_actuator_index()
        self._seed_neutral_pose()
        self._body_actuator_infos = self._build_body_actuator_infos()
        self._body_actuators_are_position = all(
            info.actuator_name.startswith("pos_") for info in self._body_actuator_infos
        ) and len(self._body_actuator_infos) >= 24
        self._imu_gyro_adr, self._imu_gyro_dim = self._find_sensor_block("imu_gyro")
        self._imu_quat_adr, self._imu_quat_dim = self._find_sensor_block("imu_quat")

        self.hands_loaded = all(name in self._joint_to_actuator for name in LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS)
        self.hand_goal = 0.0
        self.hand_blend = 0.0
        self.gait_phase = 0.0
        self.gait_blend = 0.0
        self.policy_step_count = 0
        self.command_frame_yaw = 0.0
        self.god_mode = False
        self.assist_scale = float(assist_scale)
        self.auto_reset = bool(auto_reset)
        self.reset_freeze_s = float(reset_freeze_s)
        self.reset_freeze_remaining = 0.0
        self.fall_count = 0
        self.reset_count = 0
        self.last_reset_reason = ""
        self.invalid_policy_frames = 0
        self._orientation_fall_frames = 0

        self.policy: UnitreeG1VelocityPolicy | None = None
        if policy_dir is None:
            raise RuntimeError("Policy-only control requires a valid Unitree policy directory.")
        self.policy = UnitreeG1VelocityPolicy(policy_dir)

        # Gains for root-level force/torque assist.
        self.vel_k = 320.0
        self.vel_d = 120.0
        self.height_k = 330.0
        self.height_d = 110.0
        self.roll_k = 260.0
        self.roll_d = 38.0
        self.pitch_k = 260.0
        self.pitch_d = 38.0
        self.yaw_k = 130.0
        self.max_force = 1100.0
        self.max_torque = 420.0
        self.gravity_comp_scale = 0.95

    @property
    def mode_label(self) -> str:
        return "MJLAB"

    def toggle_mode(self) -> None:
        raise RuntimeError("Mode toggle is disabled. This app is policy-only.")

    @property
    def policy_active(self) -> bool:
        return self.policy is not None

    @property
    def effective_assist_scale(self) -> float:
        return 1.0 if self.god_mode else self.assist_scale

    @property
    def in_reset_freeze(self) -> bool:
        return self.reset_freeze_remaining > 1e-6

    @property
    def torso_height(self) -> float:
        return float(self.data.xpos[self.torso_body_id][2])

    def set_hands_open(self) -> None:
        self.hand_goal = 0.0

    def set_hands_close(self) -> None:
        self.hand_goal = 1.0

    def toggle_god_mode(self) -> bool:
        self.god_mode = not self.god_mode
        self.mode_notice = f"MJLAB policy backend: god_mode={'on' if self.god_mode else 'off'}"
        return self.god_mode

    def request_reset(self, reason: str = "manual") -> None:
        self._reset_to_standing(reason)

    def set_command(self, command: ControlCommand, chase_yaw: float) -> None:
        self.command = command
        c = math.cos(chase_yaw)
        s = math.sin(chase_yaw)
        vx = command.vx
        vy = command.vy
        self.world_cmd[0] = c * vx - s * vy
        self.world_cmd[1] = s * vx + c * vy
        self.world_cmd[2] = command.yaw_rate

    def initialize_standing_pose(self, root_z: float = 0.80) -> None:
        if self.policy is not None:
            motor_target = np.zeros(29, dtype=np.float64)
            for i, motor_idx in enumerate(self.policy.joint_ids_map):
                if 0 <= motor_idx < 29:
                    motor_target[motor_idx] = float(self.policy.default_joint_pos[i])
            for motor_idx, info in enumerate(self._body_actuator_infos):
                self._stand_targets[info.joint_name] = float(motor_target[motor_idx])

        # Initialize joint positions to a stable crouched pose before starting loop.
        for joint_name, q_des in self._stand_targets.items():
            actuator_id = self._joint_to_actuator.get(joint_name)
            if actuator_id is None:
                continue
            joint_id = int(self.model.actuator_trnid[actuator_id, 0])
            if joint_id < 0:
                continue
            qpos_adr = int(self.model.jnt_qposadr[joint_id])
            self.data.qpos[qpos_adr] = q_des
            dof_adr = int(self.model.jnt_dofadr[joint_id])
            self.data.qvel[dof_adr] = 0.0

        # Set floating base to upright at controlled height.
        if self.model.nq >= 7:
            self.data.qpos[0:3] = np.array([0.0, 0.0, root_z], dtype=np.float64)
            self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            self.data.qvel[0:6] = 0.0

        mujoco.mj_forward(self.model, self.data)
        self.nominal_torso_z = float(self.data.xpos[self.torso_body_id][2])
        self.nominal_root_z = float(self.data.xpos[self.root_body_id][2])
        self.prev_torso_pos = None
        self.current_torso_vel[:] = 0.0
        if self.policy is not None:
            motor_q = self._get_body_joint_positions_motor_order()
            motor_dq = self._get_body_joint_velocities_motor_order()
            proj_gravity = self._projected_gravity_body()
            self.policy.reset(motor_q, motor_dq, proj_gravity)
        self.command_frame_yaw = body_yaw_from_xmat(self.data.xmat[self.root_body_id])
        self._orientation_fall_frames = 0

    def step(self, dt: float) -> None:
        self.data.ctrl[:] = 0.0
        self.data.xfrc_applied[:, :] = 0.0

        torso_pos = self.data.xpos[self.torso_body_id].copy()
        if self.prev_torso_pos is None:
            self.current_torso_vel[:] = 0.0
        else:
            self.current_torso_vel[:] = (torso_pos - self.prev_torso_pos) / max(dt, 1e-6)
        self.prev_torso_pos = torso_pos

        smooth_alpha = 1.0 - math.exp(-dt * 8.0)
        cmd_target = np.array([self.world_cmd[0], self.world_cmd[1], self.world_cmd[2]], dtype=np.float64)
        self.command_smooth = exp_smooth_vec(self.command_smooth, cmd_target, smooth_alpha)

        if self.reset_freeze_remaining > 0.0:
            self.reset_freeze_remaining = max(0.0, self.reset_freeze_remaining - dt)
            self.command_smooth[:] = 0.0
            self.world_cmd[:] = 0.0
            if self.effective_assist_scale > 0.0:
                self._apply_root_assist(dt, torso_pos, scale=self.effective_assist_scale)
            self._apply_hand_pd_only(dt)
            return

        if self.policy is None:
            raise RuntimeError("Policy-only controller has no policy loaded.")
        self._apply_mode_b_policy(dt)
        self._apply_hand_pd_only(dt)

    def _build_body_actuator_infos(self) -> list[ActuatorInfo]:
        infos: list[ActuatorInfo] = []
        for joint_name in G1_BODY_JOINT_NAMES:
            actuator_id = self._joint_to_actuator.get(joint_name)
            if actuator_id is None:
                continue
            infos.append(self._actuators[actuator_id])
        return infos

    def _find_sensor_block(self, sensor_name: str) -> tuple[int, int]:
        candidates = [sensor_name]
        if sensor_name == "imu_gyro":
            candidates.append("imu_ang_vel")
        elif sensor_name == "imu_quat":
            candidates.extend(["imu_quat", "imu_orientation"])
        for name in candidates:
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
            if sid >= 0:
                adr = int(self.model.sensor_adr[sid])
                dim = int(self.model.sensor_dim[sid])
                return adr, dim
        return -1, 0

    def _get_body_joint_positions_motor_order(self) -> np.ndarray:
        out = np.zeros(29, dtype=np.float64)
        for i, info in enumerate(self._body_actuator_infos):
            out[i] = float(self.data.qpos[info.qpos_adr])
        return out

    def _get_body_joint_velocities_motor_order(self) -> np.ndarray:
        out = np.zeros(29, dtype=np.float64)
        for i, info in enumerate(self._body_actuator_infos):
            out[i] = float(self.data.qvel[info.qvel_adr])
        return out

    def _projected_gravity_body(self) -> np.ndarray:
        gravity_w = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        if self._imu_quat_adr >= 0 and self._imu_quat_dim >= 4:
            quat = np.asarray(self.data.sensordata[self._imu_quat_adr : self._imu_quat_adr + 4], dtype=np.float64)
            # quat is [w, x, y, z], world-from-body.
            w, x, y, z = quat
            rot_wb = np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                ],
                dtype=np.float64,
            )
            return rot_wb.T @ gravity_w

        rot_wb = np.asarray(self.data.xmat[self.root_body_id], dtype=np.float64).reshape(3, 3)
        return rot_wb.T @ gravity_w

    def _base_ang_vel_body(self) -> np.ndarray:
        if self._imu_gyro_adr >= 0 and self._imu_gyro_dim >= 3:
            return np.asarray(self.data.sensordata[self._imu_gyro_adr : self._imu_gyro_adr + 3], dtype=np.float64)
        rot_wb = np.asarray(self.data.xmat[self.root_body_id], dtype=np.float64).reshape(3, 3)
        ang_vel_w = np.asarray(self.data.cvel[self.root_body_id][:3], dtype=np.float64)
        return rot_wb.T @ ang_vel_w

    def _apply_mode_b_policy(self, dt: float) -> None:
        assert self.policy is not None
        motor_q = self._get_body_joint_positions_motor_order()
        motor_dq = self._get_body_joint_velocities_motor_order()
        base_ang_vel_b = self._base_ang_vel_body()
        projected_gravity_b = self._projected_gravity_body()

        # Convert camera-relative/game world command into robot body-frame velocity command.
        # Use the free-root/pelvis yaw as command frame. Torso/upper-body motion can make
        # camera-relative controls feel inconsistent or briefly reversed.
        root_yaw = body_yaw_from_xmat(self.data.xmat[self.root_body_id])
        yaw_alpha = 1.0 - math.exp(-dt * 12.0)
        self.command_frame_yaw = wrap_to_pi(
            self.command_frame_yaw + yaw_alpha * wrap_to_pi(root_yaw - self.command_frame_yaw)
        )
        c_yaw = math.cos(self.command_frame_yaw)
        s_yaw = math.sin(self.command_frame_yaw)
        vx_world = float(self.command_smooth[0])
        vy_world = float(self.command_smooth[1])
        vx_body = c_yaw * vx_world + s_yaw * vy_world
        vy_body = -s_yaw * vx_world + c_yaw * vy_world

        # Unitree velocity policy command ranges are asymmetric for forward/backward.
        cmd = PolicyControlCommand(
            vx=vx_body,
            vy=vy_body,
            yaw_rate=float(self.command_smooth[2]),
        )
        q_des_policy_order = self.policy.update(
            dt=dt,
            base_ang_vel_b=base_ang_vel_b,
            projected_gravity_b=projected_gravity_b,
            command=cmd,
            joint_pos_motors=motor_q,
            joint_vel_motors=motor_dq,
        )
        if q_des_policy_order.shape != (29,):
            raise RuntimeError(f"Policy output shape mismatch: {q_des_policy_order.shape}, expected (29,)")
        if not np.all(np.isfinite(q_des_policy_order)):
            raise RuntimeError("Policy output contains NaN/Inf.")
        self.policy_step_count = int(self.policy.inference_count)

        motor_target = np.zeros(29, dtype=np.float64)
        for i, motor_idx in enumerate(self.policy.joint_ids_map):
            if 0 <= motor_idx < motor_target.size:
                motor_target[motor_idx] = float(q_des_policy_order[i])

        if self._body_actuators_are_position:
            for motor_idx, info in enumerate(self._body_actuator_infos):
                q_des = clamp(float(motor_target[motor_idx]), info.ctrl_min, info.ctrl_max)
                self.data.ctrl[info.actuator_id] = q_des
        else:
            for motor_idx, info in enumerate(self._body_actuator_infos):
                q = float(self.data.qpos[info.qpos_adr])
                dq = float(self.data.qvel[info.qvel_adr])
                kp = float(self.policy.kp[motor_idx])
                kd = float(self.policy.kd[motor_idx])
                if "ankle_" in info.joint_name:
                    kp *= 2.5
                    kd *= 2.5
                tau = kp * (motor_target[motor_idx] - q) - kd * dq
                self.data.ctrl[info.actuator_id] = clamp(tau, info.ctrl_min, info.ctrl_max)

        if self.effective_assist_scale > 0.0:
            torso_pos = self.data.xpos[self.torso_body_id].copy()
            self._apply_root_assist(dt, torso_pos, scale=self.effective_assist_scale)

    def _build_actuator_index(self) -> None:
        for actuator_id in range(self.model.nu):
            joint_id = int(self.model.actuator_trnid[actuator_id, 0])
            if joint_id < 0:
                continue
            joint_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
            actuator_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id)
            if joint_name is None or actuator_name is None:
                continue

            qpos_adr = int(self.model.jnt_qposadr[joint_id])
            qvel_adr = int(self.model.jnt_dofadr[joint_id])
            ctrl_min, ctrl_max = self.model.actuator_ctrlrange[actuator_id]

            self._actuators.append(
                ActuatorInfo(
                    actuator_id=actuator_id,
                    actuator_name=actuator_name,
                    joint_name=joint_name,
                    qpos_adr=qpos_adr,
                    qvel_adr=qvel_adr,
                    ctrl_min=float(ctrl_min),
                    ctrl_max=float(ctrl_max),
                )
            )
            self._joint_to_actuator[joint_name] = actuator_id
            self._stand_targets[joint_name] = float(self.data.qpos[qpos_adr])
            self._gait_offsets[joint_name] = 0.0

    def _seed_neutral_pose(self) -> None:
        neutral_overrides = {
            # Mild crouch for stable locomotion.
            "left_hip_pitch_joint": -0.16,
            "right_hip_pitch_joint": -0.16,
            "left_knee_joint": 0.38,
            "right_knee_joint": 0.38,
            "left_ankle_pitch_joint": -0.20,
            "right_ankle_pitch_joint": -0.20,
            # Keep torso centered.
            "waist_pitch_joint": 0.03,
            "waist_roll_joint": 0.0,
            # Arms tucked to reduce interference.
            "left_shoulder_pitch_joint": 0.22,
            "right_shoulder_pitch_joint": 0.22,
            "left_elbow_joint": 0.48,
            "right_elbow_joint": 0.48,
        }
        for joint_name, q in neutral_overrides.items():
            if joint_name in self._stand_targets:
                self._stand_targets[joint_name] = q

    def _apply_root_assist(self, dt: float, torso_pos: np.ndarray, scale: float = 1.0) -> None:
        vel_xy = self.current_torso_vel[:2]
        desired_xy = self.command_smooth[:2]
        vel_error = desired_xy - vel_xy
        force_xy = self.vel_k * vel_error - self.vel_d * vel_xy
        force_xy = np.clip(force_xy, -self.max_force, self.max_force)

        root_pos = self.data.xpos[self.root_body_id].copy()
        root_cvel = np.asarray(self.data.cvel[self.root_body_id], dtype=np.float64)
        root_linvel = root_cvel[3:6]
        z_error = self.nominal_root_z - root_pos[2]
        force_z = (
            self.gravity_comp_scale * self.total_mass * 9.81
            + self.height_k * z_error
            - self.height_d * root_linvel[2]
        )
        force_z = clamp(force_z, 0.0, self.max_force)

        roll, pitch = body_roll_pitch_from_xmat(self.data.xmat[self.torso_body_id])
        angular_vel = np.asarray(self.data.cvel[self.torso_body_id][:3], dtype=np.float64)
        torque_x = -self.roll_k * roll - self.roll_d * angular_vel[0]
        torque_y = -self.pitch_k * pitch - self.pitch_d * angular_vel[1]
        yaw_rate_error = self.command_smooth[2] - root_cvel[2]
        torque_z = self.yaw_k * yaw_rate_error

        self.data.xfrc_applied[self.root_body_id, 0:3] = scale * np.array([force_xy[0], force_xy[1], force_z])
        self.data.xfrc_applied[self.root_body_id, 3:6] = scale * np.clip(
            np.array([torque_x, torque_y, torque_z]), -self.max_torque, self.max_torque
        )

    def post_physics_step(self, dt: float) -> None:
        del dt
        fallen, reason = self._detect_fall()
        if fallen and self.auto_reset:
            self._reset_to_standing(reason)

    def _detect_fall(self) -> tuple[bool, str]:
        torso_z = self.torso_height
        if torso_z < 0.36:
            return True, f"torso_height<{torso_z:.3f}"
        # Use the free-root body for fall orientation checks. The torso can pitch/roll
        # aggressively during locomotion without representing a true body collapse.
        roll, pitch = body_roll_pitch_from_xmat(self.data.xmat[self.root_body_id])
        limit = math.radians(85.0)
        if abs(roll) > limit or abs(pitch) > limit:
            self._orientation_fall_frames += 1
        else:
            self._orientation_fall_frames = 0
        if self._orientation_fall_frames >= 10 and torso_z < max(0.52, self.nominal_torso_z - 0.10):
            if abs(roll) > abs(pitch):
                return True, f"roll>{math.degrees(abs(roll)):.1f}deg"
            return True, f"pitch>{math.degrees(abs(pitch)):.1f}deg"
        return False, ""

    def _reset_to_standing(self, reason: str) -> None:
        self.fall_count += 1 if reason != "manual" else 0
        self.reset_count += 1
        self.last_reset_reason = reason
        self.mode_notice = f"MJLAB policy backend: reset ({reason})"
        self.command = ControlCommand()
        self.world_cmd[:] = 0.0
        self.command_smooth[:] = 0.0
        self.initialize_standing_pose(root_z=0.80)
        self.reset_freeze_remaining = max(0.0, self.reset_freeze_s)

    def _update_gait(self, dt: float) -> None:
        cmd_mag = float(np.linalg.norm(self.command_smooth[:2]))
        cmd_mag_norm = clamp(cmd_mag / 1.8, 0.0, 1.0)

        torso_yaw = body_yaw_from_xmat(self.data.xmat[self.torso_body_id])
        heading = math.atan2(self.command_smooth[1], self.command_smooth[0]) if cmd_mag > 1e-4 else torso_yaw
        heading_err = wrap_to_pi(heading - torso_yaw)

        gait_alpha = 1.0 - math.exp(-dt * 8.0)
        if cmd_mag > 0.08:
            self.gait_blend = (1.0 - gait_alpha) * self.gait_blend + gait_alpha * 1.0
            cadence_hz = 0.8 + 1.2 * cmd_mag_norm
            self.gait_phase = wrap_to_pi(self.gait_phase + dt * cadence_hz * 2.0 * math.pi)
        else:
            self.gait_blend = (1.0 - gait_alpha) * self.gait_blend + gait_alpha * 0.0

        amp = self.gait_blend * cmd_mag_norm
        if amp < 1e-4:
            for joint_name in self._gait_offsets:
                self._gait_offsets[joint_name] = 0.0
            return

        strafe = clamp(self.command.vy / 1.4, -1.0, 1.0)
        yaw_cmd = clamp(self.command.yaw_rate / 1.6, -1.0, 1.0)

        hip_amp = 0.40 * amp
        knee_amp = 0.90 * amp
        ankle_amp = 0.50 * amp
        hip_roll_amp = 0.14 * amp
        ankle_roll_amp = 0.12 * amp
        yaw_amp = 0.12 * amp

        for side, phase in (("left", self.gait_phase), ("right", self.gait_phase + math.pi)):
            s = math.sin(phase)
            swing = max(0.0, s)
            stance = max(0.0, -s)
            lateral_sign = 1.0 if side == "left" else -1.0

            hip_pitch = hip_amp * s
            knee = (0.16 * amp) + knee_amp * swing + 0.08 * stance
            ankle_pitch = -0.7 * hip_pitch - ankle_amp * swing

            hip_roll = lateral_sign * (hip_roll_amp * strafe + 0.06 * amp * math.sin(phase + math.pi / 2.0))
            ankle_roll = -lateral_sign * (ankle_roll_amp * strafe)
            hip_yaw = yaw_amp * (yaw_cmd + 0.4 * heading_err) * lateral_sign

            self._gait_offsets[f"{side}_hip_pitch_joint"] = hip_pitch
            self._gait_offsets[f"{side}_knee_joint"] = knee
            self._gait_offsets[f"{side}_ankle_pitch_joint"] = ankle_pitch
            self._gait_offsets[f"{side}_hip_roll_joint"] = hip_roll
            self._gait_offsets[f"{side}_ankle_roll_joint"] = ankle_roll
            self._gait_offsets[f"{side}_hip_yaw_joint"] = hip_yaw

            # Arm counter-swing helps visual readability.
            self._gait_offsets[f"{side}_shoulder_pitch_joint"] = -0.6 * hip_pitch
            self._gait_offsets[f"{side}_elbow_joint"] = 0.10 * amp * (1.0 - swing)

        self._gait_offsets["waist_roll_joint"] = clamp(-0.08 * strafe, -0.12, 0.12)
        self._gait_offsets["waist_pitch_joint"] = clamp(0.05 * cmd_mag_norm, -0.1, 0.1)
        self._gait_offsets["waist_yaw_joint"] = clamp(0.08 * yaw_cmd + 0.06 * heading_err, -0.2, 0.2)

    def _desired_joint(self, joint_name: str) -> float:
        q = self._stand_targets.get(joint_name, 0.0) + self._gait_offsets.get(joint_name, 0.0)
        lean_pitch = clamp(self.command_smooth[0] * 0.08, -0.16, 0.16)
        lean_roll = clamp(self.command_smooth[1] * 0.06, -0.10, 0.10)

        if joint_name in ("left_hip_pitch_joint", "right_hip_pitch_joint"):
            q += lean_pitch
        elif joint_name in ("left_ankle_pitch_joint", "right_ankle_pitch_joint"):
            q -= 0.6 * lean_pitch
        elif joint_name == "left_hip_roll_joint":
            q -= lean_roll
        elif joint_name == "right_hip_roll_joint":
            q -= lean_roll
        elif joint_name == "left_ankle_roll_joint":
            q += 0.5 * lean_roll
        elif joint_name == "right_ankle_roll_joint":
            q += 0.5 * lean_roll

        if self.hands_loaded:
            hand_alpha = self.hand_blend
            if joint_name in LEFT_HAND_JOINTS:
                i = LEFT_HAND_IDX[joint_name]
                q = (1.0 - hand_alpha) * HAND_OPEN[i] + hand_alpha * LEFT_HAND_CLOSE[i]
            elif joint_name in RIGHT_HAND_JOINTS:
                i = RIGHT_HAND_IDX[joint_name]
                q = (1.0 - hand_alpha) * HAND_OPEN[i] + hand_alpha * RIGHT_HAND_CLOSE[i]
        return q

    def _gains_for_joint(self, joint_name: str) -> tuple[float, float]:
        if "hand_" in joint_name:
            return 12.0, 1.2
        if "wrist_" in joint_name:
            return 30.0, 2.5
        if "shoulder" in joint_name or "elbow" in joint_name:
            return 70.0, 5.0
        if "waist_" in joint_name:
            return 170.0, 11.0
        if "hip_" in joint_name or "knee_" in joint_name or "ankle_" in joint_name:
            return 230.0, 18.0
        return 80.0, 6.0

    def _apply_hand_pd_only(self, dt: float) -> None:
        alpha = 1.0 - math.exp(-dt * 9.0)
        self.hand_blend = (1.0 - alpha) * self.hand_blend + alpha * self.hand_goal
        for info in self._actuators:
            if "hand_" not in info.joint_name:
                continue
            q = float(self.data.qpos[info.qpos_adr])
            dq = float(self.data.qvel[info.qvel_adr])
            q_des = self._desired_joint(info.joint_name)
            kp, kd = self._gains_for_joint(info.joint_name)
            tau = kp * (q_des - q) - kd * dq
            self.data.ctrl[info.actuator_id] = clamp(tau, info.ctrl_min, info.ctrl_max)

    def _apply_joint_pd(self, dt: float) -> None:
        alpha = 1.0 - math.exp(-dt * 9.0)
        self.hand_blend = (1.0 - alpha) * self.hand_blend + alpha * self.hand_goal

        for info in self._actuators:
            q = float(self.data.qpos[info.qpos_adr])
            dq = float(self.data.qvel[info.qvel_adr])
            q_des = self._desired_joint(info.joint_name)
            kp, kd = self._gains_for_joint(info.joint_name)
            tau = kp * (q_des - q) - kd * dq
            self.data.ctrl[info.actuator_id] = clamp(tau, info.ctrl_min, info.ctrl_max)
