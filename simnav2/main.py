from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .cameras import ChaseCamera, FPVCamera
from .control import GameController
from .data_log import EpisodeLogger, build_step_record
from .goal import GoalTracker
from .input import InputFrame, InputManager, ScriptedInputPlayer
from .render import GameWindowRenderer, HUDData
from .util import (
    HEAD_CANDIDATES,
    TORSO_CANDIDATES,
    body_yaw_from_xmat,
    build_scene_xml_with_fpv,
    cleanup_temp_files,
    find_body_id,
    find_camera_id,
)

WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
INSET_WIDTH = 320
INSET_HEIGHT = 180


@dataclass
class SelfTestSummary:
    passed: bool
    reason: str
    samples: int
    resets: int
    falls: int
    path_length_xy: float
    net_disp_xy: float
    min_torso_z: float
    max_torso_z: float
    below_floor_ratio: float
    backward_camera_yaw_drift: float
    goals_reached: int
    goals_timed_out: int


class SelfVerifier:
    def __init__(self) -> None:
        self.samples = 0
        self.positions: list[np.ndarray] = []
        self.torso_z: list[float] = []
        self.reset_counts: list[int] = []
        self.fall_counts: list[int] = []
        self.cmd_mag: list[float] = []
        self.backward_cam_yaws: list[float] = []
        self.goal_reached_final = 0
        self.goal_timeout_final = 0

    def update(
        self,
        torso_pos: np.ndarray,
        controller: GameController,
        frame: InputFrame,
        chase_yaw: float,
        goal_tracker: GoalTracker | None = None,
    ) -> None:
        self.samples += 1
        self.positions.append(np.asarray(torso_pos[:2], dtype=np.float64).copy())
        self.torso_z.append(float(torso_pos[2]))
        self.reset_counts.append(int(controller.reset_count))
        self.fall_counts.append(int(controller.fall_count))
        self.cmd_mag.append(float(np.hypot(frame.command.vx, frame.command.vy) + abs(frame.command.yaw_rate) * 0.5))
        if frame.command.vx < -0.05 and abs(frame.command.vy) < 0.02 and abs(frame.command.yaw_rate) < 0.02:
            self.backward_cam_yaws.append(float(chase_yaw))
        if goal_tracker is not None:
            self.goal_reached_final = int(goal_tracker.stats.goals_reached)
            self.goal_timeout_final = int(goal_tracker.stats.goals_timed_out)

    def summarize(self) -> SelfTestSummary:
        if self.samples == 0:
            return SelfTestSummary(False, "no samples", 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0, 0)
        pts = np.vstack(self.positions)
        diffs = np.diff(pts, axis=0) if len(pts) > 1 else np.zeros((0, 2), dtype=np.float64)
        path_len = float(np.sum(np.linalg.norm(diffs, axis=1))) if diffs.size else 0.0
        net_disp = float(np.linalg.norm(pts[-1] - pts[0])) if len(pts) > 1 else 0.0
        min_z = float(np.min(self.torso_z))
        max_z = float(np.max(self.torso_z))
        below_ratio = float(np.mean(np.asarray(self.torso_z) < 0.32))
        resets = int(self.reset_counts[-1]) if self.reset_counts else 0
        falls = int(self.fall_counts[-1]) if self.fall_counts else 0
        avg_cmd = float(np.mean(self.cmd_mag))
        backward_drift = 0.0
        if len(self.backward_cam_yaws) >= 2:
            yaw0 = self.backward_cam_yaws[0]
            max_d = 0.0
            for y in self.backward_cam_yaws[1:]:
                d = abs(((y - yaw0 + np.pi) % (2.0 * np.pi)) - np.pi)
                max_d = max(max_d, d)
            backward_drift = float(max_d)

        passed = True
        reason = "ok"
        if path_len < 0.8:
            passed = False
            reason = f"insufficient path length ({path_len:.2f}m)"
        elif min_z < 0.22 and below_ratio > 0.15:
            passed = False
            reason = f"too much collapse (min_z={min_z:.3f}, ratio={below_ratio:.2f})"
        elif resets > 12:
            passed = False
            reason = f"too many resets ({resets})"
        elif avg_cmd < 0.05:
            passed = False
            reason = "commands not exercised"
        elif backward_drift > 1.2:
            passed = False
            reason = f"backward camera yaw drift too high ({backward_drift:.2f}rad)"

        return SelfTestSummary(
            passed=passed,
            reason=reason,
            samples=self.samples,
            resets=resets,
            falls=falls,
            path_length_xy=path_len,
            net_disp_xy=net_disp,
            min_torso_z=min_z,
            max_torso_z=max_z,
            below_floor_ratio=below_ratio,
            backward_camera_yaw_drift=backward_drift,
            goals_reached=self.goal_reached_final,
            goals_timed_out=self.goal_timeout_final,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="simnav2: Unitree G1 MuJoCo GTA-style teleop using mjlab G1 velocity policy")
    p.add_argument("--scene", type=str, default="", help="Override scene XML path")
    p.add_argument("--policy-dir", type=str, default="", help="Override mjlab deploy policy directory")
    p.add_argument("--max-seconds", type=float, default=None, help="Auto-exit after N seconds")
    p.add_argument("--headless", action="store_true", help="Run without window")
    p.add_argument("--fullscreen", action="store_true")
    p.add_argument("--log-dir", type=str, default="", help="Optional episode log output directory")
    p.add_argument("--log-rate-hz", type=float, default=20.0)
    p.add_argument("--assist-scale", type=float, default=0.55)
    p.add_argument("--no-auto-reset", action="store_true")
    p.add_argument("--reset-freeze-seconds", type=float, default=0.5)
    p.add_argument("--god-mode", action="store_true", help="Start with full root assist")
    p.add_argument("--self-test", action="store_true", help="Run scripted unattended verification")
    p.add_argument("--self-test-summary", type=str, default="", help="Optional path to write self-test summary JSON")
    p.add_argument("--goal-autopilot", action="store_true", help="Enable goal-tracking autopilot on startup")
    p.add_argument("--goal-self-test", action="store_true", help="Run unattended random-goal tracking verification")
    p.add_argument("--goal-reach-radius", type=float, default=0.45)
    p.add_argument("--goal-timeout-seconds", type=float, default=18.0)
    p.add_argument("--goal-bounds", type=float, nargs=4, metavar=("XMIN", "XMAX", "YMIN", "YMAX"), default=(-5.0, 5.0, -4.0, 4.0))
    p.add_argument("--goal-seed", type=int, default=123)
    return p.parse_args()


def build_model(scene_path: Path) -> tuple[mujoco.MjModel, list[Path], bool]:
    result = build_scene_xml_with_fpv(scene_path, HEAD_CANDIDATES, TORSO_CANDIDATES)
    model = mujoco.MjModel.from_xml_string(result.xml_string)
    model.opt.timestep = 0.002
    return model, result.temp_files, result.fpv_injected


def find_free_root_body_id(model: mujoco.MjModel) -> int:
    for j in range(model.njnt):
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            return int(model.jnt_bodyid[j])
    return 0


def _default_policy_dir(repo_root: Path) -> Path:
    return repo_root / "vendor" / "unitree_rl_mjlab" / "deploy" / "robots" / "g1" / "config" / "policy" / "velocity" / "v0"


def _warmup(controller: GameController, model: mujoco.MjModel, data: mujoco.MjData, steps: int = 500) -> None:
    controller.set_command(InputFrame.empty().command, 0.0)
    for _ in range(steps):
        controller.step(model.opt.timestep)
        mujoco.mj_step(model, data)
        controller.post_physics_step(model.opt.timestep)


def active_command_to_frame(cmd) -> InputFrame:
    return InputFrame(
        command=cmd,
        orbit_delta=np.zeros(2, dtype=np.float64),
        orbit_active=False,
        scroll_delta=0.0,
        toggle_fpv=False,
        hand_open=False,
        hand_close=False,
        toggle_god=False,
        manual_reset=False,
        toggle_goal_autopilot=False,
        next_goal=False,
        quit_requested=False,
    )


def run() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    scene_path = Path(args.scene).resolve() if args.scene else (repo_root / "assets" / "scene.xml")
    if not scene_path.exists():
        print(f"Scene file does not exist: {scene_path}", file=sys.stderr)
        return 2

    policy_dir = Path(args.policy_dir).resolve() if args.policy_dir else _default_policy_dir(repo_root)
    if not policy_dir.exists():
        print(f"Missing mjlab G1 deploy policy directory: {policy_dir}", file=sys.stderr)
        return 2

    if args.goal_self_test:
        args.self_test = True
    headless = bool(args.headless or args.self_test)
    if (args.self_test or args.goal_self_test) and args.max_seconds is None:
        args.max_seconds = 20.0
    if args.goal_self_test and (args.max_seconds is None or args.max_seconds < 24.0):
        args.max_seconds = 28.0

    temp_paths: list[Path] = []
    main_renderer: mujoco.Renderer | None = None
    fpv_renderer: mujoco.Renderer | None = None
    window_renderer: GameWindowRenderer | None = None
    episode_logger: EpisodeLogger | None = None
    verifier: SelfVerifier | None = SelfVerifier() if args.self_test else None

    try:
        model, temp_paths, fpv_injected = build_model(scene_path)
        data = mujoco.MjData(model)
        torso_body_id = find_body_id(model, TORSO_CANDIDATES)
        head_body_id = find_body_id(model, HEAD_CANDIDATES, default_root=False)
        if head_body_id <= 0:
            head_body_id = torso_body_id
        fpv_cam_id = find_camera_id(model, "fpv")
        root_body_id = find_free_root_body_id(model)
        goal_marker_body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "nav_goal_marker"))
        goal_marker_mocap_id = int(model.body_mocapid[goal_marker_body_id]) if goal_marker_body_id >= 0 else -1

        controller = GameController(
            model,
            data,
            torso_body_id,
            root_body_id=root_body_id,
            policy_dir=policy_dir,
            assist_scale=args.assist_scale,
            auto_reset=not args.no_auto_reset,
            reset_freeze_s=args.reset_freeze_seconds,
        )
        if args.god_mode:
            controller.god_mode = True
            controller.mode_notice = "MJLAB policy backend: god_mode=on (startup)"

        controller.initialize_standing_pose(root_z=0.80)
        _warmup(controller, model, data, steps=500)
        if controller.torso_height < 0.45 and args.self_test:
            controller.request_reset("startup_retry")
            _warmup(controller, model, data, steps=500)
        if controller.torso_height < 0.40:
            print(f"Startup unstable after warmup (torso_z={controller.torso_height:.3f})", file=sys.stderr)
            return 3

        chase_camera = ChaseCamera()
        fpv_camera = FPVCamera(torso_body_id=torso_body_id, head_body_id=head_body_id, fpv_camera_id=fpv_cam_id)
        goal_tracker = GoalTracker(
            bounds_xy=tuple(float(v) for v in args.goal_bounds),  # type: ignore[arg-type]
            reach_radius=float(args.goal_reach_radius),
            timeout_s=float(args.goal_timeout_seconds),
            auto_cycle=bool(args.goal_self_test),
            seed=int(args.goal_seed),
        )
        if args.goal_autopilot or args.goal_self_test:
            goal_tracker.set_active(True)
            goal_tracker.sample_goal(data.xpos[torso_body_id][:2])

        input_mgr: InputManager | None = None
        if not headless:
            window_renderer = GameWindowRenderer(
                width=WINDOW_WIDTH,
                height=WINDOW_HEIGHT,
                inset_width=INSET_WIDTH,
                inset_height=INSET_HEIGHT,
                fullscreen=args.fullscreen,
            )
            input_mgr = InputManager(window_renderer.window)
            main_renderer = mujoco.Renderer(model, height=WINDOW_HEIGHT, width=WINDOW_WIDTH)
            fpv_renderer = mujoco.Renderer(model, height=INSET_HEIGHT, width=INSET_WIDTH)
        elif not args.self_test:
            main_renderer = mujoco.Renderer(model, height=WINDOW_HEIGHT, width=WINDOW_WIDTH)
            fpv_renderer = mujoco.Renderer(model, height=INSET_HEIGHT, width=INSET_WIDTH)

        scripted = ScriptedInputPlayer() if (args.self_test and not args.goal_self_test) else None
        show_fpv = True
        control_yaw = 0.0
        start = time.perf_counter()
        last_wall = start
        sim_accum = 0.0
        fps_frames = 0
        fps_last_time = start
        fps_value = 0.0
        last_console = start

        if fpv_injected:
            print("Injected runtime FPV camera into mjlab G1 XML (camera name: fpv).")
        elif fpv_cam_id >= 0:
            print("Using existing FPV camera: fpv")
        else:
            print("FPV camera not found; using body-mounted fallback.")
        torso_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, torso_body_id) or str(torso_body_id)
        head_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, head_body_id) or str(head_body_id)
        print(f"FPV anchor bodies: torso={torso_name} head_or_fallback={head_name}")
        print("Policy ACTIVE: unitree_rl_mjlab G1 velocity ONNX")
        print(f"  policy_dir: {policy_dir}")
        if controller.policy is not None:
            print(f"  deploy_yaml: {controller.policy.deploy_cfg_path}")
            print(f"  policy_onnx: {controller.policy.policy_path}")
            print(f"  onnx_io: obs{controller.policy.input_shape} -> actions{controller.policy.output_shape}")
            print(f"  policy_step_dt: {controller.policy.step_dt:.3f}s")
        print(f"  hands_loaded: {'yes' if controller.hands_loaded else 'no'}")

        if args.log_dir or args.self_test:
            log_root = Path(args.log_dir).resolve() if args.log_dir else (repo_root / "logs" / "selftest")
            episode_logger = EpisodeLogger(log_root, rate_hz=args.log_rate_hz)
            episode_logger.write_meta(
                {
                    "app": "simnav2",
                    "backend": "MJLAB",
                    "scene_path": str(scene_path),
                    "policy_dir": str(policy_dir),
                    "policy_deploy_yaml": str(controller.policy.deploy_cfg_path if controller.policy else ""),
                    "policy_onnx": str(controller.policy.policy_path if controller.policy else ""),
                    "assist_scale": float(args.assist_scale),
                    "god_mode_start": bool(args.god_mode),
                    "auto_reset": bool(not args.no_auto_reset),
                    "reset_freeze_seconds": float(args.reset_freeze_seconds),
                    "self_test": bool(args.self_test),
                    "goal_self_test": bool(args.goal_self_test),
                    "goal_autopilot": bool(args.goal_autopilot),
                    "goal_reach_radius": float(args.goal_reach_radius),
                    "goal_timeout_seconds": float(args.goal_timeout_seconds),
                    "goal_bounds": [float(v) for v in args.goal_bounds],
                    "log_rate_hz": float(args.log_rate_hz),
                }
            )
            print(f"Episode logging enabled: {episode_logger.run_dir}")

        while True:
            now = time.perf_counter()
            wall_dt = min(now - last_wall, 0.05)
            last_wall = now
            elapsed = now - start

            if args.max_seconds is not None and args.max_seconds > 0 and elapsed >= args.max_seconds:
                break

            if scripted is not None:
                frame = scripted.poll(max(wall_dt, model.opt.timestep), elapsed)
            elif input_mgr is None:
                frame = InputFrame.empty()
            else:
                frame = input_mgr.poll()
                if frame.quit_requested or (window_renderer and window_renderer.should_close()):
                    break
            if frame.quit_requested and scripted is not None:
                break

            if frame.toggle_fpv:
                show_fpv = not show_fpv
            if frame.hand_open:
                controller.set_hands_open()
            if frame.hand_close:
                controller.set_hands_close()
            if frame.toggle_god:
                controller.toggle_god_mode()
            if frame.manual_reset:
                controller.request_reset("manual")
            if frame.toggle_goal_autopilot:
                goal_tracker.toggle_active()
                if goal_tracker.active and goal_tracker.goal is None:
                    goal_tracker.sample_goal(data.xpos[torso_body_id][:2])
            if frame.next_goal:
                goal_tracker.sample_goal(data.xpos[torso_body_id][:2])

            active_command = frame.command
            if goal_tracker.active:
                active_command = goal_tracker.update(
                    dt=max(wall_dt, model.opt.timestep),
                    torso_pos=data.xpos[torso_body_id].copy(),
                    torso_yaw=body_yaw_from_xmat(data.xmat[torso_body_id]),
                )
                if goal_tracker.stats.last_event.startswith("goal_"):
                    controller.mode_notice = f"MJLAB+GOAL: {goal_tracker.stats.last_event}"
            if goal_marker_mocap_id >= 0:
                if goal_tracker.goal is not None:
                    data.mocap_pos[goal_marker_mocap_id, 0] = float(goal_tracker.goal.xy[0])
                    data.mocap_pos[goal_marker_mocap_id, 1] = float(goal_tracker.goal.xy[1])
                    data.mocap_pos[goal_marker_mocap_id, 2] = 0.08
                    data.mocap_quat[goal_marker_mocap_id, :] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                else:
                    data.mocap_pos[goal_marker_mocap_id, :] = np.array([0.0, 0.0, -10.0], dtype=np.float64)
            controller.set_command(active_command, control_yaw)
            sim_accum = min(sim_accum + wall_dt, model.opt.timestep * 16)
            step_count = 0
            while sim_accum >= model.opt.timestep and step_count < 8:
                controller.step(model.opt.timestep)
                mujoco.mj_step(model, data)
                controller.post_physics_step(model.opt.timestep)
                sim_accum -= model.opt.timestep
                step_count += 1

            chase_cam = chase_camera.update(
                data=data,
                torso_body_id=torso_body_id,
                frame=frame,
                dt=max(wall_dt, 1e-3),
                cmd_forward=frame.command.vx,
                cmd_strafe=frame.command.vy,
                cmd_yaw=frame.command.yaw_rate,
            )
            control_yaw = chase_camera.control_yaw
            fpv_cam = fpv_camera.update(data, dt=max(wall_dt, 1e-3))

            torso_pos = data.xpos[torso_body_id].copy()
            torso_yaw = body_yaw_from_xmat(data.xmat[torso_body_id])
            if verifier is not None:
                verifier.update(torso_pos, controller, active_command_to_frame(active_command), chase_camera.control_yaw, goal_tracker)

            if episode_logger is not None and episode_logger.should_log(elapsed):
                rec = build_step_record(
                    sim_time=float(data.time),
                    torso_pos=torso_pos,
                    torso_yaw=torso_yaw,
                    torso_height=float(torso_pos[2]),
                    cmd_vx=frame.command.vx,
                    cmd_vy=frame.command.vy,
                    cmd_yaw=frame.command.yaw_rate,
                    chase_control_yaw=chase_camera.control_yaw,
                    chase_eye=chase_camera.eye,
                    chase_lookat=chase_camera.lookat,
                    fpv_eye=fpv_camera.eye,
                    fpv_lookat=fpv_camera.lookat,
                    show_fpv=show_fpv,
                    hands_loaded=controller.hands_loaded,
                    policy_step_count=controller.policy_step_count,
                    backend=controller.mode_label,
                    assist_scale=controller.effective_assist_scale,
                    god_mode=controller.god_mode,
                    reset_count=controller.reset_count,
                    fall_count=controller.fall_count,
                    in_reset_freeze=controller.in_reset_freeze,
                    reset_reason=controller.last_reset_reason,
                    goal={
                        "autopilot_active": bool(goal_tracker.active),
                        "goal_id": int(goal_tracker.stats.active_goal_id),
                        "goal_xy": (
                            [float(goal_tracker.goal.xy[0]), float(goal_tracker.goal.xy[1])]
                            if goal_tracker.goal is not None
                            else None
                        ),
                        "distance_to_goal": float(goal_tracker.stats.distance_to_goal),
                        "heading_error": float(goal_tracker.stats.heading_error),
                        "goals_reached": int(goal_tracker.stats.goals_reached),
                        "goals_timed_out": int(goal_tracker.stats.goals_timed_out),
                        "last_event": str(goal_tracker.stats.last_event),
                    },
                )
                episode_logger.log_step(elapsed, rec)

            if window_renderer is not None and main_renderer is not None and fpv_renderer is not None:
                main_renderer.update_scene(data, camera=chase_cam)
                main_frame = main_renderer.render()
                fpv_frame = None
                if show_fpv:
                    fpv_renderer.update_scene(data, camera=fpv_cam)
                    fpv_frame = fpv_renderer.render()

                fps_frames += 1
                if now - fps_last_time >= 1.0:
                    fps_value = fps_frames / max(1e-6, now - fps_last_time)
                    fps_frames = 0
                    fps_last_time = now

                hud = HUDData(
                    fps=fps_value,
                    mode=controller.mode_label,
                    cmd_vx=active_command.vx,
                    cmd_vy=active_command.vy,
                    cmd_yaw=active_command.yaw_rate,
                    hands_loaded=controller.hands_loaded,
                    fpv_enabled=show_fpv,
                )
                window_renderer.render(main_frame=main_frame, fpv_frame=fpv_frame, show_fpv=show_fpv, hud=hud)
                title = (
                    f"simnav2 | {controller.mode_label} | FPS {fps_value:5.1f} | steps={controller.policy_step_count} | "
                    f"cmd({active_command.vx:+.2f},{active_command.vy:+.2f},{active_command.yaw_rate:+.2f}) | "
                    f"goal={'on' if goal_tracker.active else 'off'} d={goal_tracker.stats.distance_to_goal:.2f} r={goal_tracker.stats.goals_reached} | "
                    f"z={controller.torso_height:.2f} | resets={controller.reset_count} | god={'on' if controller.god_mode else 'off'}"
                )
                window_renderer.set_window_title(title)

            if now - last_console >= 1.0:
                last_console = now
                print(
                    "FPS={:.1f} backend={} steps={} cmd(vx={:+.2f}, vy={:+.2f}, yaw={:+.2f}) z={:.3f} resets={} falls={} god={} note={}".format(
                        fps_value,
                        controller.mode_label,
                        controller.policy_step_count,
                        active_command.vx,
                        active_command.vy,
                        active_command.yaw_rate,
                        controller.torso_height,
                        controller.reset_count,
                        controller.fall_count,
                        "on" if controller.god_mode else "off",
                        f"{controller.mode_notice} | goal={'on' if goal_tracker.active else 'off'} d={goal_tracker.stats.distance_to_goal:.2f} reached={goal_tracker.stats.goals_reached} timeout={goal_tracker.stats.goals_timed_out}",
                    )
                )

            if window_renderer is None:
                time.sleep(model.opt.timestep * 0.5)

        if verifier is not None:
            summary = verifier.summarize()
            summary_dict = {
                "passed": summary.passed,
                "reason": summary.reason,
                "samples": summary.samples,
                "resets": summary.resets,
                "falls": summary.falls,
                "path_length_xy": summary.path_length_xy,
                "net_disp_xy": summary.net_disp_xy,
                "min_torso_z": summary.min_torso_z,
                "max_torso_z": summary.max_torso_z,
                "below_floor_ratio": summary.below_floor_ratio,
                "backward_camera_yaw_drift": summary.backward_camera_yaw_drift,
                "goals_reached": summary.goals_reached,
                "goals_timed_out": summary.goals_timed_out,
                "log_dir": str(episode_logger.run_dir) if episode_logger is not None else None,
            }
            final_passed = bool(summary.passed)
            final_reason = str(summary.reason)
            if args.goal_self_test and summary.goals_reached < 2:
                final_passed = False
                final_reason = f"insufficient goals reached ({summary.goals_reached})"
            summary_dict["passed"] = final_passed
            summary_dict["reason"] = final_reason
            summary_path = (
                Path(args.self_test_summary).resolve()
                if args.self_test_summary
                else (
                    (episode_logger.run_dir / "selftest_summary.json")
                    if episode_logger is not None
                    else (repo_root / "logs" / "selftest_summary.json")
                )
            )
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(json.dumps(summary_dict, indent=2), encoding="utf-8")
            print(f"SELFTEST {'PASS' if final_passed else 'FAIL'}: {final_reason}")
            print(f"  summary: {summary_path}")
            if not final_passed:
                return 4

        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        if main_renderer is not None:
            main_renderer.close()
        if fpv_renderer is not None:
            fpv_renderer.close()
        if window_renderer is not None:
            window_renderer.close()
        if episode_logger is not None:
            episode_logger.close()
        cleanup_temp_files(temp_paths)


if __name__ == "__main__":
    raise SystemExit(run())
