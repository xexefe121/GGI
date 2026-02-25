from __future__ import annotations

from dataclasses import dataclass, field
import math
import tempfile
from pathlib import Path
from typing import Iterable
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


TORSO_CANDIDATES = ["torso", "pelvis", "base", "trunk", "torso_link", "waist_yaw_link"]
HEAD_CANDIDATES = ["head", "neck", "upper_torso", "head_link", "torso_link"]
MJLAB_G1_BODY_JOINT_NAMES = [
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
class ControlCommand:
    vx: float = 0.0
    vy: float = 0.0
    yaw_rate: float = 0.0


@dataclass
class SceneBuildResult:
    xml_string: str
    temp_files: list[Path] = field(default_factory=list)
    fpv_injected: bool = False


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def wrap_to_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def smooth_angle(current: float, target: float, alpha: float) -> float:
    delta = wrap_to_pi(target - current)
    return wrap_to_pi(current + alpha * delta)


def exp_smooth_vec(current: np.ndarray | None, target: np.ndarray, alpha: float) -> np.ndarray:
    if current is None:
        return target.copy()
    return (1.0 - alpha) * current + alpha * target


def normed(vec: np.ndarray) -> np.ndarray:
    nrm = float(np.linalg.norm(vec))
    if nrm < 1e-8:
        return np.zeros_like(vec)
    return vec / nrm


def forward_from_yaw_pitch(yaw: float, pitch: float) -> np.ndarray:
    cp = math.cos(pitch)
    return np.array(
        [
            cp * math.cos(yaw),
            cp * math.sin(yaw),
            math.sin(pitch),
        ],
        dtype=np.float64,
    )


def yaw_pitch_from_forward(forward: np.ndarray) -> tuple[float, float]:
    forward = normed(forward)
    yaw = math.atan2(forward[1], forward[0])
    pitch = math.atan2(forward[2], max(1e-6, math.hypot(forward[0], forward[1])))
    return yaw, pitch


def body_yaw_from_xmat(xmat_flat: np.ndarray) -> float:
    mat = np.asarray(xmat_flat, dtype=np.float64).reshape(3, 3)
    # MuJoCo xmat stores body orientation; body x-axis approximates forward.
    forward = mat[:, 0]
    if np.linalg.norm(forward[:2]) < 1e-8:
        forward = mat[0, :]
    return math.atan2(forward[1], forward[0])


def body_roll_pitch_from_xmat(xmat_flat: np.ndarray) -> tuple[float, float]:
    mat = np.asarray(xmat_flat, dtype=np.float64).reshape(3, 3)
    forward = normed(mat[:, 0])
    right = normed(mat[:, 1])
    pitch = math.atan2(forward[2], max(1e-6, math.hypot(forward[0], forward[1])))
    roll = -math.atan2(right[2], max(1e-6, math.hypot(right[0], right[1])))
    return roll, pitch


def mj_name_to_id(model: mujoco.MjModel, obj: mujoco.mjtObj, name: str) -> int:
    idx = mujoco.mj_name2id(model, obj, name)
    return int(idx)


def find_body_id(model: mujoco.MjModel, candidates: Iterable[str], default_root: bool = True) -> int:
    lowered_map: dict[str, int] = {}
    for i in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        if name:
            lowered_map[name.lower()] = i

    for candidate in candidates:
        idx = mj_name_to_id(model, mujoco.mjtObj.mjOBJ_BODY, candidate)
        if idx >= 0:
            return idx
        lower = lowered_map.get(candidate.lower())
        if lower is not None:
            return lower

    if default_root:
        return 1 if model.nbody > 1 else 0
    return 0


def find_camera_id(model: mujoco.MjModel, camera_name: str) -> int:
    return mj_name_to_id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)


def make_free_camera(eye: np.ndarray, target: np.ndarray) -> mujoco.MjvCamera:
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    r = eye - target
    distance = float(np.linalg.norm(r))
    if distance < 1e-4:
        distance = 1e-4
        r = np.array([distance, 0.0, 0.0], dtype=np.float64)

    azimuth = math.degrees(math.atan2(r[1], r[0]))
    # MuJoCo free-camera elevation uses opposite sign from world Z.
    elevation = -math.degrees(math.atan2(r[2], max(1e-6, math.hypot(r[0], r[1]))))

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.trackbodyid = -1
    cam.fixedcamid = -1
    cam.lookat[:] = target
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def cleanup_temp_files(paths: Iterable[Path]) -> None:
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def _find_body_element(
    root: ET.Element,
    candidates: Iterable[str],
    allow_first_body_fallback: bool = True,
) -> ET.Element | None:
    candidate_set = {c.lower() for c in candidates}
    first_body: ET.Element | None = None

    for body in root.iter("body"):
        if first_body is None:
            first_body = body
        name = body.attrib.get("name", "").lower()
        if name in candidate_set:
            return body
    return first_body if allow_first_body_fallback else None


def _resolve_robot_include(scene_root: ET.Element, scene_dir: Path) -> tuple[ET.Element | None, Path | None]:
    include_tags = list(scene_root.findall("include"))
    if not include_tags:
        return None, None

    preferred: ET.Element | None = None
    for inc in include_tags:
        file_attr = inc.attrib.get("file", "")
        if "g1_29dof_with_hand" in file_attr:
            preferred = inc
            break
    if preferred is None:
        preferred = include_tags[0]

    include_path = (scene_dir / preferred.attrib.get("file", "")).resolve()
    return preferred, include_path


def _ensure_nav_goal_marker(scene_root: ET.Element) -> bool:
    worldbody = scene_root.find("worldbody")
    if worldbody is None:
        return False
    for body in worldbody.findall("body"):
        if body.attrib.get("name") == "nav_goal_marker":
            return False
    marker_body = ET.Element(
        "body",
        {
            "name": "nav_goal_marker",
            "mocap": "true",
            "pos": "0 0 0.06",
        },
    )
    marker_body.append(
        ET.Element(
            "geom",
            {
                "name": "nav_goal_marker_geom",
                "type": "sphere",
                "size": "0.12",
                "rgba": "0.14 0.95 0.32 0.65",
                "contype": "0",
                "conaffinity": "0",
            },
        )
    )
    marker_body.append(
        ET.Element(
            "site",
            {
                "name": "nav_goal_marker_site",
                "type": "sphere",
                "size": "0.16",
                "rgba": "0.14 0.95 0.32 0.18",
            },
        )
    )
    worldbody.append(marker_body)
    return True


def _effort_limit_for_joint(joint_name: str) -> float:
    if joint_name.endswith("_hip_pitch_joint") or joint_name.endswith("_hip_yaw_joint") or joint_name == "waist_yaw_joint":
        return 88.0
    elif joint_name.endswith("_hip_roll_joint") or joint_name.endswith("_knee_joint"):
        return 139.0
    elif joint_name.endswith("_ankle_pitch_joint") or joint_name.endswith("_ankle_roll_joint"):
        return 50.0
    elif "wrist_pitch" in joint_name or "wrist_yaw" in joint_name:
        return 5.0
    elif "wrist_roll" in joint_name or "shoulder_" in joint_name or "elbow_" in joint_name:
        return 25.0
    elif joint_name in ("waist_roll_joint", "waist_pitch_joint"):
        return 50.0
    return 60.0


def _kp_kv_armature_for_joint(joint_name: str) -> tuple[float, float, float]:
    # Values mirror unitree_rl_mjlab/mjlab/asset_zoo/robots/unitree_g1/g1_constants.py.
    ARM_5020 = 0.003609725
    ARM_7520_14 = 0.01017752004132231
    ARM_7520_22 = 0.025101924999999997
    ARM_4010 = 0.00425
    KP_5020 = 14.250623098688912
    KV_5020 = 0.9072228433183532
    KP_7520_14 = 40.17923863680393
    KV_7520_14 = 2.5578897754864847
    KP_7520_22 = 99.09842778232598
    KV_7520_22 = 6.308801853676957
    KP_4010 = 16.77832748185191
    KV_4010 = 1.0681415022205298

    if joint_name.endswith("_hip_pitch_joint") or joint_name.endswith("_hip_yaw_joint") or joint_name == "waist_yaw_joint":
        return KP_7520_14, KV_7520_14, ARM_7520_14
    if joint_name.endswith("_hip_roll_joint") or joint_name.endswith("_knee_joint"):
        return KP_7520_22, KV_7520_22, ARM_7520_22
    if joint_name.endswith("_ankle_pitch_joint") or joint_name.endswith("_ankle_roll_joint"):
        return KP_5020 * 2.0, KV_5020 * 2.0, ARM_5020 * 2.0
    if joint_name in ("waist_roll_joint", "waist_pitch_joint"):
        return KP_5020 * 2.0, KV_5020 * 2.0, ARM_5020 * 2.0
    if "wrist_pitch" in joint_name or "wrist_yaw" in joint_name:
        return KP_4010, KV_4010, ARM_4010
    if "wrist_roll" in joint_name or "shoulder_" in joint_name or "elbow_" in joint_name:
        return KP_5020, KV_5020, ARM_5020
    return 30.0, 2.0, 0.01


def _joint_ctrlrange(joint_elem: ET.Element) -> str:
    rng = joint_elem.attrib.get("range")
    if rng:
        return rng
    return "-3.2 3.2"


def _inject_mjlab_actuators(robot_root: ET.Element) -> bool:
    if robot_root.find("actuator") is not None:
        return False
    joints_by_name = {j.attrib.get("name", ""): j for j in robot_root.iter("joint")}

    # Align runtime joint dynamics with mjlab's reflected motor inertias. This is a major
    # stability dependency for the G1 velocity policy.
    for joint_name, joint_elem in joints_by_name.items():
        if not joint_name:
            continue
        kp, kv, arm = _kp_kv_armature_for_joint(joint_name)
        if joint_name in MJLAB_G1_BODY_JOINT_NAMES:
            joint_elem.attrib["armature"] = f"{arm:.9g}"
            # Mild joint damping; actuator kv handles most damping for position control.
            joint_elem.attrib["damping"] = f"{max(0.05, kv * 0.05):.9g}"

    actuator_elem = ET.Element("actuator")
    count = 0
    for joint_name in MJLAB_G1_BODY_JOINT_NAMES:
        joint_elem = joints_by_name.get(joint_name)
        if joint_elem is None:
            continue
        kp, kv, _arm = _kp_kv_armature_for_joint(joint_name)
        effort = _effort_limit_for_joint(joint_name)
        actuator_elem.append(
            ET.Element(
                "position",
                {
                    "name": f"pos_{joint_name}",
                    "joint": joint_name,
                    "kp": f"{kp:.9g}",
                    "kv": f"{kv:.9g}",
                    "forcelimited": "true",
                    "forcerange": f"{-effort:g} {effort:g}",
                    "ctrllimited": "true",
                    "ctrlrange": _joint_ctrlrange(joint_elem),
                },
            )
        )
        count += 1
    if count == 0:
        return False
    robot_root.append(actuator_elem)
    return True


def build_scene_xml_with_fpv(
    scene_xml_path: Path,
    head_candidates: Iterable[str] = HEAD_CANDIDATES,
    torso_candidates: Iterable[str] = TORSO_CANDIDATES,
) -> SceneBuildResult:
    scene_text = scene_xml_path.read_text(encoding="utf-8")
    scene_root = ET.fromstring(scene_text)
    _ensure_nav_goal_marker(scene_root)
    include_tag, robot_xml_path = _resolve_robot_include(scene_root, scene_xml_path.parent)
    if include_tag is None or robot_xml_path is None or not robot_xml_path.exists():
        return SceneBuildResult(xml_string=scene_text)

    robot_text = robot_xml_path.read_text(encoding="utf-8")
    robot_root = ET.fromstring(robot_text)

    actuators_injected = _inject_mjlab_actuators(robot_root)
    has_fpv = any(cam.attrib.get("name") == "fpv" for cam in robot_root.iter("camera"))
    if has_fpv and not actuators_injected:
        return SceneBuildResult(xml_string=scene_text, fpv_injected=False)

    # Prefer a head-like body if present. If not, mount on torso/upper body, not pelvis/root.
    target_body = _find_body_element(robot_root, list(head_candidates), allow_first_body_fallback=False)
    if target_body is None:
        torso_pref = [c for c in torso_candidates if c.lower() not in ("pelvis", "base")]
        torso_fallback = [c for c in torso_candidates if c.lower() in ("pelvis", "base")]
        target_body = _find_body_element(robot_root, torso_pref, allow_first_body_fallback=False)
        if target_body is None:
            target_body = _find_body_element(robot_root, torso_fallback, allow_first_body_fallback=True)
    fpv_injected = False
    if not has_fpv:
        if target_body is None:
            return SceneBuildResult(xml_string=scene_text, fpv_injected=False)
        camera_elem = ET.Element(
            "camera",
            {
                "name": "fpv",
                # Head-like mount on upper torso if no explicit head body exists.
                "pos": "0.22 0 0.28",
                # MuJoCo camera looks along local -Z. This sets forward=body +X, up=body +Z.
                "xyaxes": "0 -1 0 0 0 1",
                "fovy": "80",
            },
        )
        target_body.append(camera_elem)
        fpv_injected = True

    compiler = robot_root.find("compiler")
    if compiler is not None and "meshdir" in compiler.attrib:
        meshdir = (robot_xml_path.parent / compiler.attrib["meshdir"]).resolve()
        compiler.attrib["meshdir"] = meshdir.as_posix()

    try:
        ET.indent(robot_root)  # type: ignore[attr-defined]
    except Exception:
        pass

    tmp_file = tempfile.NamedTemporaryFile(
        mode="w",
        prefix="g1_game_robot_",
        suffix=".xml",
        delete=False,
        encoding="utf-8",
    )
    tmp_path = Path(tmp_file.name)
    tmp_file.write(ET.tostring(robot_root, encoding="unicode"))
    tmp_file.close()

    include_tag.attrib["file"] = tmp_path.as_posix()
    scene_xml = ET.tostring(scene_root, encoding="unicode")
    return SceneBuildResult(xml_string=scene_xml, temp_files=[tmp_path], fpv_injected=fpv_injected)
