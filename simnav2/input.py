from __future__ import annotations

from dataclasses import dataclass
import math

import glfw
import numpy as np

from .util import ControlCommand, clamp


@dataclass
class InputFrame:
    command: ControlCommand
    orbit_delta: np.ndarray
    orbit_active: bool
    scroll_delta: float
    toggle_fpv: bool
    hand_open: bool
    hand_close: bool
    toggle_god: bool
    manual_reset: bool
    toggle_goal_autopilot: bool
    next_goal: bool
    quit_requested: bool

    @staticmethod
    def empty() -> "InputFrame":
        return InputFrame(
            command=ControlCommand(),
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


def compose_game_command(forward: float, strafe: float, yaw: float) -> ControlCommand:
    """Map normalized inputs to policy-friendly velocity commands.

    Adds a keyboard-style steering blend: diagonal movement (W+A / W+D) produces
    a yaw command so the robot turns into the direction of travel instead of
    side-stepping rigidly.
    """
    mag = math.hypot(forward, strafe)
    if mag > 1.0:
        forward /= mag
        strafe /= mag

    forward = clamp(forward, -1.0, 1.0)
    strafe = clamp(strafe, -1.0, 1.0)
    yaw = clamp(yaw, -1.0, 1.0)

    # Steering blend for keyboard/game-feel:
    # - only applies when moving and no explicit yaw command is held
    # - converts part of lateral input into turn rate for arc turns
    if abs(forward) > 0.12 and abs(strafe) > 0.06 and abs(yaw) < 0.05:
        steer = strafe * min(1.0, abs(forward))
        yaw += 1.05 * steer
        strafe *= 0.30

    yaw = clamp(yaw, -1.0, 1.0)
    vx = forward * (1.0 if forward >= 0.0 else 0.5)  # Match policy's asymmetric x-velocity range.
    return ControlCommand(
        vx=vx,
        vy=strafe * 0.3,
        yaw_rate=yaw * 0.38,
    )


class InputManager:
    def __init__(self, window) -> None:
        self.window = window
        self._keys_down: set[int] = set()
        self._keys_pressed: set[int] = set()
        self._last_cursor: tuple[float, float] | None = None
        self._orbit_delta = np.zeros(2, dtype=np.float64)
        self._scroll_delta = 0.0
        self._quit_requested = False

        self._tracked_keys = {
            glfw.KEY_W,
            glfw.KEY_A,
            glfw.KEY_S,
            glfw.KEY_D,
            glfw.KEY_Q,
            glfw.KEY_E,
            glfw.KEY_F,
            glfw.KEY_G,
            glfw.KEY_R,
            glfw.KEY_T,
            glfw.KEY_N,
            glfw.KEY_Z,
            glfw.KEY_X,
            glfw.KEY_ESCAPE,
        }

        glfw.set_key_callback(window, self._on_key)
        glfw.set_scroll_callback(window, self._on_scroll)
        glfw.set_input_mode(window, glfw.STICKY_KEYS, glfw.TRUE)

    def poll(self) -> InputFrame:
        self._orbit_delta[:] = 0.0
        self._scroll_delta = 0.0

        glfw.poll_events()
        self._poll_keyboard()
        self._poll_mouse()
        command = self._build_command()
        orbit_active = glfw.get_mouse_button(self.window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS
        frame = InputFrame(
            command=command,
            orbit_delta=self._orbit_delta.copy(),
            orbit_active=orbit_active,
            scroll_delta=self._scroll_delta,
            toggle_fpv=glfw.KEY_F in self._keys_pressed,
            hand_open=glfw.KEY_Z in self._keys_pressed,
            hand_close=glfw.KEY_X in self._keys_pressed,
            toggle_god=glfw.KEY_G in self._keys_pressed,
            manual_reset=glfw.KEY_R in self._keys_pressed,
            toggle_goal_autopilot=glfw.KEY_T in self._keys_pressed,
            next_goal=glfw.KEY_N in self._keys_pressed,
            quit_requested=self._quit_requested or glfw.window_should_close(self.window),
        )
        self._keys_pressed.clear()
        self._quit_requested = False
        return frame

    def _is_down(self, key: int) -> bool:
        return key in self._keys_down

    def _poll_keyboard(self) -> None:
        prev_down = set(self._keys_down)
        current: set[int] = set()
        for key in self._tracked_keys:
            state = glfw.get_key(self.window, key)
            if state == glfw.PRESS:
                current.add(key)
        self._keys_down = current
        self._keys_pressed = current - prev_down
        if glfw.KEY_ESCAPE in self._keys_pressed:
            self._quit_requested = True

    def _poll_mouse(self) -> None:
        xpos, ypos = glfw.get_cursor_pos(self.window)
        if self._last_cursor is None:
            self._last_cursor = (xpos, ypos)
            return
        last_x, last_y = self._last_cursor
        self._last_cursor = (xpos, ypos)
        right_down = glfw.get_mouse_button(self.window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS
        if right_down:
            self._orbit_delta[0] += xpos - last_x
            self._orbit_delta[1] += ypos - last_y

    def _build_command(self) -> ControlCommand:
        forward = float(self._is_down(glfw.KEY_W)) - float(self._is_down(glfw.KEY_S))
        strafe = float(self._is_down(glfw.KEY_D)) - float(self._is_down(glfw.KEY_A))
        yaw = float(self._is_down(glfw.KEY_E)) - float(self._is_down(glfw.KEY_Q))

        pad_forward, pad_strafe, pad_yaw = self._read_gamepad_axes()
        forward += pad_forward
        strafe += pad_strafe
        yaw += pad_yaw

        return compose_game_command(forward, strafe, yaw)

    def _read_gamepad_axes(self) -> tuple[float, float, float]:
        joystick_id = glfw.JOYSTICK_1
        if not glfw.joystick_present(joystick_id):
            return 0.0, 0.0, 0.0

        state = glfw.get_gamepad_state(joystick_id)
        if state is None:
            return 0.0, 0.0, 0.0

        try:
            axes = state.axes  # glfw>=2.7 python binding style
        except AttributeError:
            axes = state[0]  # fallback tuple style

        lx = float(axes[glfw.GAMEPAD_AXIS_LEFT_X])
        ly = float(axes[glfw.GAMEPAD_AXIS_LEFT_Y])
        rx = float(axes[glfw.GAMEPAD_AXIS_RIGHT_X])

        # Deadzone and conversion to game commands.
        def deadzone(v: float, dz: float = 0.12) -> float:
            return 0.0 if abs(v) < dz else v

        strafe = deadzone(lx)
        forward = deadzone(-ly)
        yaw = deadzone(rx)
        return forward, strafe, yaw

    def _on_key(self, _window, key: int, _scancode: int, action: int, _mods: int) -> None:
        if key == glfw.KEY_ESCAPE and action == glfw.PRESS:
            self._quit_requested = True

    def _on_scroll(self, _window, _xoffset: float, yoffset: float) -> None:
        self._scroll_delta += yoffset


class ScriptedInputPlayer:
    """Deterministic input source for unattended debug/verification runs."""

    def __init__(self) -> None:
        # (duration_s, vx, vy, yaw_rate)
        self.segments: list[tuple[float, ControlCommand]] = [
            (2.0, ControlCommand(0.0, 0.0, 0.0)),
            (4.0, ControlCommand(0.5, 0.0, 0.0)),
            (2.0, ControlCommand(0.0, 0.25, 0.0)),
            (2.0, ControlCommand(-0.3, 0.0, 0.0)),
            (2.0, ControlCommand(0.0, 0.0, 0.35)),
            (4.0, ControlCommand(0.7, -0.15, 0.1)),
            (2.0, ControlCommand(0.0, 0.0, 0.0)),
        ]
        self._seg_idx = 0
        self._seg_elapsed = 0.0
        self._toggle_god_fired = False

    def poll(self, dt: float, t_wall: float) -> InputFrame:
        if self._seg_idx >= len(self.segments):
            cmd = ControlCommand()
        else:
            dur, cmd = self.segments[self._seg_idx]
            self._seg_elapsed += dt
            while self._seg_idx < len(self.segments) and self._seg_elapsed >= dur:
                self._seg_elapsed -= dur
                self._seg_idx += 1
                if self._seg_idx < len(self.segments):
                    dur, cmd = self.segments[self._seg_idx]
                else:
                    cmd = ControlCommand()
                    break

        toggle_god = False
        # Exercise god mode for part of the self-test.
        if (not self._toggle_god_fired) and t_wall > 8.0:
            toggle_god = True
            self._toggle_god_fired = True

        quit_requested = t_wall > 18.0
        return InputFrame(
            command=cmd,
            orbit_delta=np.zeros(2, dtype=np.float64),
            orbit_active=False,
            scroll_delta=0.0,
            toggle_fpv=False,
            hand_open=False,
            hand_close=False,
            toggle_god=toggle_god,
            manual_reset=False,
            toggle_goal_autopilot=False,
            next_goal=False,
            quit_requested=quit_requested,
        )
