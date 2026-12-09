"""Unity ML-Agents environment wrapper for the fly chamber player."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from flybrain.signals.builder import body_speed

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover
    gym = None
    spaces = None

BEHAVIOR_NAME = "FlyAgent"
DEFAULT_OBS_DIM = 197
DEFAULT_ACTION_DIM = 6
DEFAULT_VISION_SIZE = 64

_MLAGENTS_VERSION_PATCHED = False


def _safe_mlagents_version(raw: object, *, fallback: str) -> "Version":
    """Parse a Unity/Python API version; empty or invalid → fallback (never raise)."""
    from packaging.version import InvalidVersion, Version

    def _finalize(v: "Version") -> "Version":
        # Handshake only needs major/minor; drop preview/rc noise.
        return Version(f"{v.major}.{v.minor}.{v.micro}")

    text = str(raw or "").strip()
    if not text:
        return _finalize(Version(fallback))
    try:
        return _finalize(Version(text))
    except InvalidVersion:
        # Keep dotted numeric prefix if present (e.g. "1.5.0-preview" → "1.5.0").
        digits = []
        for ch in text:
            if ch.isdigit() or ch == ".":
                digits.append(ch)
            elif digits:
                break
        cleaned = "".join(digits).strip(".")
        if cleaned:
            try:
                return _finalize(Version(cleaned))
            except InvalidVersion:
                pass
        return _finalize(Version(fallback))


def check_mlagents_communication_compatibility(
    unity_com_ver: str,
    python_api_version: str,
    unity_package_version: str = "",
    *,
    api_fallback: str = "1.5.0",
) -> bool:
    """Major-version handshake used by the UnityEnvironment monkeypatch."""
    api_raw = str(python_api_version or api_fallback).strip() or api_fallback
    unity_raw = str(unity_com_ver or "").strip()
    unity = _safe_mlagents_version(unity_raw, fallback=api_raw)
    api = _safe_mlagents_version(api_raw, fallback=api_fallback)
    if unity.major == 0:
        return unity.major == api.major and unity.minor == api.minor
    return unity.major == api.major


def _patch_mlagents_strictversion() -> None:
    """mlagents_envs 1.1.0 uses distutils StrictVersion.version — broken on some setuptools.

    Newer setuptools/distutils shims expose StrictVersion without ``.version``, which
    crashes UnityEnvironment.__init__ with:
    AttributeError: 'StrictVersion' object has no attribute 'version'

    Also tolerate Unity sending an empty communication_version on editor handshake
    (packaging.Version('') raises InvalidVersion).
    """
    global _MLAGENTS_VERSION_PATCHED
    if _MLAGENTS_VERSION_PATCHED:
        return
    try:
        import mlagents_envs.environment as env_mod
    except Exception:
        return

    api_fallback = str(getattr(env_mod.UnityEnvironment, "API_VERSION", "1.5.0") or "1.5.0")

    def _check_communication_compatibility(
        unity_com_ver: str, python_api_version: str, unity_package_version: str
    ) -> bool:
        unity_raw = str(unity_com_ver or "").strip()
        api_raw = str(python_api_version or api_fallback).strip() or api_fallback
        logger = getattr(env_mod, "logger", None)
        if not unity_raw and logger is not None:
            logger.warning(
                "Unity sent empty communication_version (package=%r); "
                "assuming compatible with Python API %s. If the env stalls, "
                "Stop Play and press Play again after 'Listening on port'.",
                unity_package_version,
                api_raw,
            )
        ok = check_mlagents_communication_compatibility(
            unity_com_ver,
            python_api_version,
            unity_package_version,
            api_fallback=api_fallback,
        )
        if ok and logger is not None:
            logger.info(
                "Connected to Unity environment with package version %s "
                "and communication version %s",
                unity_package_version or "?",
                unity_raw or api_raw,
            )
        return ok

    env_mod.UnityEnvironment._check_communication_compatibility = staticmethod(
        _check_communication_compatibility
    )
    _MLAGENTS_VERSION_PATCHED = True


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_build_path() -> Path | None:
    """Return the first existing standalone player path, if any."""
    builds = repo_root() / "builds"
    candidates = [
        builds / "FlyChamber.app",
        builds / "FlyChamber.exe",
        builds / "FlyChamber.x86_64",
        builds / "FlyChamber",
    ]
    for path in candidates:
        if path.exists():
            return path
    env_path = os.environ.get("FLY_UNITY_BUILD")
    if env_path:
        path = Path(env_path)
        if path.exists():
            return path
    return None


def to_eye_frame(
    arr: np.ndarray,
    *,
    size: int = DEFAULT_VISION_SIZE,
    prefer_color: bool = True,
) -> np.ndarray:
    """Normalize a visual observation to (C, H, W) float32 in [0, 1].

    When ``prefer_color`` is True and the source has 3 channels, returns C=3 RGB.
    Otherwise returns C=1 grayscale (luminance mean of RGB when needed).
    """
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 4:
        x = x[0]

    rgb: np.ndarray | None = None
    gray: np.ndarray | None = None

    if x.ndim == 3:
        # CHW (C,H,W) or HWC (H,W,C)
        if x.shape[0] in (1, 3) and x.shape[0] < x.shape[-1]:
            if x.shape[0] == 1:
                gray = x[0]
            else:
                rgb = x
                gray = x.mean(axis=0)
        else:
            if x.shape[-1] == 1:
                gray = x[..., 0]
            elif x.shape[-1] >= 3:
                rgb = np.moveaxis(x[..., :3], -1, 0)
                gray = rgb.mean(axis=0)
            else:
                gray = x.mean(axis=-1)
    elif x.ndim == 2:
        gray = x
    elif x.ndim == 1:
        n = int(np.sqrt(x.size))
        if n * n == x.size:
            gray = x.reshape(n, n)
        elif n * n * 3 == x.size:
            rgb = x.reshape(3, n, n)
            gray = rgb.mean(axis=0)
        else:
            gray = np.zeros((size, size), dtype=np.float32)
    else:
        gray = np.zeros((size, size), dtype=np.float32)

    def _resize2d(img: np.ndarray) -> np.ndarray:
        if img.shape != (size, size):
            ys = (np.linspace(0, img.shape[0] - 1, size)).astype(np.int32)
            xs = (np.linspace(0, img.shape[1] - 1, size)).astype(np.int32)
            img = img[ys][:, xs]
        return img

    if prefer_color and rgb is not None:
        chans = [_resize2d(np.asarray(rgb[c], dtype=np.float32)) for c in range(3)]
        out = np.stack(chans, axis=0)
    else:
        g = _resize2d(
            np.asarray(gray if gray is not None else np.zeros((size, size), dtype=np.float32))
        )
        out = g[None, ...]

    if float(out.max()) > 1.5:
        out = out / 255.0
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def to_grayscale_eye(
    arr: np.ndarray,
    *,
    size: int = DEFAULT_VISION_SIZE,
) -> np.ndarray:
    """Normalize a visual observation to shape (1, H, W) float32 in [0, 1]."""
    return to_eye_frame(arr, size=size, prefer_color=False)


def unpack_unity_observations(
    obs_list: Sequence[Any],
    specs: Sequence[Any],
    *,
    vector_dim: int = DEFAULT_OBS_DIM,
    vision_size: int = DEFAULT_VISION_SIZE,
    prefer_color: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Split ML-Agents step observations into vector + optional stereo eyes.

    Camera sensors registered as ``LeftEye`` / ``RightEye`` are preferred by name;
    otherwise the first two non-vector visual tensors are used.
    Eyes are returned as (C, H, W) with C=3 when color is available, else C=1.
    """
    vector: np.ndarray | None = None
    left: np.ndarray | None = None
    right: np.ndarray | None = None
    unnamed_visuals: list[np.ndarray] = []

    for i, raw in enumerate(obs_list):
        arr = np.asarray(raw, dtype=np.float32)
        # Batched (n_agents, ...) → first agent
        if arr.ndim >= 1 and specs and i < len(specs):
            pass
        if arr.ndim >= 1 and arr.shape[0] == 1 and arr.ndim >= 2 and arr.shape[1] != vector_dim:
            # Could be (1, H, W) already — keep
            pass
        # DecisionSteps passes obs[i] already indexed per agent in our caller via obs[0]
        name = ""
        shape: tuple[int, ...] = tuple(arr.shape)
        if i < len(specs):
            spec = specs[i]
            name = str(getattr(spec, "name", "") or "").lower()
            shape = tuple(getattr(spec, "shape", shape))

        flat = arr.reshape(-1)
        is_vector = (
            shape == (vector_dim,)
            or flat.size == vector_dim
            or (arr.ndim == 1 and flat.size >= vector_dim * 0.9 and flat.size <= vector_dim * 1.1)
        )
        # Prefer exact vector size; visual tensors are 2D/3D.
        if (
            is_vector
            and arr.ndim <= 2
            and (arr.ndim == 1 or arr.shape[-1] == vector_dim or flat.size == vector_dim)
        ):
            if flat.size >= vector_dim:
                vector = flat[:vector_dim].copy()
            else:
                vector = flat.copy()
            continue

        if arr.ndim >= 2 or (len(shape) >= 2 and shape[0] != vector_dim):
            eye = to_eye_frame(arr, size=vision_size, prefer_color=prefer_color)
            if "left" in name:
                left = eye
            elif "right" in name:
                right = eye
            else:
                unnamed_visuals.append(eye)

    for eye in unnamed_visuals:
        if left is None:
            left = eye
        elif right is None:
            right = eye
        else:
            break

    if vector is None:
        # Fallback: largest flat vector-like tensor
        best = None
        best_n = -1
        for raw in obs_list:
            flat = np.asarray(raw, dtype=np.float32).reshape(-1)
            score = flat.size
            if flat.size == vector_dim:
                score += 10_000
            if score > best_n:
                best_n = score
                best = flat
        if best is None:
            raise RuntimeError("Unity step had no observation tensors")
        vector = best[:vector_dim] if best.size >= vector_dim else best

    return vector.astype(np.float32), left, right


@dataclass
class UnityFlyConfig:
    file_name: str | None = None
    worker_id: int = 0
    base_port: int = 5005
    no_graphics: bool = True
    seed: int = 42
    timeout_wait: int = 120
    behavior_name: str = BEHAVIOR_NAME
    # When True, keep file_name=None so ML-Agents attaches to the open Editor
    # Play session. Do not fall back to builds/FlyChamber.*.
    editor_connect: bool = False
    vision_size: int = DEFAULT_VISION_SIZE


def resolve_unity_file_name(config: UnityFlyConfig) -> str | None:
    """Pick the ML-Agents ``file_name``: explicit path, Editor attach, or build fallback.

    ``editor_connect=True`` keeps ``None`` so the open Unity Editor is used — never
    auto-launch ``builds/FlyChamber.*``.
    """
    if config.file_name is not None:
        return config.file_name
    if config.editor_connect:
        return None
    build = default_build_path()
    return str(build) if build is not None else None


class UnityFlyEnv(gym.Env if gym is not None else object):
    """Gymnasium wrapper around ``mlagents_envs.UnityEnvironment``.

    Pass ``editor_connect=True`` (and ``file_name=None``) to connect to a Unity
    Editor play session (press Play first). Pass a player path to launch a build.

    When the Agent exposes LeftEye/RightEye camera sensors, frames are available
    via :attr:`left_eye` / :attr:`right_eye` for live-mind wall_hazard cues.
    """

    metadata = {"render_modes": []}

    def __init__(self, config: UnityFlyConfig | None = None) -> None:
        if gym is None:
            raise ImportError("gymnasium is required for UnityFlyEnv")
        try:
            from mlagents_envs.environment import UnityEnvironment
            from mlagents_envs.side_channel.engine_configuration_channel import (
                EngineConfigurationChannel,
            )
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "mlagents_envs is required. Install with: pip install -e '.[mlagents]'"
            ) from exc

        _patch_mlagents_strictversion()

        self.config = config or UnityFlyConfig()
        file_name = resolve_unity_file_name(self.config)

        self._engine_channel = EngineConfigurationChannel()
        from flybrain.debug.father_dialog_channel import FatherDialogChannel
        from flybrain.debug.mind_log_channel import MindLogDebugChannel
        from flybrain.debug.route_path_channel import RoutePathDebugChannel
        from flybrain.debug.skill_promote_channel import SkillPromoteChannel
        from flybrain.debug.speech_channel import SpeechChannel

        self._route_path = RoutePathDebugChannel()
        self._mind_log = MindLogDebugChannel()
        self._father_dialog = FatherDialogChannel()
        self._skill_promote = SkillPromoteChannel()
        self._speech = SpeechChannel()
        side_channels = [self._engine_channel]
        if self._route_path.side_channel is not None:
            side_channels.append(self._route_path.side_channel)
        if self._mind_log.side_channel is not None:
            side_channels.append(self._mind_log.side_channel)
        if self._father_dialog.side_channel is not None:
            side_channels.append(self._father_dialog.side_channel)
        if self._skill_promote.side_channel is not None:
            side_channels.append(self._skill_promote.side_channel)
        if self._speech.side_channel is not None:
            side_channels.append(self._speech.side_channel)
        self._env = UnityEnvironment(
            file_name=file_name,
            worker_id=self.config.worker_id,
            base_port=self.config.base_port,
            seed=self.config.seed,
            no_graphics=self.config.no_graphics if file_name else False,
            timeout_wait=self.config.timeout_wait,
            side_channels=side_channels,
        )
        if file_name is not None:
            self._engine_channel.set_configuration_parameters(
                time_scale=20.0,
                width=84,
                height=84,
                quality_level=1,
            )

        self._behavior = self.config.behavior_name
        self._left_eye: np.ndarray | None = None
        self._right_eye: np.ndarray | None = None
        self._env.reset()
        self._ensure_behavior(retries=12 if self.config.editor_connect else 1)
        spec = self._env.behavior_specs[self._behavior]
        obs_size = DEFAULT_OBS_DIM
        for o in spec.observation_specs:
            if tuple(o.shape) == (DEFAULT_OBS_DIM,) or (
                len(o.shape) == 1 and int(o.shape[0]) == DEFAULT_OBS_DIM
            ):
                obs_size = int(o.shape[0])
                break
            if len(o.shape) == 1 and int(o.shape[0]) > obs_size:
                obs_size = int(o.shape[0])
        act_size = int(spec.action_spec.continuous_size)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(obs_size,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(act_size,), dtype=np.float32)
        self._steps = 0

    @property
    def left_eye(self) -> np.ndarray | None:
        return self._left_eye

    @property
    def right_eye(self) -> np.ndarray | None:
        return self._right_eye

    def _ensure_behavior(self, *, retries: int = 1, pause_s: float = 0.5) -> None:
        """Resolve FlyAgent (or prefix). Retry — editor Play can connect before Agent registers."""
        import time

        names: list[str] = []
        attempts = max(1, int(retries))
        for attempt in range(attempts):
            names = list(self._env.behavior_specs.keys())
            if names:
                break
            if attempt + 1 >= attempts:
                break
            # Soft reset gives late-enabled Agents a chance to register.
            try:
                self._env.reset()
            except Exception:
                pass
            time.sleep(max(0.05, float(pause_s)))

        if not names:
            raise RuntimeError(
                "Unity environment reported no ML-Agents behaviors. "
                "The Editor usually entered Play without a trainer (inference mode), "
                "or Chamber.unity has no enabled FlyAgent.\n"
                "Fix: Stop Play in Unity → restart this script → wait until it prints "
                "'Listening on port …' → press Play in Chamber.unity "
                "(do not Play first). If it keeps failing, restart the Unity Editor."
            )
        if self._behavior not in names:
            # Editor/build may register "FlyAgent?team=0" — match prefix.
            match = next((n for n in names if n.startswith(self._behavior)), names[0])
            self._behavior = match

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        del options
        if seed is not None:
            # UnityEnvironment seed is fixed at construction; still track requested seed.
            pass
        self._env.reset()
        self._ensure_behavior()
        self._steps = 0
        obs = self._current_obs()
        return obs, {
            "seed": seed if seed is not None else self.config.seed,
            "behavior": self._behavior,
            "has_eyes": self._left_eye is not None and self._right_eye is not None,
        }

    def _fit_continuous_action(self, action: np.ndarray) -> np.ndarray:
        """Pad/truncate to the BehaviorParameters continuous size Unity expects."""
        flat = np.asarray(action, dtype=np.float32).reshape(-1)
        need = int(self.action_space.shape[0]) if self.action_space is not None else flat.size
        if flat.size == need:
            return flat.reshape(1, -1)
        out = np.zeros(need, dtype=np.float32)
        n = min(need, flat.size)
        out[:n] = flat[:n]
        # Sensible idle defaults when padding a short locomotion vector.
        if need > 2 and flat.size <= 2:
            out[2] = 0.5
        if need > 3 and flat.size <= 3:
            out[3] = 0.5
        return out.reshape(1, -1)

    def step(self, action):
        from mlagents_envs.base_env import ActionTuple

        action = self._fit_continuous_action(action)
        self._env.set_actions(self._behavior, ActionTuple(continuous=action))
        self._env.step()
        self._steps += 1
        decision, terminal = self._env.get_steps(self._behavior)

        if len(terminal) > 0:
            obs = self._unpack_obs(terminal)
            reward = float(terminal.reward[0])
            info = {
                "steps": self._steps,
                "has_eyes": self._left_eye is not None and self._right_eye is not None,
            }
            info.update(self._speech.audio_info())
            return (obs, reward, True, False, info)

        if len(decision) == 0:
            raise RuntimeError("Unity returned no decision or terminal steps")

        obs = self._unpack_obs(decision)
        reward = float(decision.reward[0])
        info = {
            "steps": self._steps,
            "has_eyes": self._left_eye is not None and self._right_eye is not None,
        }
        info.update(self._speech.audio_info())
        return (obs, reward, False, False, info)

    def _current_obs(self) -> np.ndarray:
        decision, terminal = self._env.get_steps(self._behavior)
        if len(terminal) > 0:
            return self._unpack_obs(terminal)
        if len(decision) > 0:
            return self._unpack_obs(decision)
        # First reset can leave an empty queue until one Academy step.
        self._env.step()
        decision, terminal = self._env.get_steps(self._behavior)
        if len(terminal) > 0:
            return self._unpack_obs(terminal)
        if len(decision) > 0:
            return self._unpack_obs(decision)
        raise RuntimeError("No observations available after Unity reset")

    def _unpack_obs(self, step_result) -> np.ndarray:
        specs = self._env.behavior_specs[self._behavior].observation_specs
        per_agent = [np.asarray(o[0], dtype=np.float32) for o in step_result.obs]
        vector, left, right = unpack_unity_observations(
            per_agent,
            specs,
            vector_dim=DEFAULT_OBS_DIM,
            vision_size=int(self.config.vision_size),
        )
        self._left_eye = left
        self._right_eye = right
        self._last_vector = vector
        return vector

    def agent_speed(self) -> float | None:
        """Measured horizontal body speed (m/s) from the latest observation."""
        vector = getattr(self, "_last_vector", None)
        return body_speed(vector) if vector is not None else None

    @property
    def route_path_channel(self):
        """SideChannel that mirrors route_home path into Unity LineRenderer."""
        return getattr(self, "_route_path", None)

    @property
    def mind_log_channel(self):
        """SideChannel that mirrors mind/deep-thought panels into Unity Display 3."""
        return getattr(self, "_mind_log", None)

    @property
    def father_dialog_channel(self):
        """SideChannel for Father-advocate ask/reply on Display 3."""
        return getattr(self, "_father_dialog", None)

    @property
    def skill_promote_channel(self):
        """SideChannel for skill-promote queue on Display 4."""
        return getattr(self, "_skill_promote", None)

    @property
    def speech_channel(self):
        """SideChannel for ear bands in / mouth articulatory out."""
        return getattr(self, "_speech", None)

    def set_mouth_articulatory(self, control) -> None:
        """Push 7-d articulatory command to Unity FlyMouthActuator."""
        ch = getattr(self, "_speech", None)
        if ch is not None:
            ch.send_mouth(control)

    def agent_position(self) -> np.ndarray | None:
        """Latest fly world XYZ from Unity (RoutePathDebugChannel pose)."""
        ch = getattr(self, "_route_path", None)
        pose = getattr(ch, "last_pose", None) if ch is not None else None
        return None if pose is None else np.asarray(pose, dtype=np.float32).copy()

    def agent_yaw_degrees(self) -> float | None:
        """Latest fly yaw (Unity euler Y degrees) from the pose SideChannel."""
        ch = getattr(self, "_route_path", None)
        yaw = getattr(ch, "last_yaw_deg", None) if ch is not None else None
        return None if yaw is None else float(yaw)

    def close(self) -> None:
        if getattr(self, "_env", None) is not None:
            self._env.close()
            self._env = None  # type: ignore[assignment]

    def __enter__(self) -> UnityFlyEnv:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
