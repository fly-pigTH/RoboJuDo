"""SuperMimic / DynaMimic ONNX motion-tracking policy for RoboJuDo.

Loads an exported ``dyad-loco`` mimic bundle containing:
- ``manifest.json``: joint order, default pose, action scale/offset, history/goal layout,
  and (optionally) per-joint PD gains and effort limits.
- ``policy.onnx``: single-input ``obs`` -> single-output ``actions`` network with
  observation normalizer fused into the graph.
- ``motions.npz``: 50 Hz reference motion library (``joint_pos``, ``joint_vel``,
  ``root_quat_w`` in MuJoCo ``[w, x, y, z]`` order, ``motion_names``, ``motion_ends``).
- ``scene.zip`` (optional fallback): if an older ``manifest.json`` omits
  ``joint_stiffness`` / ``joint_damping`` / ``joint_effort_limits``, they are extracted
  directly from ``scene.xml`` via MuJoCo actuator-to-joint mapping (in exact SDK order).
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

from robojudo.policy import Policy, policy_registry
from robojudo.policy.policy_cfgs import SuperMimicPolicyCfg
from robojudo.tools.tool_cfgs import DoFConfig
from robojudo.utils.progress import ProgressBar

logger = logging.getLogger(__name__)


def _rotation_from_wxyz(quat_wxyz: np.ndarray) -> Rotation:
    """Convert MuJoCo ``[w, x, y, z]`` quaternion(s) to SciPy ``Rotation``."""
    arr = np.asarray(quat_wxyz, dtype=np.float64)
    return Rotation.from_quat(arr[..., [1, 2, 3, 0]])


def _extract_yaw_rad(rot: Rotation) -> float:
    """Extract heading yaw angle (rad) by projecting local +X onto world XY plane."""
    forward = rot.apply([1.0, 0.0, 0.0])
    return float(np.arctan2(forward[1], forward[0]))


def pack_term_major(history: np.ndarray, term_widths: list[int]) -> np.ndarray:
    """Convert ``(H, sum(w_i))`` frame-major sensor history into flat term-major vector."""
    if history.ndim != 2 or history.shape[1] != sum(term_widths):
        raise ValueError(
            f"Expected history of shape (H, {sum(term_widths)}), got {history.shape}"
        )
    splits = np.cumsum(term_widths[:-1])
    parts = np.split(history, splits, axis=-1)
    return np.concatenate([part.reshape(-1) for part in parts], axis=-1)


def extract_pd_from_scene_zip(
    scene_zip: Path,
    joint_names: list[str],
    *,
    joint_prefix: str = "robot/",
) -> tuple[list[float], list[float], list[float]]:
    """Extract SDK-ordered ``(stiffness, damping, effort_limits)`` from ``scene.zip``."""
    if not scene_zip.is_file():
        raise ValueError(
            f"manifest.json lacks PD gains and fallback scene archive not found: {scene_zip}"
        )
    with tempfile.TemporaryDirectory() as tmpdir:
        with zipfile.ZipFile(scene_zip) as archive:
            archive.extractall(tmpdir)
        candidates = list(Path(tmpdir).rglob("scene.xml"))
        if not candidates:
            raise ValueError(f"No scene.xml found inside {scene_zip}")
        model = mujoco.MjModel.from_xml_path(str(candidates[0]))

    stiffness: list[float] = []
    damping: list[float] = []
    effort_limits: list[float] = []
    for name in joint_names:
        full_name = f"{joint_prefix}{name}"
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, full_name)
        if jnt_id < 0:
            raise ValueError(f"Joint {full_name!r} not found in exported scene.xml")
        matches = np.flatnonzero(model.actuator_trnid[:, 0] == jnt_id)
        if len(matches) != 1:
            raise ValueError(
                f"Joint {full_name!r} must map to exactly 1 actuator, found {len(matches)}"
            )
        act_id = int(matches[0])
        kp = float(model.actuator_gainprm[act_id, 0])
        bias_pos = float(model.actuator_biasprm[act_id, 1])
        kd = float(-model.actuator_biasprm[act_id, 2])
        if not (np.isfinite(kp) and kp > 0.0) or not np.isclose(bias_pos, -kp, rtol=1e-5, atol=1e-6):
            raise ValueError(
                f"Actuator for {full_name!r} is not a stateless position-PD actuator "
                f"(gainprm[0]={kp}, biasprm[1]={bias_pos})"
            )
        if not (np.isfinite(kd) and kd >= 0.0):
            raise ValueError(f"Invalid damping kd={kd} for joint {full_name!r}")
        if not bool(model.actuator_forcelimited[act_id]):
            raise ValueError(f"Actuator for {full_name!r} must enable forcelimited")
        low, high = (
            float(model.actuator_forcerange[act_id, 0]),
            float(model.actuator_forcerange[act_id, 1]),
        )
        if not (np.isfinite(low) and np.isfinite(high)) or high <= 0.0 or not np.isclose(
            low, -high, rtol=1e-5, atol=1e-6
        ):
            raise ValueError(
                f"Actuator for {full_name!r} requires symmetric positive forcerange, "
                f"got [{low}, {high}]"
            )
        stiffness.append(kp)
        damping.append(kd)
        effort_limits.append(high)

    return stiffness, damping, effort_limits


def resolve_clip_index(motion_names: list[str], clip: int | str) -> int:
    """Resolve an integer index or clip name to a valid clip index."""
    if isinstance(clip, int):
        if clip < 0 or clip >= len(motion_names):
            raise ValueError(
                f"Clip index {clip} out of range for {len(motion_names)} motions: {motion_names}"
            )
        return clip
    if isinstance(clip, str):
        if clip in motion_names:
            return motion_names.index(clip)
        if clip.isdigit():
            return resolve_clip_index(motion_names, int(clip))
        raise ValueError(f"Unknown motion clip {clip!r}; available: {motion_names}")
    raise ValueError(f"Unsupported clip selector type: {type(clip).__name__}")


@policy_registry.register
class SuperMimicPolicy(Policy):
    """RoboJuDo Policy adapter for exported ``dyad-loco`` SuperMimic / DynaMimic bundles."""

    cfg_policy: SuperMimicPolicyCfg

    def __init__(self, cfg_policy: SuperMimicPolicyCfg, device: str = "cpu"):
        bundle_str = cfg_policy.bundle_dir or os.environ.get("SUPERMIMIC_BUNDLE", "")
        if not bundle_str:
            raise ValueError(
                "SuperMimicPolicyCfg.bundle_dir must be set (or provide SUPERMIMIC_BUNDLE env var)"
            )
        self.bundle_dir = Path(bundle_str).expanduser().resolve()
        manifest_path = self.bundle_dir / "manifest.json"
        onnx_path = self.bundle_dir / "policy.onnx"
        motions_path = self.bundle_dir / "motions.npz"
        for required in (manifest_path, onnx_path, motions_path):
            if not required.is_file():
                raise ValueError(f"Required SuperMimic bundle file missing: {required}")

        self.meta: dict[str, Any] = json.loads(manifest_path.read_text())
        if self.meta.get("task") != "g1_mimic":
            raise ValueError(
                f"Expected a g1_mimic bundle, got task={self.meta.get('task')!r}"
            )

        joint_names = list(self.meta["joint_names"])
        default_joint_pos = [float(x) for x in self.meta["default_joint_pos"]]
        action_scale = np.asarray(self.meta["action_scale"], dtype=np.float32)
        action_offset = np.asarray(self.meta["action_offset"], dtype=np.float32)
        n_joints = len(joint_names)
        if (
            len(default_joint_pos) != n_joints
            or action_scale.shape != (n_joints,)
            or action_offset.shape != (n_joints,)
        ):
            raise ValueError("Inconsistent joint vector dimensions in manifest.json")

        if (
            "joint_stiffness" in self.meta
            and "joint_damping" in self.meta
            and "joint_effort_limits" in self.meta
        ):
            stiffness = [float(x) for x in self.meta["joint_stiffness"]]
            damping = [float(x) for x in self.meta["joint_damping"]]
            effort_limits = [float(x) for x in self.meta["joint_effort_limits"]]
        else:
            logger.info(
                "[SuperMimicPolicy] Extracting SDK-ordered PD gains and effort limits from scene.zip"
            )
            stiffness, damping, effort_limits = extract_pd_from_scene_zip(
                self.bundle_dir / "scene.zip",
                joint_names,
                joint_prefix=cfg_policy.joint_prefix,
            )

        if not (
            len(stiffness) == n_joints
            and len(damping) == n_joints
            and len(effort_limits) == n_joints
        ):
            raise ValueError("PD gain / effort limit length mismatch with joint_names")

        control_dt = float(self.meta["control_dt"])
        if control_dt <= 0.0:
            raise ValueError(f"Invalid control_dt={control_dt}")
        freq = int(round(1.0 / control_dt))

        dof_cfg = DoFConfig(
            joint_names=joint_names,
            default_pos=default_joint_pos,
            stiffness=stiffness,
            damping=damping,
            torque_limits=effort_limits,
        )
        cfg_updated = cfg_policy.model_copy()
        cfg_updated.obs_dof = dof_cfg
        cfg_updated.action_dof = dof_cfg
        cfg_updated.freq = freq
        cfg_updated.history_length = int(self.meta.get("history_length", 1))
        cfg_updated.disable_autoload = True

        super().__init__(cfg_policy=cfg_updated, device="cpu")

        ort_device = cfg_policy.ort_device
        if ort_device == "cpu":
            providers = ["CPUExecutionProvider"]
        elif ort_device == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif ort_device == "tensorrt":
            providers = [
                "TensorrtExecutionProvider",
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ]
        else:
            raise ValueError(f"Unknown ort_device: {ort_device!r}")

        sess_options = ort.SessionOptions()
        self.session = ort.InferenceSession(str(onnx_path), sess_options, providers=providers)
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError(
                f"SuperMimicPolicy requires 1 ONNX input and 1 output, "
                f"got {len(inputs)} inputs and {len(outputs)} outputs"
            )
        self._input_name = inputs[0].name
        self._output_name = outputs[0].name

        self._history_length = int(self.meta.get("history_length", 1))
        self._term_widths = [
            int(w)
            for w in self.meta.get(
                "sensor_term_widths", [3, 3, n_joints, n_joints, n_joints]
            )
        ]
        self._goal_frames = int(self.meta["goal_frames"])
        self._goal_stride = int(self.meta["goal_stride"])
        expected_obs_dim = (
            self._history_length * sum(self._term_widths)
            + self._goal_frames * (2 * n_joints + 6)
        )
        onnx_obs_dim = inputs[0].shape[1]
        if isinstance(onnx_obs_dim, int) and onnx_obs_dim != expected_obs_dim:
            raise ValueError(
                f"ONNX input dimension {onnx_obs_dim} != expected {expected_obs_dim}"
            )
        onnx_act_dim = outputs[0].shape[1]
        if isinstance(onnx_act_dim, int) and onnx_act_dim != n_joints:
            raise ValueError(
                f"ONNX output dimension {onnx_act_dim} != num_joints {n_joints}"
            )

        self._action_scales = action_scale
        self._action_offset = action_offset
        self._offset_delta = (action_offset - self.default_pos.astype(np.float32)).astype(
            np.float32
        )
        self._align_heading = bool(cfg_policy.align_heading)

        # Load full motion archive so clips can be switched cleanly at runtime.
        with np.load(motions_path, allow_pickle=True) as archive:
            self._motion_ends = [int(x) for x in archive["motion_ends"]]
            self._motion_names = [str(x) for x in archive["motion_names"]]
            self._archive = {
                key: archive[key].copy()
                for key in (
                    "root_pos_w",
                    "root_quat_w",
                    "root_lin_vel_w",
                    "root_ang_vel_w",
                    "joint_pos",
                    "joint_vel",
                )
            }

        self._clip_idx = 0
        self._clip_name = ""
        self._clip: dict[str, np.ndarray] = {}
        self._clip_root_rot: Rotation = Rotation.identity()
        self._clip_len = 0
        self._start_frame = int(cfg_policy.start_frame)
        self._pbar: ProgressBar | None = None

        self.set_clip(cfg_policy.clip, start_frame=self._start_frame)
        self.reset()

        logger.info(
            f"[SuperMimicPolicy] Loaded bundle={self.bundle_dir.name}, "
            f"clip={self._clip_idx}:{self._clip_name} "
            f"(start={self._start_frame}, {self._clip_len} frames @ {self.freq} Hz), "
            f"H={self._history_length}, goal={self._goal_frames}x{self._goal_stride}, "
            f"obs_dim={expected_obs_dim}"
        )

    @property
    def clip_index(self) -> int:
        return self._clip_idx

    @property
    def clip_name(self) -> str:
        return self._clip_name

    @property
    def motion_names(self) -> list[str]:
        return list(self._motion_names)

    @property
    def clip_length(self) -> int:
        return self._clip_len

    @property
    def start_frame(self) -> int:
        return self._start_frame

    def set_clip(self, clip: int | str, *, start_frame: int = 0) -> None:
        """Select active reference motion clip by integer index or clip name."""
        idx = resolve_clip_index(self._motion_names, clip)
        start = 0 if idx == 0 else self._motion_ends[idx - 1]
        end = self._motion_ends[idx]
        if end <= start:
            raise ValueError(f"Empty motion slice [{start}, {end}) for clip {idx}")
        if start_frame < 0 or start + start_frame >= end - 1:
            raise ValueError(
                f"start_frame={start_frame} out of range for clip {self._motion_names[idx]} "
                f"(len={end - start})"
            )
        self._clip_idx = idx
        self._clip_name = self._motion_names[idx]
        self._start_frame = int(start_frame)
        self._clip = {k: v[start + self._start_frame : end].copy() for k, v in self._archive.items()}
        self._clip_root_rot = _rotation_from_wxyz(self._clip["root_quat_w"])
        self._clip_len = end - (start + self._start_frame)

    def get_clip_initial_state(self) -> dict[str, np.ndarray]:
        """Return frame-0 reference state for exact Sim2Sim environment spawning."""
        return {
            "root_pos_w": self._clip["root_pos_w"][0].copy(),
            "root_quat_w": self._clip["root_quat_w"][0].copy(),  # MuJoCo [w, x, y, z]
            "root_lin_vel_w": self._clip["root_lin_vel_w"][0].copy(),
            "root_ang_vel_w": self._clip["root_ang_vel_w"][0].copy(),
            "joint_pos": self._clip["joint_pos"][0].copy(),
            "joint_vel": self._clip["joint_vel"][0].copy(),
        }

    def reset(self) -> None:
        self._frame = 0
        self._history_ring: np.ndarray | None = None
        self.last_action = np.zeros(self.num_actions, dtype=np.float32)
        self._heading_offset: Rotation | None = None
        self._motion_done = False
        self._paused = False
        if self._pbar is not None:
            self._pbar.close()
        self._pbar = ProgressBar(
            f"SuperMimic[{self._clip_name}]", max(1, self._clip_len - 1)
        )

    def reset_alignment(self) -> None:
        """Recompute heading yaw offset on next observation (e.g., after reborn)."""
        self._heading_offset = None

    def post_step_callback(self, commands: list[str] | None = None) -> None:
        if not self._paused:
            if self._frame < self._clip_len - 1:
                self._frame += 1
            if self._frame >= self._clip_len - 1:
                self._frame = self._clip_len - 1
                self._motion_done = True
            if self._pbar is not None:
                self._pbar.set(self._frame)

        for command in commands or []:
            match command:
                case "[MOTION_RESET]":
                    self.reset()
                case "[MOTION_FADE_IN]":
                    self._paused = False
                case "[MOTION_FADE_OUT]":
                    self._paused = True
                case "[CLIP_NEXT]":
                    self.set_clip((self._clip_idx + 1) % len(self._motion_names))
                    logger.info(
                        f"[SuperMimicPolicy] Switched clip -> {self._clip_idx}:{self._clip_name}"
                    )
                    self.reset()
                case "[CLIP_PREV]":
                    self.set_clip((self._clip_idx - 1) % len(self._motion_names))
                    logger.info(
                        f"[SuperMimicPolicy] Switched clip -> {self._clip_idx}:{self._clip_name}"
                    )
                    self.reset()

    def _build_sensor_frame(
        self,
        rot_robot: Rotation,
        dof_pos: np.ndarray,
        dof_vel: np.ndarray,
        base_ang_vel: np.ndarray,
    ) -> np.ndarray:
        """Construct single-frame 93-D actor proprio vector in exact training order."""
        proj_gravity = rot_robot.inv().apply([0.0, 0.0, -1.0])
        return np.concatenate(
            (
                proj_gravity,
                base_ang_vel,
                dof_pos - self.default_dof_pos,
                dof_vel,
                self.last_action,
            )
        ).astype(np.float64)

    def get_observation(self, env_data, ctrl_data) -> tuple[np.ndarray, dict[str, Any]]:
        base_quat_xyzw = np.asarray(env_data.base_quat, dtype=np.float64)
        base_ang_vel = np.asarray(env_data.base_ang_vel, dtype=np.float64)
        dof_pos = np.asarray(env_data.dof_pos, dtype=np.float64)
        dof_vel = np.asarray(env_data.dof_vel, dtype=np.float64)

        rot_robot = Rotation.from_quat(base_quat_xyzw)

        # Compute pure-yaw heading alignment on first step after reset/reborn.
        if self._heading_offset is None:
            if self._align_heading:
                yaw_delta = _extract_yaw_rad(rot_robot) - _extract_yaw_rad(
                    self._clip_root_rot[0]
                )
                self._heading_offset = Rotation.from_euler("z", yaw_delta)
            else:
                self._heading_offset = Rotation.identity()

        curr = self._build_sensor_frame(rot_robot, dof_pos, dof_vel, base_ang_vel)
        if self._history_length > 1:
            if self._history_ring is None:
                self._history_ring = np.repeat(curr[None, :], self._history_length, axis=0)
            else:
                self._history_ring = np.concatenate(
                    (self._history_ring[1:], curr[None, :]), axis=0
                )
            obs_sensor = pack_term_major(self._history_ring, self._term_widths)
        else:
            obs_sensor = curr

        # First step after reset targets clip frame 1, matching training & mimic_replay.py.
        target_frame = min(self._frame + 1, self._clip_len - 1)
        frames = np.minimum(
            target_frame + np.arange(self._goal_frames) * self._goal_stride,
            self._clip_len - 1,
        )
        joints = np.concatenate(
            (self._clip["joint_pos"][frames], self._clip["joint_vel"][frames]),
            axis=-1,
        ).reshape(-1)
        ref_rot_aligned = self._heading_offset * self._clip_root_rot[frames]
        relative = (
            (rot_robot.inv() * ref_rot_aligned).as_matrix()[..., :2].reshape(-1)
        )

        obs = np.concatenate((obs_sensor, joints, relative)).astype(np.float32)
        extras = {
            "clip_index": self._clip_idx,
            "clip_name": self._clip_name,
            "frame": self._frame,
            "target_frame": target_frame,
            "CALLBACK": ["[MOTION_DONE]"] if self._motion_done else [],
        }
        return obs, extras

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        raw_action = np.asarray(
            self.session.run(
                [self._output_name], {self._input_name: obs[None].astype(np.float32)}
            )[0][0],
            dtype=np.float32,
        )
        if self.action_beta < 1.0:
            raw_action = (
                1.0 - self.action_beta
            ) * self.last_action + self.action_beta * raw_action
        self.last_action = raw_action.copy()

        processed = raw_action
        if self.action_clip is not None:
            processed = np.clip(processed, -self.action_clip, self.action_clip)
        # PolicyWrapper.get_pd_target adds self.default_pos, yielding action_offset + scale * raw.
        return processed * self._action_scales + self._offset_delta

    def get_init_dof_pos(self) -> np.ndarray:
        """Return clip frame 0 joint positions (matches default standing pose on trampoline clips)."""
        return self._clip["joint_pos"][0].astype(np.float32).copy()

    def verify_parity(self, *, atol: float = 2e-5, rtol: float = 2e-4) -> dict[str, float]:
        """Verify bit-level observation and action parity against ``bundle_dir/parity.npz``."""
        parity_path = self.bundle_dir / "parity.npz"
        if not parity_path.is_file():
            raise ValueError(f"Bundle does not contain parity.npz: {parity_path}")
        saved_clip = self._clip_idx
        saved_start = self._start_frame
        try:
            self.set_clip(0, start_frame=0)
            self.reset()
            parity = np.load(parity_path)
            expected_obs = parity["observation"][0]
            expected_action = parity["action"][0]

            init = self.get_clip_initial_state()
            limits = np.asarray(self.meta["soft_joint_pos_limits"], dtype=np.float64)
            q0 = np.clip(init["joint_pos"], limits[:, 0], limits[:, 1])
            dq0 = init["joint_vel"]
            root_rot = _rotation_from_wxyz(init["root_quat_w"])
            ang_vel_b = root_rot.inv().apply(init["root_ang_vel_w"])

            from box import Box

            env_data = Box(
                {
                    "dof_pos": q0.astype(np.float32),
                    "dof_vel": dq0.astype(np.float32),
                    "base_quat": root_rot.as_quat().astype(np.float32),  # xyzw
                    "base_ang_vel": ang_vel_b.astype(np.float32),
                }
            )
            actual_obs, _ = self.get_observation(env_data, Box({}))
            _ = self.get_action(actual_obs)
            actual_raw_action = self.last_action.copy()

            obs_max_err = float(np.max(np.abs(actual_obs - expected_obs)))
            act_max_err = float(np.max(np.abs(actual_raw_action - expected_action)))
            np.testing.assert_allclose(actual_obs, expected_obs, atol=atol, rtol=rtol)
            np.testing.assert_allclose(actual_raw_action, expected_action, atol=atol, rtol=rtol)
            return {"obs_max_abs_err": obs_max_err, "action_max_abs_err": act_max_err}
        finally:
            self.set_clip(saved_clip, start_frame=saved_start)
            self.reset()
