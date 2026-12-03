"""MuJoCo environment adapter for exported ``dyad-loco`` trampoline bundles.

Unlike stock :class:`MujocoEnv`, which slices ``data.qpos[-num_dofs:]`` and assumes
SDK-ordered ``<motor>`` actuators, this environment loads ``scene.zip`` from an exported
``dyad-loco`` bundle (e.g. G1 on an elastic ``<flex>`` + 420-tendon trampoline) and
indexes robot joints and position-PD actuators explicitly by joint name.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from robojudo.environment import Environment, env_registry
from robojudo.environment.env_cfgs import TrampolineMujocoEnvCfg
from robojudo.environment.utils.mujoco_viz import MujocoVisualizer
from robojudo.policy.supermimic_policy import resolve_clip_index
from robojudo.utils.util_func import quat_rotate_inverse_np, quatToEuler

logger = logging.getLogger(__name__)


@env_registry.register
class TrampolineMujocoEnv(Environment):
    """RoboJuDo MuJoCo environment running an exported ``dyad-loco`` scene (trampoline or flat)."""

    cfg_env: TrampolineMujocoEnvCfg

    def __init__(self, cfg_env: TrampolineMujocoEnvCfg, device: str = "cpu"):
        super().__init__(cfg_env=cfg_env, device=device)

        bundle_str = cfg_env.bundle_dir or os.environ.get("SUPERMIMIC_BUNDLE", "")
        if not bundle_str:
            raise ValueError(
                "TrampolineMujocoEnvCfg.bundle_dir must be set (or set SUPERMIMIC_BUNDLE)"
            )
        self.bundle_dir = Path(bundle_str).expanduser().resolve()
        manifest_path = self.bundle_dir / "manifest.json"
        scene_zip_path = self.bundle_dir / "scene.zip"
        motions_path = self.bundle_dir / "motions.npz"
        for required in (manifest_path, scene_zip_path, motions_path):
            if not required.is_file():
                raise ValueError(f"Required bundle file missing: {required}")

        self.meta: dict[str, Any] = json.loads(manifest_path.read_text())
        self._tmpdir = tempfile.TemporaryDirectory(prefix="robojudo_trampoline_")
        with zipfile.ZipFile(scene_zip_path) as archive:
            archive.extractall(self._tmpdir.name)
        scene_candidates = list(Path(self._tmpdir.name).rglob("scene.xml"))
        if not scene_candidates:
            raise ValueError(f"No scene.xml found in {scene_zip_path}")

        self.model = mujoco.MjModel.from_xml_path(str(scene_candidates[0]))
        for key, value in self.meta.get("mujoco_options", {}).items():
            if isinstance(value, list):
                getattr(self.model.opt, key)[:] = value
            else:
                setattr(self.model.opt, key, value)

        self.sim_duration = cfg_env.sim_duration
        self.sim_dt = float(self.model.opt.timestep)
        self.sim_decimation = int(self.meta["decimation"])
        self.control_dt = self.sim_dt * self.sim_decimation
        if not np.isclose(self.control_dt, float(self.meta["control_dt"]), rtol=1e-5, atol=1e-6):
            raise ValueError(
                f"Inconsistent control_dt: {self.sim_dt} * {self.sim_decimation} != "
                f"{self.meta['control_dt']}"
            )

        self.data = mujoco.MjData(self.model)

        # Map robot joints and actuators explicitly by name so trampoline DOFs are isolated.
        prefix = cfg_env.joint_prefix
        joint_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{name}")
            for name in self.dof_cfg.joint_names
        ]
        if min(joint_ids) < 0:
            missing = [
                f"{prefix}{name}"
                for name, jid in zip(self.dof_cfg.joint_names, joint_ids, strict=True)
                if jid < 0
            ]
            raise ValueError(f"Robot joints missing from scene.xml: {missing}")

        self._joint_ids = np.asarray(joint_ids, dtype=np.int32)
        self._qa = self.model.jnt_qposadr[self._joint_ids]
        self._va = self.model.jnt_dofadr[self._joint_ids]

        actuators: list[int] = []
        for name, jid in zip(self.dof_cfg.joint_names, joint_ids, strict=True):
            matches = np.flatnonzero(self.model.actuator_trnid[:, 0] == jid)
            if len(matches) != 1:
                raise ValueError(
                    f"Joint {prefix}{name} expected 1 actuator, found {len(matches)}"
                )
            actuators.append(int(matches[0]))
        self._actuators = np.asarray(actuators, dtype=np.int32)
        self._is_position_pd = bool(
            np.all(self.model.actuator_gainprm[self._actuators, 0] > 0.0)
            and np.allclose(
                self.model.actuator_biasprm[self._actuators, 1],
                -self.model.actuator_gainprm[self._actuators, 0],
            )
        )

        free_joints = np.flatnonzero(self.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if len(free_joints) != 1:
            raise ValueError(
                f"Expected exactly 1 floating robot freejoint, found {len(free_joints)}"
            )
        self._qroot = int(self.model.jnt_qposadr[free_joints[0]])
        self._vroot = int(self.model.jnt_dofadr[free_joints[0]])

        # Cache initial state per clip from motions.npz for clean spawn/reborn.
        self._plugin_meta = self.meta.get("terrain_plugin")
        self._surface_z = (
            float(self._plugin_meta["config"].get("surface_z", 0.0))
            if self._plugin_meta is not None
            else 0.0
        )
        self._skin_radius = (
            float(self._plugin_meta["config"].get("skin_radius", 0.03))
            if self._plugin_meta is not None
            else 0.0
        )
        self._soft_limits = np.asarray(self.meta["soft_joint_pos_limits"], dtype=np.float64)

        with np.load(motions_path, allow_pickle=True) as archive:
            self._motion_names = [str(x) for x in archive["motion_names"]]
            self._motion_ends = [int(x) for x in archive["motion_ends"]]
            self._motion_archive = {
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

        self._clip_idx = resolve_clip_index(self._motion_names, cfg_env.clip)
        self._start_frame = int(cfg_env.start_frame)
        self.random_heading = cfg_env.random_heading
        self.headless = bool(cfg_env.headless)
        self.viewer = None

        self.reborn()

        if not self.headless:
            import mujoco_viewer

            self.viewer = mujoco_viewer.MujocoViewer(
                self.model,
                self.data,
                width=1280,
                height=900,
                hide_menus=True,
                diable_key_callbacks=True,
            )
            self.viewer.cam.distance = 3.4
            self.viewer.cam.elevation = -14.0
            self.viewer.cam.azimuth = 135.0
            if cfg_env.visualize_extras:
                self.visualizer = MujocoVisualizer(self.viewer)

        self.last_time = time.time()
        self.update()

    def set_clip(self, clip: int | str, *, start_frame: int = 0) -> None:
        """Select which clip and start frame are used on ``reborn()``."""
        self._clip_idx = resolve_clip_index(self._motion_names, clip)
        self._start_frame = int(start_frame)

    def _get_clip_start_state(self) -> dict[str, np.ndarray]:
        s = 0 if self._clip_idx == 0 else self._motion_ends[self._clip_idx - 1]
        e = self._motion_ends[self._clip_idx]
        if self._start_frame < 0 or s + self._start_frame >= e - 1:
            raise ValueError(
                f"start_frame={self._start_frame} out of range for clip "
                f"{self._motion_names[self._clip_idx]} (len={e - s})"
            )
        f = s + self._start_frame
        return {key: val[f].copy() for key, val in self._motion_archive.items()}

    def _apply_random_heading(self) -> None:
        if not self.random_heading:
            return
        yaw = float(np.random.uniform(0.0, 2.0 * np.pi))
        rot_yaw = Rotation.from_euler("z", yaw)
        q_cur = self.data.qpos[self._qroot + 3 : self._qroot + 7].copy()  # wxyz
        rot_new = rot_yaw * Rotation.from_quat(q_cur[[1, 2, 3, 0]])
        self.data.qpos[self._qroot + 3 : self._qroot + 7] = rot_new.as_quat()[[3, 0, 1, 2]]

    def reborn(self, init_qpos=None) -> None:
        mujoco.mj_resetData(self.model, self.data)
        if init_qpos is not None:
            self.data.qpos[self._qroot : self._qroot + 7] = init_qpos
        else:
            init = self._get_clip_start_state()
            start_pos = init["root_pos_w"].copy()
            if self._plugin_meta is not None:
                start_pos[:2] = 0.0
                start_pos[2] += self._surface_z
            self.data.qpos[self._qroot : self._qroot + 3] = start_pos
            self.data.qpos[self._qroot + 3 : self._qroot + 7] = init["root_quat_w"]
            self.data.qpos[self._qa] = np.clip(
                init["joint_pos"], self._soft_limits[:, 0], self._soft_limits[:, 1]
            )
            self.data.qvel[self._va] = init["joint_vel"]
            self.data.qvel[self._vroot : self._vroot + 3] = init["root_lin_vel_w"]
            rot0 = Rotation.from_quat(init["root_quat_w"][[1, 2, 3, 0]])
            self.data.qvel[self._vroot + 3 : self._vroot + 6] = rot0.inv().apply(
                init["root_ang_vel_w"]
            )
            self._apply_random_heading()
        mujoco.mj_forward(self.model, self.data)

    def reset(self) -> None:
        if self.born_place_align:
            self.born_place_align = False
            self.update()
            self.born_place_align = True
            self.set_born_place()
            self.update()

    def set_gains(self, stiffness, damping) -> None:
        if len(stiffness) != self.num_dofs or len(damping) != self.num_dofs:
            raise ValueError("stiffness/damping lengths must match num_dofs")
        self.stiffness = np.asarray(stiffness, dtype=np.float64)
        self.damping = np.asarray(damping, dtype=np.float64)
        if hasattr(self, "model") and self._is_position_pd:
            self.model.actuator_gainprm[self._actuators, 0] = self.stiffness
            self.model.actuator_biasprm[self._actuators, 1] = -self.stiffness
            self.model.actuator_biasprm[self._actuators, 2] = -self.damping
            if self.torque_limits is not None and len(self.torque_limits) == self.num_dofs:
                limits = np.asarray(self.torque_limits, dtype=np.float64)
                self.model.actuator_forcerange[self._actuators, 0] = -limits
                self.model.actuator_forcerange[self._actuators, 1] = limits

    def self_check(self) -> None:
        pass

    def set_born_place(self, quat: np.ndarray | None = None, pos: np.ndarray | None = None) -> None:
        quat_ = self.base_quat if quat is None else quat
        pos_ = self.base_pos if pos is None else pos
        super().set_born_place(quat_, pos_)

    def get_trampoline_sag_m(self) -> float:
        """Return current maximum vertical trampoline membrane depression in meters."""
        if self._plugin_meta is None or self.model.nflex == 0:
            return 0.0
        rest_z = self._surface_z - self._skin_radius
        min_z = float(np.min(self.data.flexvert_xpos[:, 2]))
        return max(0.0, rest_z - min_z)

    def update(self, simple: bool = False) -> None:
        self._dof_pos = self.data.qpos[self._qa].astype(np.float32).copy()
        self._dof_vel = self.data.qvel[self._va].astype(np.float32).copy()
        if simple:
            return

        quat_wxyz = self.data.qpos[self._qroot + 3 : self._qroot + 7].astype(np.float32)
        quat = quat_wxyz[[1, 2, 3, 0]]  # RoboJuDo convention: [x, y, z, w]
        ang_vel = self.data.qvel[self._vroot + 3 : self._vroot + 6].astype(np.float32)
        base_pos = self.data.qpos[self._qroot : self._qroot + 3].astype(np.float32)
        lin_vel_w = self.data.qvel[self._vroot : self._vroot + 3].astype(np.float32)

        if self.born_place_align:
            quat, base_pos = self.base_align.align_transform(quat, base_pos)

        lin_vel = quat_rotate_inverse_np(quat, lin_vel_w)
        rpy = quatToEuler(quat)

        self._base_rpy = rpy.copy()
        self._base_quat = quat.copy()
        self._base_ang_vel = ang_vel.copy()
        self._base_pos = base_pos.copy()
        self._base_lin_vel = lin_vel.copy()

        if self.update_with_fk and self.kinematics is not None:
            fk_info = self.fk()
            self._fk_info = fk_info.copy()
            self._torso_ang_vel = fk_info[self._torso_name]["ang_vel"]
            self._torso_quat = fk_info[self._torso_name]["quat"]
            self._torso_pos = fk_info[self._torso_name]["pos"]

    def step(self, pd_target, hand_pose=None) -> None:
        if len(pd_target) != self.num_dofs:
            raise ValueError(
                f"pd_target length {len(pd_target)} does not match env num_dofs {self.num_dofs}"
            )
        pd_target = np.asarray(pd_target, dtype=np.float64)

        if self.viewer is not None:
            self.viewer.cam.lookat = self.data.qpos[self._qroot : self._qroot + 3].astype(
                np.float32
            )
            if self.viewer.is_alive:
                self.viewer.render()

        if self._is_position_pd:
            self.data.ctrl[self._actuators] = pd_target
            for _ in range(self.sim_decimation):
                mujoco.mj_step(self.model, self.data)
        else:
            for _ in range(self.sim_decimation):
                torque = (pd_target - self.dof_pos) * self.stiffness - self.dof_vel * self.damping
                torque = np.clip(torque, -self.torque_limits, self.torque_limits)
                self.data.ctrl[self._actuators] = torque
                mujoco.mj_step(self.model, self.data)
                self.update(simple=True)
        self.update(simple=False)

    def shutdown(self) -> None:
        if self.viewer is not None and self.viewer.is_alive:
            self.viewer.close()
        if hasattr(self, "_tmpdir") and self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
