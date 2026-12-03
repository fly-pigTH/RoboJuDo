"""Unit and Sim2Sim integration tests for SuperMimicPolicy and TrampolineMujocoEnv."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from box import Box
from scipy.spatial.transform import Rotation

from robojudo.config.config_manager import ConfigManager
from robojudo.config.g1.policy.g1_supermimic_policy_cfg import G1SuperMimicPolicyCfg
from robojudo.pipeline.rl_pipeline import RlPipeline
from robojudo.policy.supermimic_policy import SuperMimicPolicy, pack_term_major, resolve_clip_index


def _bundle_path() -> Path | None:
    env_val = os.environ.get("SUPERMIMIC_BUNDLE", "")
    if env_val:
        p = Path(env_val).expanduser()
        if p.is_dir():
            return p
    return None


def _stage2_bundle_path() -> Path | None:
    env_val = os.environ.get("STAGE2_BUNDLE", "")
    if env_val:
        p = Path(env_val).expanduser()
        if p.is_dir():
            return p
    return None


def test_pack_term_major_and_clip_resolver():
    hist = np.arange(2 * 5, dtype=np.float32).reshape(2, 5)
    packed = pack_term_major(hist, [2, 3])
    expected = np.array([0, 1, 5, 6, 2, 3, 4, 7, 8, 9], dtype=np.float32)
    np.testing.assert_array_equal(packed, expected)

    names = ["seat_drop", "straddle_jump", "swivel_hips", "tuck_jump"]
    assert resolve_clip_index(names, 2) == 2
    assert resolve_clip_index(names, "swivel_hips") == 2
    assert resolve_clip_index(names, "1") == 1
    with pytest.raises(ValueError, match="out of range"):
        resolve_clip_index(names, 4)
    with pytest.raises(ValueError, match="Unknown motion clip"):
        resolve_clip_index(names, "backflip")


@pytest.mark.skipif(_bundle_path() is None, reason="SUPERMIMIC_BUNDLE not set")
def test_supermimic_parity_and_manifest_pd_override(tmp_path):
    bundle = _bundle_path()
    assert bundle is not None

    # 1. Verify loading bundle with scene.zip PD fallback + bit-level parity.npz check.
    policy = SuperMimicPolicy(G1SuperMimicPolicyCfg(bundle_dir=str(bundle), clip="seat_drop"))
    parity = policy.verify_parity(atol=2e-5, rtol=2e-4)
    assert parity["obs_max_abs_err"] < 1e-6
    assert parity["action_max_abs_err"] < 1e-5
    assert policy.freq == 50
    assert policy.num_dofs == 29
    # Verify exact SDK-ordered G1 PD gains (hip_pitch=40.179, hip_roll=99.098, ankle=28.501, wrist=16.778).
    kp = policy.cfg_action_dof.stiffness
    kd = policy.cfg_action_dof.damping
    limits = policy.cfg_action_dof.torque_limits
    assert kp is not None and kd is not None and limits is not None
    assert kp[0] == pytest.approx(40.1792, rel=1e-4)
    assert kp[1] == pytest.approx(99.0984, rel=1e-4)
    assert kp[4] == pytest.approx(28.5012, rel=1e-4)
    assert kp[20] == pytest.approx(16.7783, rel=1e-4)
    assert limits[0] == pytest.approx(88.0)
    assert limits[1] == pytest.approx(139.0)
    assert limits[20] == pytest.approx(5.0)

    # 2. Verify direct manifest.json PD metadata path without needing scene.zip.
    slim_bundle = tmp_path / "slim_bundle"
    slim_bundle.mkdir()
    for fname in ("policy.onnx", "motions.npz", "parity.npz"):
        shutil.copy2(bundle / fname, slim_bundle / fname)
    meta = json.loads((bundle / "manifest.json").read_text())
    meta["joint_stiffness"] = list(kp)
    meta["joint_damping"] = list(kd)
    meta["joint_effort_limits"] = list(limits)
    (slim_bundle / "manifest.json").write_text(json.dumps(meta))
    policy_direct = SuperMimicPolicy(G1SuperMimicPolicyCfg(bundle_dir=str(slim_bundle), clip=0))
    parity2 = policy_direct.verify_parity(atol=2e-5, rtol=2e-4)
    assert parity2["obs_max_abs_err"] < 1e-6
    assert parity2["action_max_abs_err"] < 1e-5


@pytest.mark.skipif(_bundle_path() is None, reason="SUPERMIMIC_BUNDLE not set")
@pytest.mark.parametrize("yaw_deg", [0.0, 90.0, -135.0, 180.0])
def test_supermimic_heading_alignment_invariance(yaw_deg):
    bundle = _bundle_path()
    assert bundle is not None

    policy = SuperMimicPolicy(G1SuperMimicPolicyCfg(bundle_dir=str(bundle), clip="swivel_hips"))
    init = policy.get_clip_initial_state()
    base_rot = Rotation.from_quat(init["root_quat_w"][[1, 2, 3, 0]])
    ang_vel_b = base_rot.inv().apply(init["root_ang_vel_w"]).astype(np.float32)

    def eval_at_yaw(deg: float) -> tuple[np.ndarray, np.ndarray]:
        policy.reset()
        rot = Rotation.from_euler("z", deg, degrees=True) * base_rot
        env_data = Box(
            {
                "dof_pos": init["joint_pos"].astype(np.float32),
                "dof_vel": init["joint_vel"].astype(np.float32),
                "base_quat": rot.as_quat().astype(np.float32),
                "base_ang_vel": ang_vel_b,
            }
        )
        obs, _ = policy.get_observation(env_data, Box({}))
        act = policy.get_action(obs)
        return obs, act

    obs0, act0 = eval_at_yaw(0.0)
    obs_y, act_y = eval_at_yaw(yaw_deg)
    np.testing.assert_allclose(obs_y, obs0, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(act_y, act0, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(_bundle_path() is None, reason="SUPERMIMIC_BUNDLE not set")
@pytest.mark.parametrize("clip_name", ["seat_drop", "straddle_jump", "swivel_hips", "tuck_jump"])
def test_robojudo_trampoline_closed_loop_completion(clip_name):
    bundle = _bundle_path()
    assert bundle is not None

    cfg = ConfigManager("g1_supermimic_trampoline").get_cfg()
    cfg.policy.bundle_dir = str(bundle)
    cfg.policy.clip = clip_name
    cfg.env.bundle_dir = str(bundle)
    cfg.env.clip = clip_name
    cfg.env.headless = True
    cfg.ctrl = []

    pipeline = RlPipeline(cfg)
    try:
        inner = pipeline._inner_policy()
        total_steps = inner.clip_length - 1
        for step_idx in range(total_steps):
            pipeline.step()
            if clip_name == "seat_drop" and step_idx == 0:
                tp = np.load(bundle / "transition_parity.npz")
                np.testing.assert_allclose(pipeline.env.data.qpos, tp["qpos"], atol=2e-3, rtol=2e-3)
                np.testing.assert_allclose(pipeline.env.data.qvel, tp["qvel"], atol=5e-2, rtol=5e-2)
        assert inner._motion_done
        assert np.isfinite(pipeline.env.data.qpos).all()
        g_b = Rotation.from_quat(pipeline.env.base_quat).inv().apply([0.0, 0.0, -1.0])
        final_tilt_deg = float(np.degrees(np.arccos(np.clip(-g_b[2], -1.0, 1.0))))
        assert final_tilt_deg < 20.0, f"{clip_name} landed tilted at {final_tilt_deg:.1f} deg"
        assert float(pipeline.env.base_pos[2]) > 0.45
    finally:
        pipeline.env.shutdown()


@pytest.mark.skipif(_bundle_path() is None, reason="SUPERMIMIC_BUNDLE not set")
def test_robojudo_locomimic_pipeline_instantiation():
    from robojudo.pipeline.rl_loco_mimic_pipeline import RlLocoMimicPipeline

    bundle = _bundle_path()
    assert bundle is not None

    cfg = ConfigManager("g1_locomimic_supermimic").get_cfg()
    cfg.env.bundle_dir = str(bundle)
    cfg.env.headless = True
    cfg.ctrl = []
    for p in cfg.mimic_policies:
        p.bundle_dir = str(bundle)

    pipeline = RlLocoMimicPipeline(cfg)
    try:
        assert len(pipeline.policy_manager.policies) == 5  # 1 loco + 4 trampoline clips
        pipeline.step()
        assert np.isfinite(pipeline.env.data.qpos).all()
    finally:
        pipeline.env.shutdown()


@pytest.mark.skipif(_bundle_path() is None, reason="SUPERMIMIC_BUNDLE not set")
def test_supermimic_start_frame_and_parity_preservation():
    bundle = _bundle_path()
    assert bundle is not None

    base = SuperMimicPolicy(G1SuperMimicPolicyCfg(bundle_dir=str(bundle), clip="tuck_jump"))
    full_len = base.clip_length
    offset = 25
    sliced = SuperMimicPolicy(
        G1SuperMimicPolicyCfg(bundle_dir=str(bundle), clip="tuck_jump", start_frame=offset)
    )
    assert sliced.start_frame == offset
    assert sliced.clip_length == full_len - offset

    parity = sliced.verify_parity(atol=2e-5, rtol=2e-4)
    assert parity["obs_max_abs_err"] < 1e-6
    assert parity["action_max_abs_err"] < 1e-5
    assert sliced.clip_name == "tuck_jump"
    assert sliced.start_frame == offset
    assert sliced.clip_length == full_len - offset

    with pytest.raises(ValueError, match="out of range"):
        sliced.set_clip("tuck_jump", start_frame=-1)
    with pytest.raises(ValueError, match="out of range"):
        sliced.set_clip("tuck_jump", start_frame=full_len - 1)


@pytest.mark.skipif(_stage2_bundle_path() is None, reason="STAGE2_BUNDLE not set")
def test_stage2_h1_fall_and_get_up_trampoline_sim2sim():
    bundle = _stage2_bundle_path()
    assert bundle is not None

    cfg = ConfigManager("g1_supermimic_trampoline").get_cfg()
    cfg.policy.bundle_dir = str(bundle)
    cfg.policy.clip = "fallAndGetUp3_subject1"
    cfg.policy.start_frame = 3200
    cfg.env.bundle_dir = str(bundle)
    cfg.env.clip = "fallAndGetUp3_subject1"
    cfg.env.start_frame = 3200
    cfg.env.headless = True
    cfg.ctrl = []

    pipeline = RlPipeline(cfg)
    try:
        inner = pipeline._inner_policy()
        parity = inner.verify_parity(atol=2e-5, rtol=2e-4)
        assert parity["obs_max_abs_err"] < 1e-6
        assert parity["action_max_abs_err"] < 1e-5
        assert inner.clip_name == "fallAndGetUp3_subject1"
        assert inner.start_frame == 3200

        min_z = float("inf")
        max_sag = 0.0
        max_tilt = 0.0
        for _ in range(320):  # 6.4s covers one full fall-to-prone + stand-up cycle on trampoline
            pipeline.step()
            min_z = min(min_z, float(pipeline.env.base_pos[2]))
            max_sag = max(max_sag, float(pipeline.env.get_trampoline_sag_m()))
            g_b = Rotation.from_quat(pipeline.env.base_quat).inv().apply([0.0, 0.0, -1.0])
            max_tilt = max(max_tilt, float(np.degrees(np.arccos(np.clip(-g_b[2], -1.0, 1.0)))))

        assert np.isfinite(pipeline.env.data.qpos).all()
        assert max_sag > 0.05  # confirms elastic trampoline depression
        assert min_z < 0.35 and max_tilt > 55.0  # confirms deep fall phase
        assert float(pipeline.env.base_pos[2]) > 0.65  # confirms standing recovery
    finally:
        pipeline.env.shutdown()
