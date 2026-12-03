"""Run a SuperMimic / DynaMimic ONNX bundle in RoboJuDo (interactive or headless video).

Usage::

    # Interactive MuJoCo viewer on elastic trampoline
    python scripts/run_supermimic_pipeline.py -c g1_supermimic_trampoline \\
        --bundle /path/to/g1_trampoline_demo_two_level_h4_30k_onnx --clip seat_drop

    # Headless parity check + MP4 recording on elastic trampoline
    python scripts/run_supermimic_pipeline.py -c g1_supermimic_trampoline \\
        --bundle /path/to/g1_trampoline_demo_two_level_h4_30k_onnx --clip seat_drop \\
        --headless --verify-parity --video /tmp/robojudo_seat_drop.mp4

    # Stock RoboJuDo flat MuJoCo viewer
    python scripts/run_supermimic_pipeline.py -c g1_supermimic_flat \\
        --bundle /path/to/g1_trampoline_demo_two_level_h4_30k_onnx --clip tuck_jump
"""

from __future__ import annotations

import os
import platform

if platform.machine().startswith("aarch64"):
    os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import json
import logging
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

import robojudo.pipeline
from robojudo.config.config_manager import ConfigManager
from robojudo.pipeline.pipeline_cfgs import RlPipelineCfg
from robojudo.pipeline.rl_pipeline import RlPipeline

logger = logging.getLogger("robojudo")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a SuperMimic/DynaMimic bundle in RoboJuDo")
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default="g1_supermimic_trampoline",
        help="Registered RoboJuDo config name",
    )
    parser.add_argument(
        "--bundle",
        type=str,
        default=None,
        help="Path to exported dyad-loco mimic bundle (overrides SUPERMIMIC_BUNDLE)",
    )
    parser.add_argument(
        "--clip",
        type=str,
        default=None,
        help="Clip index or name (e.g. seat_drop, straddle_jump, swivel_hips, tuck_jump)",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=None,
        help="Optional starting frame offset within the clip (default: 0)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without interactive GLFW viewer or keyboard listener",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=None,
        help="Maximum rollout duration in seconds (default: full clip in --headless, infinite in GUI)",
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Optional MP4 output path rendered from RoboJuDo's live MuJoCo state",
    )
    parser.add_argument(
        "--keyframes-dir",
        type=str,
        default=None,
        help="Optional directory to save contact sheet / keyframe PNGs",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Offscreen video width",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Offscreen video height",
    )
    parser.add_argument(
        "--camera-azimuth",
        type=float,
        default=135.0,
        help="Offscreen camera azimuth (deg)",
    )
    parser.add_argument(
        "--camera-elevation",
        type=float,
        default=-14.0,
        help="Offscreen camera elevation (deg)",
    )
    parser.add_argument(
        "--camera-distance",
        type=float,
        default=3.2,
        help="Offscreen camera distance (m)",
    )
    parser.add_argument(
        "--verify-parity",
        action="store_true",
        help="Run offline parity check against bundle parity.npz before stepping",
    )
    parser.add_argument(
        "--random-heading",
        action="store_true",
        help="Randomize initial robot yaw heading in simulation",
    )
    parser.add_argument(
        "--flat-spawn-from-clip",
        action="store_true",
        help="When using stock flat MujocoEnv, spawn qpos/qvel from clip frame 0",
    )
    parser.add_argument(
        "--summary-json",
        type=str,
        default=None,
        help="Optional JSON path to dump rollout metrics",
    )
    return parser.parse_args()


def _annotate_hud(
    rgb: np.ndarray,
    *,
    config_name: str,
    clip_name: str,
    step_idx: int,
    total_steps: int,
    elapsed_s: float,
    pelvis_z_m: float,
    bed_sag_m: float,
    tilt_deg: float,
    mode: str,
) -> np.ndarray:
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img, "RGBA")
    bar_h = 54
    draw.rectangle([(0, 0), (img.width, bar_h)], fill=(14, 18, 26, 200))
    line1 = f"RoboJuDo [{config_name}]  |  SuperMimicPolicy  |  clip: {clip_name}  ({mode})"
    line2 = (
        f"t={elapsed_s:5.2f}s  step={step_idx:3d}/{total_steps:3d}  "
        f"pelvis_z={pelvis_z_m:5.3f}m  bed_sag={bed_sag_m * 100.0:5.1f}cm  "
        f"tilt={tilt_deg:4.1f}deg"
    )
    draw.text((16, 8), line1, fill=(242, 246, 255, 255))
    draw.text((16, 30), line2, fill=(140, 215, 255, 255))
    return np.asarray(img)


def _save_contact_sheet(frames: list[np.ndarray], out_path: Path, cols: int = 4) -> None:
    if not frames:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames[0].shape
    tile_w = 480
    tile_h = int(round(h * (tile_w / w)))
    rows = (len(frames) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), color=(18, 20, 26))
    for i, frame in enumerate(frames):
        r, c = divmod(i, cols)
        tile = Image.fromarray(frame).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        sheet.paste(tile, (c * tile_w, r * tile_h))
    sheet.save(out_path)


def main() -> None:
    args = parse_args()
    logger.info(f"Using config: {args.config}")
    cfg: RlPipelineCfg = ConfigManager(config_name=args.config).get_cfg()

    bundle_dir = args.bundle or os.environ.get("SUPERMIMIC_BUNDLE", "")
    if bundle_dir:
        if hasattr(cfg.policy, "bundle_dir"):
            cfg.policy.bundle_dir = bundle_dir
        if hasattr(cfg.env, "bundle_dir"):
            cfg.env.bundle_dir = bundle_dir

    if args.clip is not None:
        clip_val: int | str = int(args.clip) if args.clip.isdigit() else args.clip
        if hasattr(cfg.policy, "clip"):
            cfg.policy.clip = clip_val
        if hasattr(cfg.env, "clip"):
            cfg.env.clip = clip_val

    if args.start_frame is not None:
        if hasattr(cfg.policy, "start_frame"):
            cfg.policy.start_frame = args.start_frame
        if hasattr(cfg.env, "start_frame"):
            cfg.env.start_frame = args.start_frame

    if args.random_heading and hasattr(cfg.env, "random_heading"):
        cfg.env.random_heading = True

    if args.headless:
        if hasattr(cfg.env, "headless"):
            cfg.env.headless = True
        cfg.ctrl = []
        cfg.run_fullspeed = True

    pipeline_class: type[RlPipeline] = getattr(robojudo.pipeline, cfg.pipeline_type)
    pipeline = pipeline_class(cfg=cfg)
    inner_policy = pipeline._inner_policy()

    if args.verify_parity and hasattr(inner_policy, "verify_parity"):
        parity = inner_policy.verify_parity()
        logger.info(
            f"[Parity OK] obs_max_abs_err={parity['obs_max_abs_err']:.3e}, "
            f"action_max_abs_err={parity['action_max_abs_err']:.3e}"
        )

    if args.flat_spawn_from_clip and hasattr(pipeline.env, "model") and not hasattr(
        pipeline.env, "_qa"
    ):
        # Align stock flat MujocoEnv starting pose to clip start_frame for apples-to-apples test.
        init = inner_policy.get_clip_initial_state()
        limits = np.asarray(inner_policy.meta["soft_joint_pos_limits"], dtype=np.float64)
        pipeline.env.data.qpos[0:3] = [0.0, 0.0, float(init["root_pos_w"][2])]
        pipeline.env.data.qpos[3:7] = init["root_quat_w"]
        pipeline.env.data.qpos[-pipeline.env.num_dofs :] = np.clip(
            init["joint_pos"], limits[:, 0], limits[:, 1]
        )
        pipeline.env.data.qvel[:] = 0.0
        pipeline.env.data.qvel[0:3] = init["root_lin_vel_w"]
        rot0 = Rotation.from_quat(init["root_quat_w"][[1, 2, 3, 0]])
        pipeline.env.data.qvel[3:6] = rot0.inv().apply(init["root_ang_vel_w"])
        pipeline.env.data.qvel[-pipeline.env.num_dofs :] = init["joint_vel"]
        mujoco.mj_forward(pipeline.env.model, pipeline.env.data)
        pipeline.env.update()
        pipeline.policy.reset()

    if not cfg.env.is_sim:
        pipeline.prepare()

    clip_steps = max(1, inner_policy.clip_length - 1)
    if args.seconds is not None:
        max_steps = int(round(args.seconds * pipeline.freq))
    elif args.headless:
        max_steps = clip_steps
    else:
        max_steps = None

    writer = None
    renderer = None
    cam = None
    captured_keyframes: list[np.ndarray] = []
    keyframe_steps: set[int] = set()
    if args.video or args.keyframes_dir:
        if max_steps is not None:
            keyframe_steps = set(np.linspace(0, max(0, max_steps - 1), 8, dtype=int).tolist())
        model = pipeline.env.model
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), args.width)
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), args.height)
        renderer = mujoco.Renderer(model, height=args.height, width=args.width)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.distance = args.camera_distance
        cam.elevation = args.camera_elevation
        cam.azimuth = args.camera_azimuth
        if args.video:
            import imageio.v2 as imageio

            Path(args.video).parent.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(args.video, fps=pipeline.freq)

    step_times_ms: list[float] = []
    pelvis_zs: list[float] = []
    tilts_deg: list[float] = []
    max_bed_sag_m = 0.0
    motion_completed = False
    step_idx = 0

    try:
        while max_steps is None or step_idx < max_steps:
            t0 = time.perf_counter()
            pipeline.step()
            t1 = time.perf_counter()
            step_times_ms.append((t1 - t0) * 1000.0)

            base_pos = pipeline.env.base_pos
            pelvis_z = float(base_pos[2]) if base_pos is not None else 0.0
            pelvis_zs.append(pelvis_z)

            g_b = Rotation.from_quat(pipeline.env.base_quat).inv().apply([0.0, 0.0, -1.0])
            tilt_deg = float(np.degrees(np.arccos(np.clip(-g_b[2], -1.0, 1.0))))
            tilts_deg.append(tilt_deg)

            cur_sag = (
                float(pipeline.env.get_trampoline_sag_m())
                if hasattr(pipeline.env, "get_trampoline_sag_m")
                else 0.0
            )
            max_bed_sag_m = max(max_bed_sag_m, cur_sag)
            if getattr(inner_policy, "_motion_done", False):
                motion_completed = True

            if renderer is not None and cam is not None:
                if base_pos is not None:
                    cam.lookat[:] = [float(base_pos[0]), float(base_pos[1]), 0.50]
                mujoco.mj_kinematics(pipeline.env.model, pipeline.env.data)
                renderer.update_scene(pipeline.env.data, camera=cam)
                rgb = renderer.render()
                mode_label = "PAUSED" if getattr(inner_policy, "_paused", False) else "TRACKING"
                cur_start_frame = int(getattr(inner_policy, "start_frame", 0))
                clip_label = (
                    f"{inner_policy.clip_name}@f{cur_start_frame}"
                    if cur_start_frame > 0
                    else inner_policy.clip_name
                )
                rgb = _annotate_hud(
                    rgb,
                    config_name=args.config,
                    clip_name=clip_label,
                    step_idx=step_idx + 1,
                    total_steps=max_steps or clip_steps,
                    elapsed_s=(step_idx + 1) * pipeline.dt,
                    pelvis_z_m=pelvis_z,
                    bed_sag_m=cur_sag,
                    tilt_deg=tilt_deg,
                    mode=mode_label,
                )
                if writer is not None:
                    writer.append_data(rgb)
                if step_idx in keyframe_steps:
                    captured_keyframes.append(rgb)

            step_idx += 1

            # Sync real-time clock in interactive mode.
            if not cfg.run_fullspeed:
                remain = pipeline.dt - (time.perf_counter() - t0)
                if remain > 0:
                    time.sleep(remain)
            if getattr(pipeline.env, "viewer", None) is not None and not pipeline.env.viewer.is_alive:
                break
    finally:
        if renderer is not None:
            renderer.close()
        if writer is not None:
            writer.close()
        if args.keyframes_dir and captured_keyframes:
            out_dir = Path(args.keyframes_dir)
            start_frame = int(getattr(inner_policy, "start_frame", 0))
            suffix = f"_f{start_frame}" if start_frame > 0 else ""
            _save_contact_sheet(
                captured_keyframes,
                out_dir / f"{args.config}_{inner_policy.clip_name}{suffix}_sheet.png",
            )
        pipeline.env.shutdown()

    summary = {
        "config": args.config,
        "clip": inner_policy.clip_name,
        "start_frame": int(getattr(inner_policy, "start_frame", 0)),
        "steps": step_idx,
        "duration_s": round(step_idx * pipeline.dt, 3),
        "completed": bool(motion_completed),
        "min_pelvis_z_m": round(min(pelvis_zs), 4) if pelvis_zs else 0.0,
        "max_pelvis_z_m": round(max(pelvis_zs), 4) if pelvis_zs else 0.0,
        "final_pelvis_z_m": round(pelvis_zs[-1], 4) if pelvis_zs else 0.0,
        "max_bed_sag_m": round(max_bed_sag_m, 4),
        "max_tilt_deg": round(max(tilts_deg), 2) if tilts_deg else 0.0,
        "final_tilt_deg": round(tilts_deg[-1], 2) if tilts_deg else 0.0,
        "mean_step_ms": round(float(np.mean(step_times_ms)), 3) if step_times_ms else 0.0,
        "p99_step_ms": round(float(np.percentile(step_times_ms, 99)), 3) if step_times_ms else 0.0,
    }
    print(json.dumps(summary, indent=2))
    if args.summary_json:
        Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary_json).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
