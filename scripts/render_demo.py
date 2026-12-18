"""1080p RTX PathTracing Demo Video Renderer for Rusty Valve Heavy-Industry Skills.

Renders unobstructed wide + close-up H.264 `.mp4` videos on held-out poses using `StandalonePolicy`
and zero-artifact runtime USD cleanup (`cleanup_task_{a,b}_workshop_visual`). Automatically works
both with `assets/plant_isaac.usd` (full Chemscape workshop) and without (`RV_SKIP_WORKSHOP_USD=1`).

Usage:
  ${ISAACLAB_SH} -p scripts/render_demo.py --task lever_dn25 \
    --ckpt checkpoints/lever_dn25_v3_2_deploy.pt --torque 14.0 --out-dir demos/lever_dn25
  ${ISAACLAB_SH} -p scripts/render_demo.py --task handwheel_dn50 \
    --ckpt checkpoints/handwheel_dn50_v2_1_deploy.pt --scale 1.0 --out-dir demos/handwheel_dn50
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from isaaclab.app import AppLauncher
from rv_heavy_skills.paths import DEFAULT_ASSETS_DIR, INIT_BANKS_DIR, REPO_ROOT

parser = argparse.ArgumentParser(description="Render 1080p RTX demo videos for Rusty Valve skills.")
parser.add_argument("--task", required=True, choices=("lever_dn25", "handwheel_dn50"))
parser.add_argument("--ckpt", required=True, help="Path to *_deploy.pt or rsl_rl .pt checkpoint")
parser.add_argument("--split", choices=("test", "val"), default="test")
parser.add_argument("--pose-idx", type=int, default=0)
parser.add_argument("--torque", type=float, default=14.0, help="Torque (N*m) for lever_dn25")
parser.add_argument("--scale", type=float, default=1.0, help="Resistance scale for handwheel_dn50")
parser.add_argument("--spp", type=int, default=12)
parser.add_argument("--assets-dir", type=str, default=str(DEFAULT_ASSETS_DIR))
parser.add_argument("--plant-usd", type=str, default=str(DEFAULT_ASSETS_DIR / "plant_isaac.usd"))
parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "demos"))
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import carb.settings
import imageio.v2 as imageio
import numpy as np
import omni.usd
import torch
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.sensors import Camera, CameraCfg

from rv_heavy_skills.physics.valve_visual_cleanup import (
    cleanup_task_a_workshop_visual,
    cleanup_task_b_workshop_visual,
)
from rv_heavy_skills.standalone_policy import StandalonePolicy

out_dir = Path(args_cli.out_dir).resolve()
out_dir.mkdir(parents=True, exist_ok=True)
assets_dir = Path(args_cli.assets_dir).resolve()

settings = carb.settings.get_settings()
settings.set("/rtx/rendermode", "PathTracing")
settings.set("/rtx/pathtracing/spp", int(args_cli.spp))
settings.set("/rtx/pathtracing/totalSpp", int(args_cli.spp))
settings.set("/rtx/pathtracing/optixDenoiser/enabled", True)


def save_h264(frames: list[np.ndarray], out_mp4: Path, fps: int = 25):
    raw_mp4 = out_mp4.with_suffix(".raw.mp4")
    imageio.mimwrite(str(raw_mp4), frames, fps=fps, quality=8, macro_block_size=1)
    try:
        import imageio_ffmpeg

        ff_exe = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [ff_exe, "-y", "-i", str(raw_mp4), "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass
    if out_mp4.is_file() and out_mp4.stat().st_size > 1024:
        raw_mp4.unlink(missing_ok=True)
    else:
        raw_mp4.rename(out_mp4)


def strip_visual_workshop_physics(stage, root_path: str = "/World/WorkshopVisual"):
    joint_paths = []
    for p in stage.Traverse():
        pp = str(p.GetPath())
        if not pp.startswith(root_path):
            continue
        if p.IsA(UsdPhysics.Joint):
            joint_paths.append(pp)
            continue
        for api in (UsdPhysics.CollisionAPI, UsdPhysics.RigidBodyAPI, UsdPhysics.ArticulationRootAPI):
            if p.HasAPI(api):
                p.RemoveAPI(api)
    for jp in joint_paths:
        pr = stage.GetPrimAtPath(jp)
        if pr.IsValid():
            pr.SetActive(False)


W, H = 1920, 1080
plant_p = Path(args_cli.plant_usd).resolve()

if args_cli.task == "lever_dn25":
    from rv_heavy_skills.envs.lever_dn25_env import LeverValveV2Env, LeverValveV2EnvCfg

    cfg = LeverValveV2EnvCfg()
    cfg.scene.num_envs = 1
    cfg.step1_dir = str(assets_dir)
    cfg.bank_path = str(INIT_BANKS_DIR / "grasp_init_bank_A.pt")
    cfg.bank_split = args_cli.split
    cfg.fixed_pose_idx = args_cli.pose_idx
    cfg.enable_self_collisions = True
    cfg.slow_close_mode = True
    cfg.enable_curriculum = False
    cfg.enable_dr = False
    cfg.fixed_torque_nm = float(args_cli.torque)

    raw_env = LeverValveV2Env(cfg=cfg)
    stage = omni.usd.get_context().get_stage()
    if plant_p.is_file():
        plant_prim = UsdGeom.Xform.Define(stage, "/World/WorkshopVisual").GetPrim()
        plant_prim.GetReferences().AddReference(str(plant_p))
        UsdGeom.Xformable(plant_prim).AddTranslateOp().Set(Gf.Vec3d(-13.714, -4.200, 0.0))
        for ip in [str(p.GetPath()) for p in stage.Traverse() if str(p.GetPath()).startswith("/World/WorkshopVisual") and p.IsInstance()]:
            stage.GetPrimAtPath(ip).SetInstanceable(False)
        cleanup_task_a_workshop_visual(stage, workshop_root="/World/WorkshopVisual")
        strip_visual_workshop_physics(stage)
    dl = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
    dl.CreateIntensityAttr(1800.0)
    UsdGeom.Xformable(dl).AddRotateXYZOp().Set(Gf.Vec3f(-42.0, 28.0, 0.0))

    WIDE_EYE, WIDE_TGT = (-1.75, -1.65, 1.48), (-0.12, -0.02, 1.02)
    CLOSE_EYE, CLOSE_TGT = (-0.52, -0.88, 1.24), (-0.08, 0.02, 1.22)
    cam_w = Camera(CameraCfg(
        prim_path="/World/CamWide", update_period=0.0, height=H, width=W, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=36.0, clipping_range=(0.05, 80.0)),
    ))
    cam_c = Camera(CameraCfg(
        prim_path="/World/CamClose", update_period=0.0, height=H, width=W, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=30.0, horizontal_aperture=36.0, clipping_range=(0.05, 80.0)),
    ))
    raw_env.sim.reset()
    raw_env._apply_physx_dr()
    cam_w._initialize_impl()
    cam_c._initialize_impl()
    cam_w.set_world_poses_from_view(torch.tensor([list(WIDE_EYE)], device="cuda:0"), torch.tensor([list(WIDE_TGT)], device="cuda:0"))
    cam_c.set_world_poses_from_view(torch.tensor([list(CLOSE_EYE)], device="cuda:0"), torch.tensor([list(CLOSE_TGT)], device="cuda:0"))

    pol = StandalonePolicy(Path(args_cli.ckpt).resolve(), obs_dim=106, critic_dim=115, act_dim=29, device="cuda:0")
    obs_dict, _ = raw_env.reset()
    obs = obs_dict["policy"]
    frames_w, frames_c = [], []
    hold_after_88 = 0
    for step in range(300):
        act = pol(obs)
        with torch.no_grad():
            obs_dict, _, _, _, _ = raw_env.step(act)
        obs = obs_dict["policy"]
        if step % 2 == 0:
            raw_env.sim.render()
            cam_w.update(0.0)
            cam_c.update(0.0)
            frames_w.append(cam_w.data.output["rgb"][0, :, :, :3].cpu().numpy())
            frames_c.append(cam_c.data.output["rgb"][0, :, :, :3].cpu().numpy())
        v_deg = float(raw_env.valve.data.joint_pos[0, raw_env.v_dof].item() * (180.0 / math.pi))
        if v_deg >= 88.5:
            hold_after_88 += 1
            if hold_after_88 >= 60:
                break
    save_h264(frames_w, out_dir / f"lever_dn25_{int(args_cli.torque)}Nm_wide_1080p.mp4", fps=25)
    save_h264(frames_c, out_dir / f"lever_dn25_{int(args_cli.torque)}Nm_closeup_1080p.mp4", fps=25)
    print(f"[render_demo] Saved lever_dn25 videos -> {out_dir}", flush=True)
    os._exit(0)

else:
    from rv_heavy_skills.envs.handwheel_dn50_env import HandwheelValveV2Env, HandwheelValveV2EnvCfg, VT1_WORLD_XY

    cfg = HandwheelValveV2EnvCfg()
    cfg.scene.num_envs = 1
    cfg.episode_length_s = 60.0
    cfg.step1_dir = str(assets_dir)
    cfg.bank_path = str(INIT_BANKS_DIR / "grasp_init_bank_B.pt")
    cfg.bank_split = args_cli.split
    cfg.fixed_pose_idx = args_cli.pose_idx
    cfg.enable_self_collisions = True
    cfg.eval_full_10_5_turns = True
    cfg.enable_dr = False
    cfg.fixed_res_scale = float(args_cli.scale)

    raw_env = HandwheelValveV2Env(cfg=cfg)
    stage = omni.usd.get_context().get_stage()
    if plant_p.is_file():
        plant_prim = UsdGeom.Xform.Define(stage, "/World/WorkshopVisual").GetPrim()
        plant_prim.GetReferences().AddReference(str(plant_p))
        UsdGeom.Xformable(plant_prim).AddTranslateOp().Set(Gf.Vec3d(-VT1_WORLD_XY[0], -VT1_WORLD_XY[1], 0.0))
        for ip in [str(p.GetPath()) for p in stage.Traverse() if str(p.GetPath()).startswith("/World/WorkshopVisual") and p.IsInstance()]:
            stage.GetPrimAtPath(ip).SetInstanceable(False)
        cleanup_task_b_workshop_visual(stage, workshop_root="/World/WorkshopVisual", valve_root="/World/envs/env_0/Valve_DN50")
        strip_visual_workshop_physics(stage)
    dl = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
    dl.CreateIntensityAttr(1750.0)
    UsdGeom.Xformable(dl).AddRotateXYZOp().Set(Gf.Vec3f(-42.0, 28.0, 0.0))

    WIDE_EYE, WIDE_TGT = (1.55, -1.65, 1.38), (0.05, -0.34, 0.86)
    CLOSE_EYE, CLOSE_TGT = (0.52, -0.34, 0.88), (0.05, -0.22, 0.91)
    cam_w = Camera(CameraCfg(
        prim_path="/World/CamWide", update_period=0.0, height=H, width=W, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=36.0, clipping_range=(0.05, 80.0)),
    ))
    cam_c = Camera(CameraCfg(
        prim_path="/World/CamClose", update_period=0.0, height=H, width=W, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=26.0, horizontal_aperture=36.0, clipping_range=(0.05, 80.0)),
    ))
    raw_env.sim.reset()
    raw_env.valve.write_joint_friction_coefficient_to_sim(
        torch.zeros((1, len(raw_env.valve.joint_names)), device=raw_env.device)
    )
    raw_env._apply_physx_dr()
    cam_w._initialize_impl()
    cam_c._initialize_impl()
    cam_w.set_world_poses_from_view(torch.tensor([list(WIDE_EYE)], device="cuda:0"), torch.tensor([list(WIDE_TGT)], device="cuda:0"))
    cam_c.set_world_poses_from_view(torch.tensor([list(CLOSE_EYE)], device="cuda:0"), torch.tensor([list(CLOSE_TGT)], device="cuda:0"))

    pol = StandalonePolicy(Path(args_cli.ckpt).resolve(), obs_dim=124, critic_dim=134, act_dim=31, device="cuda:0")
    obs_dict, _ = raw_env.reset()
    obs = obs_dict["policy"]
    frames_w, frames_c = [], []
    hold_after_88 = 0
    for step in range(3000):
        act = pol(obs)
        with torch.no_grad():
            obs_dict, _, _, _, _ = raw_env.step(act)
        obs = obs_dict["policy"]
        if step % 2 == 0:
            raw_env.sim.render()
            cam_w.update(0.0)
            cam_c.update(0.0)
            frames_w.append(cam_w.data.output["rgb"][0, :, :, :3].cpu().numpy())
            frames_c.append(cam_c.data.output["rgb"][0, :, :, :3].cpu().numpy())
        b_deg = float(raw_env.valve.data.joint_pos[0, raw_env.b_dof].item() * (180.0 / math.pi))
        if b_deg >= 88.5:
            hold_after_88 += 1
            if hold_after_88 >= 75:
                break
    save_h264(frames_w, out_dir / f"handwheel_dn50_{args_cli.scale:.1f}x_wide_1080p.mp4", fps=25)
    save_h264(frames_c, out_dir / f"handwheel_dn50_{args_cli.scale:.1f}x_closeup_1080p.mp4", fps=25)
    print(f"[render_demo] Saved handwheel_dn50 videos -> {out_dir}", flush=True)
    os._exit(0)
