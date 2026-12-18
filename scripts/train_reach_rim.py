"""Reproducible PPO Trainer for Skill 3: Free-Base Reach-to-Rim Bridging Policy (Post-Walk -> Handwheel Grasp).

Trains the 31-DoF (29 body + 2 continuous Dex3-1 hand grips) standing pre-grasp policy under 1,085-pair
hard self-collisions. Supports both broad post-walk synthetic standing poses (`--arrival-bank ""`) and
fine-tuning on real walked arrival states (`init_banks/walk_arrival_bank.pt`).

Usage:
  # Broad post-walk training (450 iters) -> arrival-bank refinement (150 iters):
  ${ISAACLAB_SH} -p scripts/train_reach_rim.py --max-iters 450 --arrival-bank "" --seed 42 --out-dir runs/reach_rim_repro/stage_a
  ${ISAACLAB_SH} -p scripts/train_reach_rim.py --max-iters 150 --init-ckpt runs/reach_rim_repro/stage_a/checkpoints/model_final.pt \
    --cand-start 50 --cand-interval 25 --seed 42 --out-dir runs/reach_rim_repro/stage_b
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from isaaclab.app import AppLauncher
from rv_heavy_skills.paths import DEFAULT_ASSETS_DIR, INIT_BANKS_DIR, REPO_ROOT

parser = argparse.ArgumentParser(description="Train Free-Base Reach-to-Rim bridging policy.")
parser.add_argument("--num-envs", type=int, default=2048)
parser.add_argument("--max-iters", type=int, default=600)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--split", choices=("train", "trainval"), default="train")
parser.add_argument("--arrival-bank", type=str, default=str(INIT_BANKS_DIR / "walk_arrival_bank.pt"),
                    help="Path to walk_arrival_bank.pt, or '' for broad synthetic post-walk sampling")
parser.add_argument("--init-ckpt", type=str, default="", help="Optional warm-start checkpoint")
parser.add_argument("--cand-start", type=int, default=300)
parser.add_argument("--cand-interval", type=int, default=50)
parser.add_argument("--assets-dir", type=str, default=str(DEFAULT_ASSETS_DIR))
parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "runs/reach_rim_repro"))
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from rv_heavy_skills.envs.reach_rim_env import G1ReachRimEnv, G1ReachRimEnvCfg

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(args_cli.seed)
np.random.seed(args_cli.seed)

out_dir = Path(args_cli.out_dir).resolve()
ckpt_dir = out_dir / "checkpoints"
ckpt_dir.mkdir(parents=True, exist_ok=True)

cfg = G1ReachRimEnvCfg()
cfg.scene.num_envs = args_cli.num_envs
cfg.step1_dir = str(Path(args_cli.assets_dir).resolve())
cfg.arrival_bank_path = str(Path(args_cli.arrival_bank).resolve()) if args_cli.arrival_bank else ""
cfg.bank_split = args_cli.split
cfg.enable_self_collisions = True
cfg.enable_dr = True

has_ckpt = bool(args_cli.init_ckpt and Path(args_cli.init_ckpt).is_file())
train_cfg = {
    "seed": args_cli.seed,
    "runner_class_name": "OnPolicyRunner",
    "num_steps_per_env": 24,
    "max_iterations": args_cli.max_iters,
    "save_interval": 999999,
    "experiment_name": "rv_reach_rim",
    "run_name": "reach_rim",
    "logger": "tensorboard",
    "empirical_normalization": True,
    "policy": {
        "class_name": "ActorCritic",
        "init_noise_std": 0.18 if has_ckpt else 0.35,
        "actor_hidden_dims": [512, 256, 128],
        "critic_hidden_dims": [512, 256, 128],
        "activation": "elu",
    },
    "algorithm": {
        "class_name": "PPO",
        "value_loss_coef": 1.0,
        "use_clipped_value_loss": True,
        "clip_param": 0.2,
        "entropy_coef": 0.004,
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "learning_rate": 1.2e-4 if has_ckpt else 2.5e-4,
        "schedule": "adaptive",
        "gamma": 0.99,
        "lam": 0.95,
        "desired_kl": 0.01,
        "max_grad_norm": 1.0,
    },
}

raw_env = G1ReachRimEnv(cfg=cfg)
env_wrap = RslRlVecEnvWrapper(raw_env)
runner = OnPolicyRunner(env_wrap, train_cfg, log_dir=str(ckpt_dir), device="cuda:0")
if has_ckpt:
    runner.load(str(Path(args_cli.init_ckpt).resolve()), load_optimizer=False)
    runner.current_learning_iteration = 0
    print(f"[train_reach_rim] Warm-started from {args_cli.init_ckpt}", flush=True)

csv_path = out_dir / "curves.csv"
with csv_path.open("w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerow(["iter", "elapsed_s", "fps", "reach_sr", "fall_rate", "jam_rate", "end_dist_mm"])

t0 = time.time()
chunk = 25
done = 0
saved_candidates: list[str] = []

while done < args_cli.max_iters:
    step_n = min(chunk, args_cli.max_iters - done)
    runner.learn(num_learning_iterations=step_n, init_at_random_ep_len=(done == 0))
    done += step_n
    for auto_pt in ckpt_dir.glob("model_[0-9]*.pt"):
        auto_pt.unlink(missing_ok=True)
    el = time.time() - t0
    fps = (done * 24 * args_cli.num_envs) / max(el, 1e-3)
    lg = raw_env.extras.get("log", {})
    sr = float(lg.get("metrics/reach_sr", 0.0))
    fr = float(lg.get("metrics/fall_rate", 1.0))
    jr = float(lg.get("metrics/jam_rate", 1.0))
    dm = float(lg.get("metrics/end_dist_mm", 999.0))
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([done, round(el, 1), round(fps, 1), round(sr, 4), round(fr, 4), round(jr, 4), round(dm, 1)])
    print(
        f"[train_reach_rim {done:4d}/{args_cli.max_iters}] {el/60:4.1f}m | FPS={fps:7.0f} | "
        f"reach_SR={sr*100:5.1f}% | fall={fr*100:4.1f}% | jam={jr*100:4.1f}% | dist={dm:5.1f}mm",
        flush=True,
    )
    if (done >= args_cli.cand_start and (done - args_cli.cand_start) % max(25, args_cli.cand_interval) == 0) or (
        done == args_cli.max_iters
    ):
        cand_p = ckpt_dir / f"cand_iter_{done:04d}.pt"
        runner.save(str(cand_p))
        saved_candidates.append(cand_p.name)

runner.save(str(ckpt_dir / "model_final.pt"))
summary = {
    "skill": "reach_rim",
    "seed": args_cli.seed,
    "max_iters": args_cli.max_iters,
    "has_real_arrival_bank": bool(cfg.arrival_bank_path),
    "elapsed_min": round((time.time() - t0) / 60.0, 2),
    "saved_val_candidates": saved_candidates,
}
(out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("[train_reach_rim] SUMMARY:", json.dumps(summary, indent=2), flush=True)
os._exit(0)
