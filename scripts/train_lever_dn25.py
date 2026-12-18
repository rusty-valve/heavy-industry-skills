"""Single-Command Deterministic From-Scratch PPO Trainer for Skill 1: DN25 Cheater-Bar Lever Valve.

Reproduces the 29-DoF whole-body anti-water-hammer lever-closing policy from scratch in one run
with 1,085 active inter-limb PhysX hard self-collision pairs and strictly deterministic fixed-iteration
Val-only checkpoint candidates (`cand_iter_*.pt`, zero test-set leakage, zero rolling-window lottery).

Usage:
  ${ISAACLAB_SH} -p scripts/train_lever_dn25.py \
    --num-envs 2048 --max-iters 650 --seed 42 \
    --out-dir runs/lever_dn25_repro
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

parser = argparse.ArgumentParser(description="Train DN25 cheater-bar lever valve policy from scratch.")
parser.add_argument("--num-envs", type=int, default=2048)
parser.add_argument("--max-iters", type=int, default=650)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--split", choices=("train", "trainval"), default="train")
parser.add_argument("--no-self-collisions", action="store_true", help="Ablation: disable 1,085-pair hard self-collisions")
parser.add_argument("--no-slow-close", action="store_true", help="Ablation: disable >=2.0 s anti-water-hammer slow close")
parser.add_argument("--no-arm-penalty", action="store_true", help="Ablation: disable arm torque soft penalty")
parser.add_argument("--cand-start", type=int, default=450, help="First iteration to save deterministic Val candidate")
parser.add_argument("--cand-interval", type=int, default=50, help="Fixed interval (iters) between Val candidates")
parser.add_argument("--assets-dir", type=str, default=str(DEFAULT_ASSETS_DIR))
parser.add_argument("--bank-path", type=str, default=str(INIT_BANKS_DIR / "grasp_init_bank_A.pt"))
parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "runs/lever_dn25_repro"))
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from rv_heavy_skills.envs.lever_dn25_env import CURRICULUM_STAGES_NM, LeverValveV2Env, LeverValveV2EnvCfg

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(args_cli.seed)
np.random.seed(args_cli.seed)

out_dir = Path(args_cli.out_dir).resolve()
ckpt_dir = out_dir / "checkpoints"
ckpt_dir.mkdir(parents=True, exist_ok=True)

cfg = LeverValveV2EnvCfg()
cfg.scene.num_envs = args_cli.num_envs
cfg.step1_dir = str(Path(args_cli.assets_dir).resolve())
cfg.bank_path = str(Path(args_cli.bank_path).resolve())
cfg.bank_split = args_cli.split
cfg.enable_self_collisions = not bool(args_cli.no_self_collisions)
cfg.slow_close_mode = not bool(args_cli.no_slow_close)
if args_cli.no_arm_penalty:
    cfg.arm_torque_penalty_weight = 0.0

print(
    f"[train_lever_dn25] num_envs={cfg.scene.num_envs} | max_iters={args_cli.max_iters} | seed={args_cli.seed} | "
    f"self_col={cfg.enable_self_collisions} | slow_close={cfg.slow_close_mode} | "
    f"arm_pen={cfg.arm_torque_penalty_weight} | split={cfg.bank_split} | out={out_dir}",
    flush=True,
)

raw_env = LeverValveV2Env(cfg=cfg)
env = RslRlVecEnvWrapper(raw_env)

train_cfg = {
    "seed": args_cli.seed,
    "runner_class_name": "OnPolicyRunner",
    "num_steps_per_env": 24,
    "max_iterations": args_cli.max_iters,
    "save_interval": 999999,
    "experiment_name": "rv_lever_dn25",
    "run_name": "from_scratch",
    "logger": "tensorboard",
    "empirical_normalization": True,
    "policy": {
        "class_name": "ActorCritic",
        "init_noise_std": 0.22,
        "actor_hidden_dims": [512, 256, 128],
        "critic_hidden_dims": [512, 256, 128],
        "activation": "elu",
    },
    "algorithm": {
        "class_name": "PPO",
        "value_loss_coef": 1.0,
        "use_clipped_value_loss": True,
        "clip_param": 0.2,
        "entropy_coef": 0.0002,
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "learning_rate": 3.0e-4,
        "schedule": "adaptive",
        "gamma": 0.99,
        "lam": 0.95,
        "desired_kl": 0.01,
        "max_grad_norm": 1.0,
    },
}

runner = OnPolicyRunner(env, train_cfg, log_dir=str(ckpt_dir), device="cuda:0")

csv_path = out_dir / "curves.csv"
csv_fields = [
    "iter", "elapsed_s", "steps_total", "fps", "vram_gb",
    "stage_idx", "stage_Nm", "success_rate", "fall_rate", "env_col_rate", "hh_col_rate",
    "mean_final_deg", "mean_arm_peak_Nm", "mean_arm_sat_pct",
    "mean_turn_time_s", "mean_peak_hand_f_N", "mean_grip_gap_mm",
]
with csv_path.open("w", newline="", encoding="utf-8") as f:
    csv.DictWriter(f, fieldnames=csv_fields).writeheader()

t0 = time.time()
chunk = 25
steps_per_iter = cfg.scene.num_envs * train_cfg["num_steps_per_env"]
polish_start = int(round(args_cli.max_iters * 0.75))  # Iter 488/650: low-noise mastery polish in [13.8, 26.5] N*m
polish_lr_applied = False
saved_candidates: list[str] = []
it_now = 0
row: dict = {}

for it_start in range(0, args_cli.max_iters, chunk):
    raw_env.set_torque_schedule(it_start, fast_warmstart=False, max_iters=args_cli.max_iters)
    if it_start >= polish_start and not polish_lr_applied:
        # Cap adaptive LR in final mastery phase so policy settles cleanly without contact spikes
        runner.alg.desired_kl = 0.007
        if runner.alg.learning_rate > 1.5e-4:
            runner.alg.learning_rate = 1.5e-4
            for pg in runner.alg.optimizer.param_groups:
                pg["lr"] = min(pg["lr"], 1.5e-4)
        polish_lr_applied = True
        print(f"[train_lever_dn25] Iter {it_start}: entering Stage-3 low-noise mastery polish (desired_kl=0.007, lr<=1.5e-4)", flush=True)

    n_run = min(chunk, args_cli.max_iters - it_start)
    runner.learn(num_learning_iterations=n_run, init_at_random_ep_len=(it_start == 0))
    it_now = it_start + n_run

    _pol = getattr(runner.alg, "policy", getattr(runner.alg, "actor_critic", None))
    if _pol is not None and hasattr(_pol, "std"):
        if it_now >= polish_start:
            std_min, std_max = 0.04, 0.12
        elif raw_env.stage_idx == len(CURRICULUM_STAGES_NM) - 1:
            std_min, std_max = 0.05, 0.16
        else:
            std_min, std_max = 0.08, 0.22
        with torch.no_grad():
            _pol.std.clamp_(std_min, std_max)

    # Remove auto-saved intermediate model_<iter>.pt files to keep checkpoint dir strictly clean
    for auto_pt in ckpt_dir.glob("model_[0-9]*.pt"):
        auto_pt.unlink(missing_ok=True)

    elapsed = time.time() - t0
    steps_tot = it_now * steps_per_iter
    fps = steps_tot / max(elapsed, 1e-3)
    vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    log = raw_env.extras.get("log", {})

    row = {
        "iter": it_now,
        "elapsed_s": round(elapsed, 1),
        "steps_total": steps_tot,
        "fps": round(fps, 0),
        "vram_gb": round(vram_gb, 2),
        "stage_idx": int(raw_env.stage_idx),
        "stage_Nm": round(0.5 * (raw_env.train_torque_lo + raw_env.train_torque_hi), 1),
        "success_rate": round(float(log.get("metrics/success_rate", 0.0)), 4),
        "fall_rate": round(float(log.get("metrics/fall_rate", 0.0)), 4),
        "env_col_rate": round(float(log.get("metrics/env_col_rate", 0.0)), 4),
        "hh_col_rate": round(float(log.get("metrics/hh_col_rate", 0.0)), 4),
        "mean_final_deg": round(float(log.get("metrics/mean_final_deg", 0.0)), 2),
        "mean_arm_peak_Nm": round(float(log.get("metrics/mean_arm_peak_Nm", 0.0)), 2),
        "mean_arm_sat_pct": round(float(log.get("metrics/mean_arm_sat_pct", 0.0)), 2),
        "mean_turn_time_s": round(float(log.get("metrics/mean_turn_time_s", 0.0)), 2),
        "mean_peak_hand_f_N": round(float(log.get("metrics/mean_peak_hand_f_N", 0.0)), 1),
        "mean_grip_gap_mm": round(float(log.get("metrics/mean_grip_gap_mm", 0.0)), 2),
    }
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=csv_fields).writerow(row)

    print(
        f"[Iter {it_now:4d}/{args_cli.max_iters} | {elapsed/60:5.1f}m | {fps:6.0f} fps] "
        f"Stage={row['stage_Nm']:4.1f}Nm | Deg={row['mean_final_deg']:4.1f} | SR={row['success_rate']*100:5.1f}% | "
        f"Fall={row['fall_rate']*100:4.1f}% | Col={row['env_col_rate']*100:4.1f}% | HH={row['hh_col_rate']*100:4.1f}% | "
        f"t88={row['mean_turn_time_s']:4.2f}s | ArmPk={row['mean_arm_peak_Nm']:4.1f}Nm | Gap={row['mean_grip_gap_mm']:4.1f}mm",
        flush=True,
    )

    # Strictly deterministic fixed-iteration Val candidates ONLY (no noisy rolling model_best.pt lottery!)
    if (it_now >= args_cli.cand_start and (it_now - args_cli.cand_start) % max(25, args_cli.cand_interval) == 0) or (
        it_now == args_cli.max_iters
    ):
        cand_path = ckpt_dir / f"cand_iter_{it_now:04d}.pt"
        runner.save(str(cand_path))
        saved_candidates.append(cand_path.name)

    if not torch.isfinite(raw_env.robot.data.root_pos_w).all():
        print("[FATAL] NaN detected in robot state! Aborting early.", flush=True)
        break

runner.save(str(ckpt_dir / "model_final.pt"))
summary = {
    "skill": "lever_dn25",
    "seed": args_cli.seed,
    "num_envs": cfg.scene.num_envs,
    "max_iters": args_cli.max_iters,
    "final_iter": it_now,
    "self_collisions": cfg.enable_self_collisions,
    "slow_close_mode": cfg.slow_close_mode,
    "arm_torque_penalty_weight": cfg.arm_torque_penalty_weight,
    "elapsed_min": round((time.time() - t0) / 60.0, 2),
    "avg_fps": round((it_now * steps_per_iter) / max(time.time() - t0, 1e-3), 1),
    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
    "saved_val_candidates": saved_candidates,
    "last_row": row,
}
(out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("[train_lever_dn25] SUMMARY:", json.dumps(summary, indent=2), flush=True)
os._exit(0)
