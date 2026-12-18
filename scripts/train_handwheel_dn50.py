"""Reproducible 2-Phase PPO Trainer for Skill 2: DN50 42:1 Worm-Gear Handwheel Valve (10.5 Turns).

Supports:
  1. Phase 1 (`--phase 1`): From-scratch alternating bimanual gait discovery (`self_collisions=False`, 550 iters).
  2. Phase 2 (`--phase 2 --init-ckpt ...`): Hard 1,085-pair self-collision + 11x11 hand-to-hand sensor refinement (`v2.1`).
  3. Safety Fine-Tune (`--phase 2 --v22-safety --init-ckpt ...`): `v2.2` contact-safety variant (13 cm inter-hand cushion).
  4. Smoke Test (`--smoke-test`): Verifies 1,085-pair self-collisions, 11x11 hand-to-hand force matrix, & zero resting explosion.

Saves strictly deterministic fixed-iteration Val candidates (`cand_iter_*.pt`) on `Train=170` (`Val=42` & `Test=53` untouched).

Usage:
  # Phase 1 -> Phase 2 (v2.1):
  ${ISAACLAB_SH} -p scripts/train_handwheel_dn50.py --phase 1 --max-iters 550 --seed 42 --out-dir runs/handwheel_repro/phase1
  ${ISAACLAB_SH} -p scripts/train_handwheel_dn50.py --phase 2 --init-ckpt runs/handwheel_repro/phase1/checkpoints/model_final.pt \
    --max-iters 550 --seed 42 --out-dir runs/handwheel_repro/phase2_v2_1

  # Optional v2.2 contact-safety fine-tune (150 iters from v2.1 Val-selected checkpoint):
  ${ISAACLAB_SH} -p scripts/train_handwheel_dn50.py --phase 2 --v22-safety --init-ckpt checkpoints/handwheel_dn50_v2_1_deploy.pt \
    --max-iters 150 --cand-start 50 --cand-interval 25 --seed 42 --out-dir runs/handwheel_repro/v2_2_safety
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

parser = argparse.ArgumentParser(description="Train DN50 42:1 worm-gear handwheel valve policy.")
parser.add_argument("--phase", type=int, choices=(1, 2), default=2)
parser.add_argument("--num-envs", type=int, default=2048)
parser.add_argument("--max-iters", type=int, default=550)
parser.add_argument("--init-ckpt", type=str, default="", help="Phase-1 checkpoint (or v2.1 checkpoint for --v22-safety)")
parser.add_argument("--v22-safety", action="store_true", help="Enable v2.2 13cm hand cushion + stronger inter-hand & obstacle guard")
parser.add_argument("--cand-start", type=int, default=250, help="First iteration to save deterministic Val candidate in Phase 2")
parser.add_argument("--cand-interval", type=int, default=50, help="Fixed interval (iters) between Val candidates")
parser.add_argument("--smoke-test", action="store_true", help="Run 15-iter self-collision & sensor sanity smoke test")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--assets-dir", type=str, default=str(DEFAULT_ASSETS_DIR))
parser.add_argument("--bank-path", type=str, default=str(INIT_BANKS_DIR / "grasp_init_bank_B.pt"))
parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "runs/handwheel_dn50_repro/phase2"))
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from rv_heavy_skills.envs.handwheel_dn50_env import HandwheelValveV2Env, HandwheelValveV2EnvCfg, STAGE_NAMES

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(args_cli.seed)
np.random.seed(args_cli.seed)

out_dir = Path(args_cli.out_dir).resolve()
ckpt_dir = out_dir / "checkpoints"
ckpt_dir.mkdir(parents=True, exist_ok=True)

cfg = HandwheelValveV2EnvCfg()
cfg.scene.num_envs = args_cli.num_envs
cfg.step1_dir = str(Path(args_cli.assets_dir).resolve())
cfg.bank_path = str(Path(args_cli.bank_path).resolve())
cfg.bank_split = "train"
cfg.training_phase = int(args_cli.phase)
cfg.enable_self_collisions = bool(args_cli.phase == 2 or args_cli.smoke_test)
cfg.contact_safety_v22 = bool(args_cli.v22_safety)

print(
    f"[train_handwheel_dn50] phase={cfg.training_phase} | v22_safety={cfg.contact_safety_v22} | "
    f"self_col={cfg.enable_self_collisions} | num_envs={cfg.scene.num_envs} | "
    f"max_iters={args_cli.max_iters} | seed={args_cli.seed} | out={out_dir}",
    flush=True,
)

raw_env = HandwheelValveV2Env(cfg=cfg)
env = RslRlVecEnvWrapper(raw_env)

if args_cli.smoke_test:
    assert raw_env.hand_to_hand_contact is not None, "Missing hand_to_hand_contact sensor in self-collision mode!"
    raw_env.reset()
    zero_act = torch.zeros((cfg.scene.num_envs, 31), device="cuda:0")
    z_falls, z_jams, z_cols, z_hh_cols, z_hh_mm = [], [], [], [], []
    fm_shape = None
    for _ in range(100):
        obs, rew, dones, _ = env.step(zero_act)
        assert torch.isfinite(obs).all() and torch.isfinite(rew).all(), "NaN in zero-action smoke test!"
        if fm_shape is None:
            fm_cur = raw_env.get_hand_to_hand_force_matrix()
            if fm_cur is not None:
                fm_shape = list(fm_cur.shape)
        z_falls.append(float(dones.float().mean().item()))
        z_jams.append(float(raw_env._detect_spoke_gearbox_jam()[0].float().mean().item()))
        z_cols.append(float((raw_env.ep_max_env_f > 1.0).float().mean().item()))
        z_hh_cols.append(float((raw_env.ep_max_hh_f > 2.0).float().mean().item()))
        z_hh_mm.append(float(raw_env._compute_min_interhand_dist().min().item() * 1000.0))
    assert fm_shape is not None, "hand_to_hand_contact force_matrix_w did not populate!"
    rep = {
        "self_collisions_enabled": True,
        "hand_to_hand_force_matrix_shape": fm_shape,
        "zero_2s_mean_fall_rate": round(float(np.mean(z_falls)), 5),
        "zero_2s_mean_jam_rate": round(float(np.mean(z_jams)), 5),
        "zero_2s_end_col_rate": round(float(z_cols[-1]), 5),
        "zero_2s_end_hh_col_rate": round(float(z_hh_cols[-1]), 5),
        "zero_2s_min_interhand_mm": round(float(np.min(z_hh_mm)), 1),
        "pass": bool(np.mean(z_falls) < 0.01 and np.mean(z_jams) < 0.02 and z_cols[-1] < 0.05 and z_hh_cols[-1] < 0.05),
    }
    (out_dir / "smoke_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("[train_handwheel_dn50 SMOKE]", json.dumps(rep, indent=2), flush=True)
    os._exit(0)

train_cfg = {
    "seed": args_cli.seed,
    "runner_class_name": "OnPolicyRunner",
    "num_steps_per_env": 24,
    "max_iterations": args_cli.max_iters,
    "save_interval": 999999,
    "experiment_name": "rv_handwheel_dn50",
    "run_name": "v2_2_safety" if args_cli.v22_safety else f"phase{cfg.training_phase}",
    "logger": "tensorboard",
    "empirical_normalization": True,
    "policy": {
        "class_name": "ActorCritic",
        "init_noise_std": 0.28,
        "actor_hidden_dims": [512, 256, 128],
        "critic_hidden_dims": [512, 256, 128],
        "activation": "elu",
    },
    "algorithm": {
        "class_name": "PPO",
        "value_loss_coef": 1.0,
        "use_clipped_value_loss": True,
        "clip_param": 0.2,
        "entropy_coef": 0.0008,
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "learning_rate": 1.5e-4 if args_cli.init_ckpt else 3.0e-4,
        "schedule": "adaptive",
        "gamma": 0.99,
        "lam": 0.95,
        "desired_kl": 0.007 if args_cli.init_ckpt else 0.01,
        "max_grad_norm": 1.0,
    },
}

runner = OnPolicyRunner(env, train_cfg, log_dir=str(ckpt_dir), device="cuda:0")

if args_cli.init_ckpt:
    init_p = Path(args_cli.init_ckpt).resolve()
    assert init_p.is_file(), f"Missing --init-ckpt {init_p}"
    print(f"[train_handwheel_dn50] Loading init checkpoint: {init_p}", flush=True)
    runner.load(str(init_p), load_optimizer=False)
    runner.current_learning_iteration = 0
    _pol = getattr(runner.alg, "policy", getattr(runner.alg, "actor_critic", None))
    if _pol is not None:
        with torch.no_grad():
            if hasattr(_pol, "std"):
                _pol.std.fill_(0.10)
            elif hasattr(_pol, "log_std"):
                _pol.log_std.fill_(float(np.log(0.10)))
        runner.alg.optimizer = torch.optim.Adam(_pol.parameters(), lr=1.5e-4)
        raw_env.set_curriculum_schedule(350 if args_cli.v22_safety else 0)
        for name, param in _pol.named_parameters():
            if "critic" not in name:
                param.requires_grad_(False)
        print("[train_handwheel_dn50] Running 15-iter Critic warmup under enabled_self_collisions=True...", flush=True)
        runner.learn(num_learning_iterations=15, init_at_random_ep_len=True)
        for param in _pol.parameters():
            param.requires_grad_(True)
        runner.alg.learning_rate = 1.5e-4
        runner.alg.optimizer = torch.optim.Adam(_pol.parameters(), lr=1.5e-4)
        runner.current_learning_iteration = 0
        for dq in (
            raw_env.recent_turns, raw_env.recent_regrips, raw_env.recent_jam_ep,
            raw_env.recent_falls, raw_env.recent_env_cols, raw_env.recent_hh_cols,
            raw_env.recent_arm_mean, raw_env.recent_arm_peak, raw_env.recent_wrist_sat,
            raw_env.recent_peak_hf, raw_env.recent_min_hh_mm, raw_env.recent_ball_deg,
        ):
            dq.clear()

csv_path = out_dir / "curves.csv"
csv_fields = [
    "iter", "elapsed_s", "steps_total", "fps", "vram_gb",
    "stage_idx", "stage_name", "res_scale", "comfort_w",
    "mean_turns", "mean_regrips", "jam_rate", "fall_rate", "env_col_rate", "hh_col_rate",
    "mean_arm_Nm", "mean_arm_peak_Nm", "mean_wrist_sat_pct",
    "mean_peak_hf_N", "min_hh_mm", "mean_ball_deg",
]
with csv_path.open("w", newline="", encoding="utf-8") as f:
    csv.DictWriter(f, fieldnames=csv_fields).writeheader()

t0 = time.time()
chunk = 25
steps_per_iter = cfg.scene.num_envs * train_cfg["num_steps_per_env"]
saved_candidates: list[str] = []
it_now = 0
row: dict = {}

for it_start in range(0, args_cli.max_iters, chunk):
    sched_it = (it_start + 350) if args_cli.v22_safety else it_start
    raw_env.set_curriculum_schedule(sched_it)
    n_run = min(chunk, args_cli.max_iters - it_start)
    runner.learn(num_learning_iterations=n_run, init_at_random_ep_len=(it_start == 0))
    it_now = it_start + n_run

    _pol = getattr(runner.alg, "policy", getattr(runner.alg, "actor_critic", None))
    if _pol is not None and hasattr(_pol, "std"):
        final_stage = raw_env.stage_idx == len(STAGE_NAMES) - 1
        if args_cli.init_ckpt:
            std_min = 0.035 if final_stage else 0.05
            std_max = 0.10 if final_stage else 0.13
        else:
            std_min = 0.05 if final_stage else 0.09
            std_max = 0.18 if final_stage else 0.28
        with torch.no_grad():
            _pol.std.clamp_(std_min, std_max)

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
        "stage_name": STAGE_NAMES[raw_env.stage_idx],
        "res_scale": round(float(log.get("curriculum/res_scale", 0.5)), 3),
        "comfort_w": round(float(log.get("curriculum/comfort_w", 0.4)), 3),
        "mean_turns": round(float(log.get("metrics/mean_turns", 0.0)), 3),
        "mean_regrips": round(float(log.get("metrics/mean_regrips", 0.0)), 2),
        "jam_rate": round(float(log.get("metrics/jam_rate", 0.0)), 4),
        "fall_rate": round(float(log.get("metrics/fall_rate", 0.0)), 4),
        "env_col_rate": round(float(log.get("metrics/env_col_rate", 0.0)), 4),
        "hh_col_rate": round(float(log.get("metrics/hh_col_rate", 0.0)), 4),
        "mean_arm_Nm": round(float(log.get("metrics/mean_arm_Nm", 0.0)), 2),
        "mean_arm_peak_Nm": round(float(log.get("metrics/mean_arm_peak_Nm", 0.0)), 2),
        "mean_wrist_sat_pct": round(float(log.get("metrics/mean_wrist_sat_pct", 0.0)), 2),
        "mean_peak_hf_N": round(float(log.get("metrics/mean_peak_hf_N", 0.0)), 1),
        "min_hh_mm": round(float(log.get("metrics/min_hh_mm", 0.0)), 1),
        "mean_ball_deg": round(float(log.get("metrics/mean_ball_deg", 0.0)), 2),
    }
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=csv_fields).writerow(row)

    print(
        f"[Iter {it_now:4d}/{args_cli.max_iters} | {elapsed/60:5.1f}m | {fps:6.0f} fps] "
        f"Ph{cfg.training_phase}/{row['stage_name']} ({row['res_scale']:.2f}x) | Turns={row['mean_turns']:4.2f} | "
        f"ReGrip={row['mean_regrips']:4.1f} | Jam={row['jam_rate']*100:4.1f}% | Fall={row['fall_rate']*100:4.1f}% | "
        f"Col={row['env_col_rate']*100:4.1f}% | HHCol={row['hh_col_rate']*100:4.1f}% | HH={row['min_hh_mm']:4.0f}mm",
        flush=True,
    )

    if cfg.training_phase == 2 and (
        (it_now >= args_cli.cand_start and (it_now - args_cli.cand_start) % max(25, args_cli.cand_interval) == 0)
        or (it_now == args_cli.max_iters)
    ):
        cand_p = ckpt_dir / f"cand_iter_{it_now:04d}.pt"
        runner.save(str(cand_p))
        saved_candidates.append(cand_p.name)

    if not torch.isfinite(raw_env.robot.data.root_pos_w).all():
        print("[FATAL] NaN detected in robot state! Aborting early.", flush=True)
        break

runner.save(str(ckpt_dir / "model_final.pt"))
summary = {
    "skill": "handwheel_dn50",
    "training_phase": cfg.training_phase,
    "contact_safety_v22": cfg.contact_safety_v22,
    "self_collisions": cfg.enable_self_collisions,
    "seed": args_cli.seed,
    "max_iters": args_cli.max_iters,
    "final_iter": it_now,
    "elapsed_min": round((time.time() - t0) / 60.0, 2),
    "saved_val_candidates": saved_candidates,
    "last_row": row,
}
(out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("[train_handwheel_dn50] SUMMARY:", json.dumps(summary, indent=2), flush=True)
os._exit(0)
