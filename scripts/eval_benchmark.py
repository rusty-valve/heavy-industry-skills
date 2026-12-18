"""Unified Multi-Seed Reproducible Benchmark & Val-Selection Evaluator for Rusty Valve Heavy-Industry Skills.

Evaluates all 4 released policies (plus zero-teleport `Stage 2 -> Task B` handoff) under the exact same
frozen physics (200 Hz simulation, 50 Hz control, 1,085 active inter-limb PhysX self-collision pairs,
11x11 Left<->Right hand ContactSensors, and 200 Hz 42:1 worm-gear reverse self-locking):

  1. `--task lever_dn25`:
       - Held-out `Test=57` (`Val=46` for `select_val`), 1 independent episode/pose, `14.0 & 25.0 N*m`.
       - Optional OOD stance perturbation (`--ood-xy 0.01 --ood-yaw 1.5`).
  2. `--task handwheel_dn50`:
       - Held-out `Test=53` (`Val=42` for `select_val`), 1 independent episode/pose, unified `60.0 s` horizon,
         `1.0x (1.84 N*m wheel / 45 N*m stem)` & `2.0x (3.69 N*m wheel / 90 N*m stem)`.
  3. `--task reach_rim`:
       - Held-out `Test=53` real post-walk arrival states (`init_banks/walk_arrival_bank.pt`).
       - Fixes the off-by-one `DirectRLEnv` timeout reset bug by setting `cfg.episode_length_s = 10.0` while
         stepping `175` steps (`3.50 s`), recording BOTH `lock_rim_dist_mm` at grasp lock (`ready_streak == 10`)
         AND true un-reset `end_3_5s_rim_dist_mm` at `t = 3.50 s`!
  4. `--task stage2_to_handwheel`:
       - Zero-teleport chained evaluation (`--ckpt-reach` -> `--ckpt`) starting from `Test=53` real post-walk
         states in `init_banks/walk_arrival_bank.pt`, preserving planted-leg PD targets (`0.0000 rad` transition
         jump) and evaluating `--open-turns` (e.g. `2.5` emergency micro-leak shutoff & `10.5` full closure).

Usage:
  ${ISAACLAB_SH} -p scripts/eval_benchmark.py --task lever_dn25 --mode eval \
    --ckpt checkpoints/lever_dn25_v3_2_deploy.pt --seeds 101,202,303 --out eval_reports/lever_dn25_test.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from isaaclab.app import AppLauncher
from rv_heavy_skills.paths import DEFAULT_ASSETS_DIR, EVAL_REPORTS_DIR, INIT_BANKS_DIR

parser = argparse.ArgumentParser(description="Unified Multi-Seed Benchmark Evaluator for Rusty Valve Heavy-Industry Skills.")
parser.add_argument("--task", required=True, choices=("lever_dn25", "handwheel_dn50", "reach_rim", "stage2_to_handwheel"))
parser.add_argument("--mode", choices=("eval", "select_val"), default="eval")
parser.add_argument("--ckpt", required=True, help="Checkpoint .pt file (or candidate dir for --mode select_val)")
parser.add_argument("--ckpt-reach", default="", help="Stage 2 Reach-to-Rim .pt (required for --task stage2_to_handwheel)")
parser.add_argument("--v22-safety", action="store_true", help="Match v2.2 contact-safety env flag for handwheel_dn50")
parser.add_argument("--split", choices=("test", "val", "train", "all"), default="test")
parser.add_argument("--seeds", type=str, default="101,202,303", help="Comma-separated evaluation seeds")
parser.add_argument("--torques", type=str, default="14.0,25.0", help="Breakaway torques (N*m) for lever_dn25")
parser.add_argument("--scales", type=str, default="1.0,2.0", help="Resistance scales for handwheel_dn50 / stage2_to_handwheel")
parser.add_argument("--open-turns", type=str, default="2.5,10.5", help="Initial open turns for stage2_to_handwheel")
parser.add_argument("--episode-s", type=float, default=60.0, help="Unified episode horizon (s) for handwheel_dn50")
parser.add_argument("--reach-horizon-s", type=float, default=3.5, help="Evaluation rollout horizon (s) for reach_rim")
parser.add_argument("--ood-xy", type=float, default=0.0, help="Optional OOD pelvis XY perturbation (m) for lever_dn25")
parser.add_argument("--ood-yaw", type=float, default=0.0, help="Optional OOD pelvis yaw perturbation (deg) for lever_dn25")
parser.add_argument("--assets-dir", type=str, default=str(DEFAULT_ASSETS_DIR))
parser.add_argument("--arrival-bank", type=str, default=str(INIT_BANKS_DIR / "walk_arrival_bank.pt"))
parser.add_argument("--out", type=str, default="", help="Output JSON file path (or output directory for select_val)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import torch

from rv_heavy_skills.physics.selfcol_utils import SPLIT_SEED, split_pose_indices
from rv_heavy_skills.standalone_policy import StandalonePolicy

seeds = [int(s.strip()) for s in args_cli.seeds.split(",") if s.strip()]
assets_dir = Path(args_cli.assets_dir).resolve()


def build_joint_groups(robot) -> dict:
    spec = {
        "shoulder_pitch": (["left_shoulder_pitch_joint", "right_shoulder_pitch_joint"], 25.0),
        "shoulder_roll": (["left_shoulder_roll_joint", "right_shoulder_roll_joint"], 25.0),
        "shoulder_yaw": (["left_shoulder_yaw_joint", "right_shoulder_yaw_joint"], 25.0),
        "elbow": (["left_elbow_joint", "right_elbow_joint"], 25.0),
        "wrist_roll": (["left_wrist_roll_joint", "right_wrist_roll_joint"], 25.0),
        "wrist_pitch": (["left_wrist_pitch_joint", "right_wrist_pitch_joint"], 5.0),
        "wrist_yaw": (["left_wrist_yaw_joint", "right_wrist_yaw_joint"], 5.0),
        "waist_yaw": (["waist_yaw_joint"], 88.0),
        "waist_rp": (["waist_roll_joint", "waist_pitch_joint"], 35.0),
        "hip_py": (["left_hip_pitch_joint", "right_hip_pitch_joint", "left_hip_yaw_joint", "right_hip_yaw_joint"], 88.0),
        "hip_roll_knee": (["left_hip_roll_joint", "right_hip_roll_joint", "left_knee_joint", "right_knee_joint"], 139.0),
        "ankle": (["left_ankle_pitch_joint", "right_ankle_pitch_joint", "left_ankle_roll_joint", "right_ankle_roll_joint"], 35.0),
    }
    return {k: ([robot.find_joints([jn])[0][0] for jn in jnames], lim) for k, (jnames, lim) in spec.items()}


def discover_val_candidates(ckpt_arg: str) -> list[Path]:
    """Strictly deterministic Val candidate discovery: prefers fixed-iteration `cand_iter_*.pt` only!"""
    p = Path(ckpt_arg).resolve()
    if p.is_dir():
        cands = sorted(p.glob("cand_iter_*.pt"))
        if not cands:
            mf = p / "model_final.pt"
            cands = [mf] if mf.is_file() else sorted(p.glob("*.pt"))
    else:
        cands = [Path(x.strip()).resolve() for x in ckpt_arg.split(",") if x.strip()]
    seen, out = set(), []
    for cp in cands:
        if cp.is_file() and cp not in seen:
            seen.add(cp)
            out.append(cp)
    assert out, f"No candidate .pt files found in {ckpt_arg}!"
    return out


def aggregate_seed_dicts(seed_runs: list[dict], subkeys: list[str]) -> dict:
    """Compute `{mean, std, min, max}` across seeds for all scalar numeric metrics under each subkey."""
    agg: dict = {}
    for sk in subkeys:
        dicts = [sr[sk] for sr in seed_runs if sk in sr]
        if not dicts:
            continue
        sk_agg: dict = {}
        for k, v0 in dicts[0].items():
            if isinstance(v0, (int, float)) and not isinstance(v0, bool):
                vals = [float(d[k]) for d in dicts]
                sk_agg[k] = {
                    "mean": round(float(np.mean(vals)), 3),
                    "std": round(float(np.std(vals, ddof=0)), 3),
                    "min": round(float(np.min(vals)), 3),
                    "max": round(float(np.max(vals)), 3),
                }
        agg[sk] = sk_agg
    return agg


# ==============================================================================
# TASK 1: DN25 CHEATER-BAR LEVER VALVE (`lever_dn25`)
# ==============================================================================
if args_cli.task == "lever_dn25":
    from rv_heavy_skills.envs.lever_dn25_env import LeverValveV2Env, LeverValveV2EnvCfg

    torques = [float(t) for t in args_cli.torques.split(",") if t.strip()]
    eval_split = "val" if args_cli.mode == "select_val" else args_cli.split
    bank_p = INIT_BANKS_DIR / "grasp_init_bank_A.pt"
    b_meta = torch.load(str(bank_p), map_location="cpu")
    N = int(split_pose_indices(int(b_meta["count"]), eval_split, seed=SPLIT_SEED).numel())

    cfg = LeverValveV2EnvCfg()
    cfg.scene.num_envs = N
    cfg.step1_dir = str(assets_dir)
    cfg.bank_path = str(bank_p)
    cfg.bank_split = eval_split
    cfg.sequential_poses = True
    cfg.enable_self_collisions = True
    cfg.slow_close_mode = True
    cfg.eval_ood_xy_m = float(args_cli.ood_xy)
    cfg.eval_ood_yaw_deg = float(args_cli.ood_yaw)
    cfg.enable_curriculum = False
    cfg.enable_dr = False
    cfg.fixed_torque_nm = torques[0]

    raw_env = LeverValveV2Env(cfg=cfg)
    jgroups = build_joint_groups(raw_env.robot)
    waist_yaw_id = raw_env.robot.find_joints(["waist_yaw_joint"])[0][0]

    # 1.0 s quiet standing torque baseline
    torch.manual_seed(seeds[0])
    raw_env.reset()
    sw, sl, sa = [], [], []
    z_act = torch.zeros((N, 29), device="cuda:0")
    for _ in range(50):
        with torch.no_grad():
            raw_env.step(z_act)
        tau = torch.abs(raw_env.robot.data.applied_torque)
        sw.append(tau[:, raw_env.waist3_ids].mean().item())
        sl.append(tau[:, raw_env.leg12_ids].mean().item())
        sa.append(tau[:, raw_env.arm14_ids].mean().item())
    base_w, base_l, base_a = float(np.mean(sw)), float(np.mean(sl)), float(np.mean(sa))

    def eval_lever_once(pol: StandalonePolicy, seed: int) -> dict:
        dt_ctrl = raw_env.cfg.sim.dt * raw_env.cfg.decimation
        max_steps = int(round(raw_env.cfg.episode_length_s / dt_ctrl))
        out_s: dict = {"seed": seed}
        for t_nm in torques:
            raw_env.cfg.fixed_torque_nm = t_nm
            torch.manual_seed(seed)
            np.random.seed(seed)
            obs_dict, _ = raw_env.reset()
            obs = obs_dict["policy"]

            pelvis0 = raw_env.robot.data.root_pos_w[:, :3].clone()
            wyaw0 = raw_env.robot.data.joint_pos[:, waist_yaw_id].clone()
            fallen_any = torch.zeros((N,), dtype=torch.bool, device="cuda:0")
            max_deg = torch.zeros((N,), device="cuda:0")
            max_env_f = torch.zeros((N,), device="cuda:0")
            max_hh_f = torch.zeros((N,), device="cuda:0")
            worst_body_f = torch.zeros((len(raw_env.env_c),), device="cuda:0")
            t_to_88 = torch.full((N,), -1.0, device="cuda:0")
            vel_at_88 = torch.full((N,), -1.0, device="cuda:0")
            peak_vel = torch.zeros((N,), device="cuda:0")
            max_dx_p = torch.zeros((N,), device="cuda:0")
            max_dy_p = torch.zeros((N,), device="cuda:0")
            max_dz_sq = torch.zeros((N,), device="cuda:0")
            max_wyaw = torch.zeros((N,), device="cuda:0")

            jg_peak = {k: 0.0 for k in jgroups}
            jg_sat_num = {k: 0.0 for k in jgroups}
            jg_sat_den = {k: 0.0 for k in jgroups}
            tw_l, tl_l, ta_l, hf_l, hdf_l, gap_l = [], [], [], [], [], []
            prev_fr = torch.zeros((N,), device="cuda:0")
            prev_fl = torch.zeros((N,), device="cuda:0")

            for step in range(max_steps):
                act = pol(obs)
                with torch.no_grad():
                    obs_dict, _, _, _, _ = raw_env.step(act)
                obs = obs_dict["policy"]

                v_deg = raw_env.valve.data.joint_pos[:, raw_env.v_dof] * (180.0 / math.pi)
                v_vel = torch.abs(raw_env.valve.data.joint_vel[:, raw_env.v_dof] * (180.0 / math.pi))
                max_deg = torch.maximum(max_deg, v_deg)
                peak_vel = torch.maximum(peak_vel, v_vel)
                first_88 = (v_deg >= 88.0) & (t_to_88 < 0.0)
                t_to_88 = torch.where(first_88, torch.full_like(t_to_88, (step + 1) * dt_ctrl), t_to_88)
                vel_at_88 = torch.where(first_88, v_vel, vel_at_88)

                pz = raw_env.robot.data.root_pos_w[:, 2]
                tcos = (-raw_env.robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)
                fallen_any |= (pz < 0.45) | (tcos < math.cos(math.radians(45.0)))

                dp = raw_env.robot.data.root_pos_w[:, :3] - pelvis0
                max_dx_p = torch.maximum(max_dx_p, torch.abs(dp[:, 0]))
                max_dy_p = torch.maximum(max_dy_p, torch.abs(dp[:, 1]))
                max_dz_sq = torch.maximum(max_dz_sq, torch.clamp(-dp[:, 2], min=0.0))
                max_wyaw = torch.maximum(
                    max_wyaw, torch.abs(raw_env.robot.data.joint_pos[:, waist_yaw_id] - wyaw0) * (180.0 / math.pi)
                )

                net_f = raw_env.robot_contact.data.net_forces_w
                env_f_mat = torch.linalg.norm(net_f[:, raw_env.env_c, :], dim=-1)
                max_env_f = torch.maximum(max_env_f, env_f_mat.max(dim=-1).values)
                max_hh_f = torch.maximum(max_hh_f, raw_env.get_hand_to_hand_force())
                worst_body_f = torch.maximum(worst_body_f, env_f_mat.max(dim=0).values)

                fr = torch.linalg.norm(net_f[:, raw_env.r_hand_c, :].sum(dim=1), dim=-1)
                fl = torch.linalg.norm(net_f[:, raw_env.l_hand_c, :].sum(dim=1), dim=-1)
                hf_l.append(torch.maximum(fr, fl).cpu().numpy())
                if step > 0:
                    hdf_l.append((0.5 * (torch.abs(fr - prev_fr) + torch.abs(fl - prev_fl))).cpu().numpy())
                prev_fr.copy_(fr)
                prev_fl.copy_(fl)

                tau = torch.abs(raw_env.robot.data.applied_torque)
                for k, (ids, lim) in jgroups.items():
                    tk = tau[:, ids]
                    jg_peak[k] = max(jg_peak[k], float(tk.max().item()))
                    jg_sat_num[k] += float((tk >= 0.95 * lim).float().sum().item())
                    jg_sat_den[k] += float(tk.numel())

                turning = (v_deg > 1.0) & (v_deg < 88.0) & (~fallen_any)
                if turning.any():
                    tw_l.append(tau[turning][:, raw_env.waist3_ids].mean().item())
                    tl_l.append(tau[turning][:, raw_env.leg12_ids].mean().item())
                    ta_l.append(tau[turning][:, raw_env.arm14_ids].mean().item())

                _, _, dr, dl = raw_env._compute_grip_geometry()
                gap_l.append((0.5 * (dr + dl) * 1000.0).cpu().numpy())

            succ = (max_deg >= 88.0) & (~fallen_any)
            succ_zcol = succ & (max_env_f <= 1.0) & (max_hh_f <= 2.0)
            valid_t = t_to_88[t_to_88 > 0.0].cpu().numpy()
            valid_v88 = vel_at_88[vel_at_88 >= 0.0].cpu().numpy()
            hf_arr = np.concatenate(hf_l)
            hdf_arr = np.concatenate(hdf_l)
            gap_arr = np.concatenate(gap_l)
            wb_name = raw_env.robot_contact.body_names[raw_env.env_c[int(worst_body_f.argmax().item())]]
            tw = float(np.mean(tw_l)) if tw_l else base_w
            tl = float(np.mean(tl_l)) if tl_l else base_l
            ta = float(np.mean(ta_l)) if ta_l else base_a

            out_s[f"{int(t_nm)}Nm"] = {
                "torque_Nm": t_nm,
                "num_episodes": N,
                "success_rate_pct": round(float(succ.float().mean().item() * 100.0), 2),
                "zero_col_success_rate_pct": round(float(succ_zcol.float().mean().item() * 100.0), 2),
                "mean_max_valve_deg": round(float(max_deg.mean().item()), 2),
                "fall_rate_pct": round(float(fallen_any.float().mean().item() * 100.0), 2),
                "median_turn_time_s": round(float(np.median(valid_t)), 2) if len(valid_t) else -1.0,
                "mean_turn_time_s": round(float(np.mean(valid_t)), 2) if len(valid_t) else -1.0,
                "pct_close_time_ge_2s": round(float(np.mean(valid_t >= 2.0) * 100.0), 2) if len(valid_t) else 0.0,
                "p95_peak_vel_deg_s": round(float(np.percentile(peak_vel.cpu().numpy(), 95)), 1),
                "median_impact_vel_at_88deg_deg_s": round(float(np.median(valid_v88)), 1) if len(valid_v88) else -1.0,
                "p95_hand_net_force_N": round(float(np.percentile(hf_arr, 95)), 1),
                "peak_hand_net_force_N": round(float(np.max(hf_arr)), 1),
                "mean_hand_force_jerk_N_per_step": round(float(np.mean(hdf_arr)), 1),
                "median_pocket_gap_mm": round(float(np.median(gap_arr)), 2),
                "env_collision_episodes_pct": round(float((max_env_f > 1.0).float().mean().item() * 100.0), 2),
                "peak_env_collision_N": round(float(max_env_f.max().item()), 3),
                "worst_env_collision_body": wb_name,
                "hand_to_hand_col_episodes_pct": round(float((max_hh_f > 2.0).float().mean().item() * 100.0), 2),
                "peak_hand_to_hand_N": round(float(max_hh_f.max().item()), 2),
                "excess_waist_above_stand_Nm": round(tw - base_w, 2),
                "excess_leg_above_stand_Nm": round(tl - base_l, 2),
                "turning_mean_arm_Nm": round(ta, 2),
                "mean_pelvis_shift_x_cm": round(float(max_dx_p.mean().item() * 100.0), 2),
                "mean_waist_yaw_twist_deg": round(float(max_wyaw.mean().item()), 1),
                "per_joint_peak_and_sat": {
                    k: {
                        "limit_Nm": jgroups[k][1],
                        "peak_Nm": round(jg_peak[k], 2),
                        "sat_pct_ge95": round(100.0 * jg_sat_num[k] / max(jg_sat_den[k], 1.0), 3),
                    }
                    for k in jgroups
                },
            }
        return out_s

    t_keys = [f"{int(t)}Nm" for t in torques]
    if args_cli.mode == "select_val":
        out_dir = Path(args_cli.out).resolve() if args_cli.out else Path(args_cli.ckpt).resolve().parent
        out_dir.mkdir(parents=True, exist_ok=True)
        cands = discover_val_candidates(args_cli.ckpt)
        rankings = []
        for cp in cands:
            pol = StandalonePolicy(cp, obs_dim=106, critic_dim=115, act_dim=29, device="cuda:0")
            rep = eval_lever_once(pol, seeds[0])
            zcol = float(np.mean([rep[k]["zero_col_success_rate_pct"] for k in t_keys]))
            min_zcol = float(np.min([rep[k]["zero_col_success_rate_pct"] for k in t_keys]))
            raw_sr = float(np.mean([rep[k]["success_rate_pct"] for k in t_keys]))
            fall = float(np.mean([rep[k]["fall_rate_pct"] for k in t_keys]))
            hh = float(np.mean([rep[k]["hand_to_hand_col_episodes_pct"] for k in t_keys]))
            envc = float(np.mean([rep[k]["env_collision_episodes_pct"] for k in t_keys]))
            slow = float(np.mean([rep[k]["pct_close_time_ge_2s"] for k in t_keys]))
            max_sat = max(rep[k]["per_joint_peak_and_sat"][jg]["sat_pct_ge95"] for k in t_keys for jg in jgroups)
            score = 1.0 * zcol + 0.35 * min_zcol + 0.20 * raw_sr - 1.8 * fall - 1.0 * hh - 0.5 * envc + 0.12 * slow - 0.25 * max_sat
            rankings.append({
                "checkpoint": str(cp),
                "name": cp.name,
                "val_score": round(score, 3),
                "mean_zero_col_SR_pct": round(zcol, 2),
                "min_zero_col_SR_pct": round(min_zcol, 2),
                "mean_SR_pct": round(raw_sr, 2),
                "mean_fall_pct": round(fall, 2),
                "mean_hh_col_pct": round(hh, 2),
                "mean_env_col_pct": round(envc, 2),
                "mean_slow_ge2s_pct": round(slow, 2),
                "details": rep,
            })
            print(f"[SELECT_VAL lever_dn25] {cp.name} -> score={score:.2f} | zcol={zcol:.1f}% | 14Nm={rep[t_keys[0]]['zero_col_success_rate_pct']:.1f}%", flush=True)
        rankings.sort(key=lambda r: r["val_score"], reverse=True)
        winner = rankings[0]
        dst = out_dir / "model_val_selected.pt"
        shutil.copy2(winner["checkpoint"], dst)
        sel_json = out_dir / "val_selection_lever_dn25.json"
        sel_json.write_text(json.dumps({
            "task": "lever_dn25",
            "split": "val",
            "val_poses": N,
            "selected_checkpoint": winner["name"],
            "saved_to": str(dst),
            "winner_val_score": winner["val_score"],
            "rankings": rankings,
        }, indent=2), encoding="utf-8")
        print(f"[SELECT_VAL lever_dn25] WINNER: {winner['name']} -> {dst}", flush=True)
        os._exit(0)
    else:
        ckpt_p = Path(args_cli.ckpt).resolve()
        pol = StandalonePolicy(ckpt_p, obs_dim=106, critic_dim=115, act_dim=29, device="cuda:0")
        seed_runs = [eval_lever_once(pol, sd) for sd in seeds]
        agg = aggregate_seed_dicts(seed_runs, t_keys)
        report = {
            "task": "lever_dn25",
            "checkpoint": ckpt_p.name,
            "checkpoint_infos_skill_id": pol.infos.get("skill_id", ""),
            "split": eval_split,
            "num_poses": N,
            "one_per_pose_independent": True,
            "self_collisions_enabled": True,
            "ood_xy_m": cfg.eval_ood_xy_m,
            "ood_yaw_deg": cfg.eval_ood_yaw_deg,
            "seeds": seeds,
            "quiet_stand_baseline_Nm": {"waist": round(base_w, 2), "leg": round(base_l, 2), "arm": round(base_a, 2)},
            "aggregate_mean_std": agg,
            "per_seed": seed_runs,
        }
        out_p = Path(args_cli.out).resolve() if args_cli.out else (EVAL_REPORTS_DIR / f"lever_dn25_{eval_split}.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[EVAL lever_dn25] Saved -> {out_p}", flush=True)
        print(json.dumps(agg, indent=2), flush=True)
        os._exit(0)


# ==============================================================================
# TASK 2: DN50 42:1 WORM-GEAR HANDWHEEL (`handwheel_dn50`)
# ==============================================================================
if args_cli.task == "handwheel_dn50":
    from rv_heavy_skills.envs.handwheel_dn50_env import HandwheelValveV2Env, HandwheelValveV2EnvCfg

    scales = [float(s) for s in args_cli.scales.split(",") if s.strip()]
    eval_split = "val" if args_cli.mode == "select_val" else args_cli.split
    bank_p = INIT_BANKS_DIR / "grasp_init_bank_B.pt"
    b_meta = torch.load(str(bank_p), map_location="cpu")
    N = int(split_pose_indices(int(b_meta["count"]), eval_split, seed=SPLIT_SEED).numel())

    cfg = HandwheelValveV2EnvCfg()
    cfg.scene.num_envs = N
    cfg.episode_length_s = float(args_cli.episode_s)
    cfg.step1_dir = str(assets_dir)
    cfg.bank_path = str(bank_p)
    cfg.bank_split = eval_split
    cfg.sequential_poses = True
    cfg.enable_self_collisions = True
    cfg.contact_safety_v22 = bool(args_cli.v22_safety)
    cfg.eval_full_10_5_turns = True
    cfg.enable_dr = False
    cfg.fixed_res_scale = scales[0]

    raw_env = HandwheelValveV2Env(cfg=cfg)
    jgroups = build_joint_groups(raw_env.robot)

    torch.manual_seed(seeds[0])
    raw_env.reset()
    sw, sl, sa = [], [], []
    z_act = torch.zeros((N, 31), device="cuda:0")
    for _ in range(50):
        with torch.no_grad():
            raw_env.step(z_act)
        tau = torch.abs(raw_env.robot.data.applied_torque)
        sw.append(tau[:, raw_env.waist3_ids].mean().item())
        sl.append(tau[:, raw_env.leg12_ids].mean().item())
        sa.append(tau[:, raw_env.arm14_ids].mean().item())
    base_w, base_l, base_a = float(np.mean(sw)), float(np.mean(sl)), float(np.mean(sa))

    def eval_handwheel_once(pol: StandalonePolicy, seed: int) -> dict:
        dt_ctrl = raw_env.cfg.sim.dt * raw_env.cfg.decimation
        max_steps = int(round(raw_env.cfg.episode_length_s / dt_ctrl))
        out_s: dict = {"seed": seed}

        for sc in scales:
            raw_env.cfg.fixed_res_scale = sc
            torch.manual_seed(seed)
            np.random.seed(seed)
            obs_dict, _ = raw_env.reset()
            obs = obs_dict["policy"]

            alive_mask = torch.ones((N,), dtype=torch.bool, device="cuda:0")
            task_done_mask = torch.zeros((N,), dtype=torch.bool, device="cuda:0")
            close_hold_steps = torch.zeros((N,), dtype=torch.long, device="cuda:0")
            fallen_any = torch.zeros((N,), dtype=torch.bool, device="cuda:0")
            max_ball_deg = torch.zeros((N,), device="cuda:0")
            max_turns = torch.zeros((N,), device="cuda:0")
            prev_turns = torch.zeros((N,), device="cuda:0")
            r_work_turns = torch.zeros((N,), device="cuda:0")
            l_work_turns = torch.zeros((N,), device="cuda:0")
            max_env_f = torch.zeros((N,), device="cuda:0")
            max_hh_f = torch.zeros((N,), device="cuda:0")
            spoke_jam_steps = torch.zeros((N,), device="cuda:0")
            gear_real_steps = torch.zeros((N,), device="cuda:0")
            regrips_ep = torch.zeros((N,), device="cuda:0")
            min_hh_mm = torch.full((N,), 999.0, device="cuda:0")
            t_to_88ball = torch.full((N,), -1.0, device="cuda:0")
            peak_vel_rev = torch.zeros((N,), device="cuda:0")

            jg_keys = list(jgroups.keys())
            jg_peak_t = {k: torch.zeros((), device="cuda:0") for k in jg_keys}
            jg_sat_num_t = {k: torch.zeros((), device="cuda:0") for k in jg_keys}
            jg_sat_den_t = {k: torch.zeros((), device="cuda:0") for k in jg_keys}
            hand_f_mat = torch.full((max_steps, N), -1.0, device="cuda:0")
            turn_w_sum = torch.zeros((), device="cuda:0")
            turn_l_sum = torch.zeros((), device="cuda:0")
            turn_a_sum = torch.zeros((), device="cuda:0")
            turn_cnt = torch.zeros((), device="cuda:0")
            post_grip_sum = torch.zeros((), device="cuda:0")
            post_f_sum = torch.zeros((), device="cuda:0")
            post_cnt = torch.zeros((), device="cuda:0")

            for step in range(max_steps):
                act = pol(obs)
                with torch.no_grad():
                    obs_dict, _, terminated, truncated, _ = raw_env.step(act)
                obs = obs_dict["policy"]
                dones = terminated | truncated

                active_eval = alive_mask & (~task_done_mask)
                if step % 25 == 0 and not active_eval.any():
                    break

                b_deg = raw_env.valve.data.joint_pos[:, raw_env.b_dof] * (180.0 / math.pi)
                turns = (raw_env.valve.data.joint_pos[:, raw_env.w_dof] * (180.0 / math.pi) - raw_env.start_wheel_deg) / 360.0
                w_vel_rev = torch.abs(raw_env.valve.data.joint_vel[:, raw_env.w_dof] / (2.0 * math.pi))
                t_now = (step + 1) * dt_ctrl

                pz = raw_env.robot.data.root_pos_w[:, 2]
                tilt_cos = (-raw_env.robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)
                tilt_deg = torch.rad2deg(torch.acos(tilt_cos))
                fell_now = (pz < 0.45) | (tilt_deg > 40.0) | (dones.bool() & (step < max_steps - 2))
                newly_fallen = active_eval & fell_now
                fallen_any |= newly_fallen
                alive_mask &= ~newly_fallen
                active_eval = alive_mask & (~task_done_mask)

                dturn = torch.clamp(turns - prev_turns, min=0.0)
                prev_turns = torch.where(active_eval, turns, prev_turns)

                net_f = raw_env.robot_contact.data.net_forces_w
                fr = torch.linalg.norm(net_f[:, raw_env.r_hand_c, :].sum(dim=1), dim=-1)
                fl = torch.linalg.norm(net_f[:, raw_env.l_hand_c, :].sum(dim=1), dim=-1)
                r_work_turns = torch.where(active_eval & (b_deg < 88.0) & (fr >= fl), r_work_turns + dturn, r_work_turns)
                l_work_turns = torch.where(active_eval & (b_deg < 88.0) & (fl > fr), l_work_turns + dturn, l_work_turns)

                max_ball_deg = torch.where(active_eval, torch.maximum(max_ball_deg, b_deg), max_ball_deg)
                max_turns = torch.where(active_eval, torch.maximum(max_turns, turns), max_turns)
                peak_vel_rev = torch.where(active_eval, torch.maximum(peak_vel_rev, w_vel_rev), peak_vel_rev)

                hh_now = raw_env._compute_min_interhand_dist() * 1000.0
                min_hh_mm = torch.where(active_eval, torch.minimum(min_hh_mm, hh_now), min_hh_mm)

                hit_88 = active_eval & (b_deg >= 88.0) & (t_to_88ball < 0.0)
                t_to_88ball = torch.where(hit_88, torch.full_like(t_to_88ball, t_now), t_to_88ball)

                f_env = torch.linalg.norm(net_f[:, raw_env.env_c, :], dim=-1).max(dim=-1).values
                max_env_f = torch.where(active_eval, torch.maximum(max_env_f, f_env), max_env_f)
                f_hh = raw_env.get_hand_to_hand_force()
                max_hh_f = torch.where(active_eval, torch.maximum(max_hh_f, f_hh), max_hh_f)

                _, sp_jam, gr_jam = raw_env._detect_spoke_gearbox_jam()
                spoke_jam_steps += (active_eval & sp_jam).float()
                gear_real_steps += (active_eval & gr_jam).float()
                regrips_ep = torch.where(active_eval, torch.maximum(regrips_ep, raw_env.ep_regrips), regrips_ep)
                hand_f_mat[step] = torch.where(active_eval, torch.maximum(fr, fl), torch.full_like(fr, -1.0))

                act_f = active_eval.float()
                n_act = act_f.sum()
                tau = torch.abs(raw_env.robot.data.applied_torque)
                for k, (ids, lim) in jgroups.items():
                    tk = tau[:, ids] * act_f.unsqueeze(-1)
                    jg_peak_t[k] = torch.maximum(jg_peak_t[k], tk.max())
                    jg_sat_num_t[k] += ((tk >= 0.95 * lim) & active_eval.unsqueeze(-1)).float().sum()
                    jg_sat_den_t[k] += n_act * len(ids)

                turning = active_eval & (b_deg < 88.0)
                t_f = turning.float()
                turn_w_sum += (tau[:, raw_env.waist3_ids].mean(dim=-1) * t_f).sum()
                turn_l_sum += (tau[:, raw_env.leg12_ids].mean(dim=-1) * t_f).sum()
                turn_a_sum += (tau[:, raw_env.arm14_ids].mean(dim=-1) * t_f).sum()
                turn_cnt += t_f.sum()

                post_m = active_eval & (b_deg >= 88.5)
                p_f = post_m.float()
                post_grip_sum += (0.5 * (raw_env.grip_r + raw_env.grip_l) * p_f).sum()
                post_f_sum += (0.5 * (fr + fl) * p_f).sum()
                post_cnt += p_f.sum()

                close_hold_steps = torch.where(active_eval & (b_deg >= 88.0), close_hold_steps + 1, torch.zeros_like(close_hold_steps))
                task_done_mask |= (close_hold_steps >= 75)

            succ = (max_ball_deg >= 88.0) & (~fallen_any)
            succ_clean = succ & (max_env_f <= 1.0) & (max_hh_f <= 2.0) & (spoke_jam_steps == 0.0) & (gear_real_steps == 0.0)
            valid_t88 = t_to_88ball[succ].cpu().numpy()
            hf_valid = hand_f_mat[hand_f_mat >= 0.0].cpu().numpy()
            hf_arr = hf_valid if hf_valid.size > 0 else np.zeros(1)
            tc_val = float(turn_cnt.item())
            tw = float(turn_w_sum.item()) / tc_val if tc_val > 0 else base_w
            tl = float(turn_l_sum.item()) / tc_val if tc_val > 0 else base_l
            ta = float(turn_a_sum.item()) / tc_val if tc_val > 0 else base_a
            pc_val = float(post_cnt.item())
            tot_w_sum = float((r_work_turns + l_work_turns).sum().item()) + 1e-6

            out_s[f"{sc:.1f}x"] = {
                "res_scale": sc,
                "breakaway_wheel_Nm": round(sc * raw_env.nom_breakaway_nm, 2),
                "num_episodes": N,
                "episode_s": raw_env.cfg.episode_length_s,
                "full_10_5_turn_SR_pct": round(float(succ.float().mean().item() * 100.0), 2),
                "zero_col_zero_jam_SR_pct": round(float(succ_clean.float().mean().item() * 100.0), 2),
                "mean_turns": round(float(max_turns.mean().item()), 2),
                "median_turns": round(float(max_turns.median().item()), 2),
                "mean_ball_deg": round(float(max_ball_deg.mean().item()), 2),
                "median_time_to_close_s": round(float(np.median(valid_t88)), 2) if len(valid_t88) else -1.0,
                "mean_time_to_close_s": round(float(np.mean(valid_t88)), 2) if len(valid_t88) else -1.0,
                "p95_peak_wheel_vel_rev_s": round(float(np.percentile(peak_vel_rev.cpu().numpy(), 95)), 3),
                "right_work_share_pct": round(float(r_work_turns.sum().item()) / tot_w_sum * 100.0, 1),
                "left_work_share_pct": round(float(l_work_turns.sum().item()) / tot_w_sum * 100.0, 1),
                "mean_regrips_per_ep": round(float(regrips_ep.mean().item()), 2),
                "min_interhand_dist_median_mm": round(float(min_hh_mm.median().item()), 1),
                "min_interhand_dist_p5_mm": round(float(np.percentile(min_hh_mm.cpu().numpy(), 5)), 1),
                "hand_to_hand_col_episodes_pct": round(float((max_hh_f > 2.0).float().mean().item() * 100.0), 2),
                "peak_hand_to_hand_N": round(float(max_hh_f.max().item()), 2),
                "spoke_jam_episodes_pct": round(float((spoke_jam_steps > 0.0).float().mean().item() * 100.0), 2),
                "gearbox_real_episodes_pct": round(float((gear_real_steps > 0.0).float().mean().item() * 100.0), 2),
                "fall_rate_pct": round(float(fallen_any.float().mean().item() * 100.0), 2),
                "env_collision_gt1N_episodes_pct": round(float((max_env_f > 1.0).float().mean().item() * 100.0), 2),
                "env_collision_gt2_5N_episodes_pct": round(float((max_env_f > 2.5).float().mean().item() * 100.0), 2),
                "peak_env_collision_N": round(float(max_env_f.max().item()), 2),
                "p95_hand_net_force_N": round(float(np.percentile(hf_arr, 95)), 1),
                "peak_hand_net_force_N": round(float(np.max(hf_arr)), 1),
                "post_close_mean_grip": round(float(post_grip_sum.item()) / pc_val, 3) if pc_val > 0 else -1.0,
                "post_close_mean_hand_force_N": round(float(post_f_sum.item()) / pc_val, 1) if pc_val > 0 else -1.0,
                "excess_waist_above_stand_Nm": round(tw - base_w, 2),
                "excess_leg_above_stand_Nm": round(tl - base_l, 2),
                "turning_mean_arm_Nm": round(ta, 2),
                "per_joint_peak_and_sat": {
                    k: {
                        "limit_Nm": jgroups[k][1],
                        "peak_Nm": round(float(jg_peak_t[k].item()), 2),
                        "sat_pct_ge95": round(
                            100.0 * float(jg_sat_num_t[k].item()) / max(float(jg_sat_den_t[k].item()), 1.0), 3
                        ),
                    }
                    for k in jg_keys
                },
            }
        return out_s

    s_keys = [f"{sc:.1f}x" for sc in scales]
    if args_cli.mode == "select_val":
        out_dir = Path(args_cli.out).resolve() if args_cli.out else Path(args_cli.ckpt).resolve().parent
        out_dir.mkdir(parents=True, exist_ok=True)
        cands = discover_val_candidates(args_cli.ckpt)
        rankings = []
        for cp in cands:
            pol = StandalonePolicy(cp, obs_dim=124, critic_dim=134, act_dim=31, device="cuda:0")
            rep = eval_handwheel_once(pol, seeds[0])
            vals = [rep[k] for k in s_keys]
            raw_sr = float(np.mean([v["full_10_5_turn_SR_pct"] for v in vals]))
            min_sr = float(np.min([v["full_10_5_turn_SR_pct"] for v in vals]))
            clean_sr = float(np.mean([v["zero_col_zero_jam_SR_pct"] for v in vals]))
            fall = float(np.mean([v["fall_rate_pct"] for v in vals]))
            hh = float(np.mean([v["hand_to_hand_col_episodes_pct"] for v in vals]))
            envc = float(np.mean([v["env_collision_gt1N_episodes_pct"] for v in vals]))
            spoke = float(np.mean([v["spoke_jam_episodes_pct"] for v in vals]))
            gear = float(np.mean([v["gearbox_real_episodes_pct"] for v in vals]))
            wsat = float(np.mean([v["per_joint_peak_and_sat"]["wrist_pitch"]["sat_pct_ge95"] for v in vals]))
            pgs = [v["post_close_mean_grip"] for v in vals if v["post_close_mean_grip"] >= 0.0]
            pg_pen = 15.0 * float(np.mean(pgs)) if pgs else 15.0
            score = (
                2.0 * raw_sr + 1.0 * min_sr + 0.6 * clean_sr
                - 1.8 * fall - 0.25 * hh - 0.20 * envc - 0.8 * spoke - 1.2 * gear - 0.3 * wsat - pg_pen
            )
            rankings.append({
                "checkpoint": str(cp),
                "name": cp.name,
                "val_score": round(score, 3),
                "mean_full_SR_pct": round(raw_sr, 2),
                "mean_clean_SR_pct": round(clean_sr, 2),
                "details": rep,
            })
            print(f"[SELECT_VAL handwheel_dn50] {cp.name} -> score={score:.2f} | SR={raw_sr:.1f}% | clean={clean_sr:.1f}%", flush=True)
        rankings.sort(key=lambda r: r["val_score"], reverse=True)
        winner = rankings[0]
        dst = out_dir / "model_val_selected.pt"
        shutil.copy2(winner["checkpoint"], dst)
        (out_dir / "val_selection_handwheel_dn50.json").write_text(json.dumps({
            "task": "handwheel_dn50",
            "split": "val",
            "val_poses": N,
            "episode_s": cfg.episode_length_s,
            "selected_checkpoint": winner["name"],
            "saved_to": str(dst),
            "winner_val_score": winner["val_score"],
            "rankings": rankings,
        }, indent=2), encoding="utf-8")
        print(f"[SELECT_VAL handwheel_dn50] WINNER: {winner['name']} -> {dst}", flush=True)
        os._exit(0)
    else:
        ckpt_p = Path(args_cli.ckpt).resolve()
        pol = StandalonePolicy(ckpt_p, obs_dim=124, critic_dim=134, act_dim=31, device="cuda:0")
        seed_runs = [eval_handwheel_once(pol, sd) for sd in seeds]
        agg = aggregate_seed_dicts(seed_runs, s_keys)
        report = {
            "task": "handwheel_dn50",
            "checkpoint": ckpt_p.name,
            "checkpoint_infos_skill_id": pol.infos.get("skill_id", ""),
            "contact_safety_v22_env": cfg.contact_safety_v22,
            "split": eval_split,
            "num_poses": N,
            "one_per_pose_independent": True,
            "episode_s": cfg.episode_length_s,
            "self_collisions_enabled": True,
            "seeds": seeds,
            "quiet_stand_baseline_Nm": {"waist": round(base_w, 2), "leg": round(base_l, 2), "arm": round(base_a, 2)},
            "aggregate_mean_std": agg,
            "per_seed": seed_runs,
        }
        out_p = Path(args_cli.out).resolve() if args_cli.out else (EVAL_REPORTS_DIR / f"handwheel_dn50_{eval_split}.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[EVAL handwheel_dn50] Saved -> {out_p}", flush=True)
        print(json.dumps(agg, indent=2), flush=True)
        os._exit(0)


# ==============================================================================
# TASK 3: FREE-BASE REACH-TO-RIM BRIDGING (`reach_rim`, OFF-BY-ONE RESET FIXED!)
# ==============================================================================
if args_cli.task == "reach_rim":
    from rv_heavy_skills.envs.reach_rim_env import G1ReachRimEnv, G1ReachRimEnvCfg

    eval_split = "val" if args_cli.mode == "select_val" else args_cli.split
    arr_p = Path(args_cli.arrival_bank).resolve() if args_cli.arrival_bank else None
    if arr_p and arr_p.is_file():
        b_meta = torch.load(str(arr_p), map_location="cpu")
    else:
        b_meta = torch.load(str(INIT_BANKS_DIR / "grasp_init_bank_B.pt"), map_location="cpu")
    N = int(split_pose_indices(int(b_meta["count"]), eval_split, seed=SPLIT_SEED).numel())

    cfg = G1ReachRimEnvCfg()
    cfg.scene.num_envs = N
    # CRITICAL BUG FIX: Set DirectRLEnv timeout ceiling (10.0 s = 500 steps) strictly above the 3.50 s (175-step)
    # evaluation window so DirectRLEnv NEVER auto-resets envs to t=0 standing stance at step 173!
    cfg.episode_length_s = max(10.0, float(args_cli.reach_horizon_s) + 5.0)
    cfg.step1_dir = str(assets_dir)
    cfg.arrival_bank_path = str(arr_p) if (arr_p and arr_p.is_file()) else ""
    cfg.bank_split = eval_split
    cfg.sequential_poses = True
    cfg.enable_self_collisions = True
    cfg.enable_dr = False

    raw_env = G1ReachRimEnv(cfg=cfg)
    dt_ctrl = raw_env.cfg.sim.dt * raw_env.cfg.decimation
    eval_steps = int(round(float(args_cli.reach_horizon_s) / dt_ctrl))  # 175 steps = 3.50 s

    def eval_reach_once(pol: StandalonePolicy, seed: int) -> dict:
        torch.manual_seed(seed)
        np.random.seed(seed)
        obs_dict, _ = raw_env.reset()
        obs = obs_dict["policy"]
        root_xy0 = (raw_env.robot.data.root_pos_w[:, :2] - raw_env.scene.env_origins[:, :2]).clone()

        fallen_any = torch.zeros((N,), dtype=torch.bool, device="cuda:0")
        jam_any = torch.zeros((N,), dtype=torch.bool, device="cuda:0")
        reached_any = torch.zeros((N,), dtype=torch.bool, device="cuda:0")
        ready_streak = torch.zeros((N,), dtype=torch.long, device="cuda:0")
        max_env_f = torch.zeros((N,), device="cuda:0")
        max_hh_f = torch.zeros((N,), device="cuda:0")
        max_pelvis_drift = torch.zeros((N,), device="cuda:0")
        lock_dist_mm = torch.full((N,), -1.0, device="cuda:0")
        lock_time_s = torch.full((N,), -1.0, device="cuda:0")
        end_dist_mm = torch.full((N,), 999.0, device="cuda:0")

        for step in range(eval_steps):
            act = pol(obs)
            with torch.no_grad():
                obs_dict, _, _, _, _ = raw_env.step(act)
            obs = obs_dict["policy"]

            pz = raw_env.robot.data.root_pos_w[:, 2]
            tilt_cos = (-raw_env.robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)
            fell = (pz < 0.48) | (tilt_cos < math.cos(math.radians(38.0)))
            fallen_any |= fell

            jam = raw_env._detect_jam()
            jam_any |= jam

            net_f = raw_env.robot_contact.data.net_forces_w
            f_env = torch.linalg.norm(net_f[:, raw_env.env_c, :], dim=-1).max(dim=-1).values
            f_hh = raw_env.get_hand_to_hand_force()
            max_env_f = torch.maximum(max_env_f, f_env)
            max_hh_f = torch.maximum(max_hh_f, f_hh)

            cur_xy = raw_env.robot.data.root_pos_w[:, :2] - raw_env.scene.env_origins[:, :2]
            max_pelvis_drift = torch.maximum(max_pelvis_drift, torch.linalg.norm(cur_xy - root_xy0, dim=-1))

            _, _, _, _, _, _, d_r, d_l = raw_env._compute_reach_targets()
            dist_now_mm = 0.5 * (d_r + d_l) * 1000.0
            q_arm_now = raw_env.robot.data.joint_pos[:, raw_env.arm14_ids_t]
            arm_pose_err = torch.sum((q_arm_now - raw_env.nearest_bank_arm14) ** 2, dim=-1)
            ready_now = (
                (d_r < 0.030) & (d_l < 0.030) & (raw_env.grip_r > 0.58) & (raw_env.grip_l > 0.58)
                & (arm_pose_err < 0.75) & (~jam) & (f_hh < 15.0) & (~fallen_any)
            )
            ready_streak = torch.where(ready_now, ready_streak + 1, torch.zeros_like(ready_streak))
            first_lock = (~reached_any) & (ready_streak >= 10)
            lock_dist_mm = torch.where(first_lock, dist_now_mm, lock_dist_mm)
            lock_time_s = torch.where(first_lock, torch.full_like(lock_time_s, (step + 1) * dt_ctrl), lock_time_s)
            reached_any |= (ready_streak >= 10)
            end_dist_mm = dist_now_mm

        eff_lock_mm = torch.where(lock_dist_mm >= 0.0, lock_dist_mm, end_dist_mm)
        valid_lt = lock_time_s[lock_time_s > 0.0].cpu().numpy()
        ok_reach = reached_any & (~fallen_any)
        ok_strict = ok_reach & (~jam_any) & (max_env_f <= 1.5) & (max_hh_f <= 3.0)
        return {
            "seed": seed,
            "reach": {
                "num_episodes": N,
                "horizon_s": round(eval_steps * dt_ctrl, 2),
                "reach_sr_pct": round(float(ok_reach.float().mean().item() * 100.0), 2),
                "strict_zero_col_zero_jam_reach_sr_pct": round(float(ok_strict.float().mean().item() * 100.0), 2),
                "fall_rate_pct": round(float(fallen_any.float().mean().item() * 100.0), 2),
                "spoke_or_back_jam_pct": round(float(jam_any.float().mean().item() * 100.0), 2),
                "env_col_gt1_5N_pct": round(float((max_env_f > 1.5).float().mean().item() * 100.0), 2),
                "peak_env_col_N": round(float(max_env_f.max().item()), 2),
                "hand_to_hand_gt3N_pct": round(float((max_hh_f > 3.0).float().mean().item() * 100.0), 2),
                "peak_hand_to_hand_N": round(float(max_hh_f.max().item()), 2),
                "median_lock_rim_dist_mm": round(float(eff_lock_mm.median().item()), 2),
                "p95_lock_rim_dist_mm": round(float(np.percentile(eff_lock_mm.cpu().numpy(), 95)), 2),
                "median_end_3_5s_rim_dist_mm": round(float(end_dist_mm.median().item()), 2),
                "median_time_to_grasp_lock_s": round(float(np.median(valid_lt)), 2) if len(valid_lt) else -1.0,
                "median_pelvis_drift_cm": round(float(max_pelvis_drift.median().item() * 100.0), 2),
                "max_pelvis_drift_cm": round(float(max_pelvis_drift.max().item() * 100.0), 2),
            },
        }

    if args_cli.mode == "select_val":
        out_dir = Path(args_cli.out).resolve() if args_cli.out else Path(args_cli.ckpt).resolve().parent
        out_dir.mkdir(parents=True, exist_ok=True)
        cands = discover_val_candidates(args_cli.ckpt)
        rankings = []
        for cp in cands:
            pol = StandalonePolicy(cp, obs_dim=108, critic_dim=116, act_dim=31, device="cuda:0")
            rep = eval_reach_once(pol, seeds[0])["reach"]
            score = (
                rep["strict_zero_col_zero_jam_reach_sr_pct"]
                + 0.25 * rep["reach_sr_pct"]
                - 1.5 * rep["fall_rate_pct"]
                - 0.8 * rep["spoke_or_back_jam_pct"]
                - 0.5 * rep["hand_to_hand_gt3N_pct"]
                - 0.4 * rep["median_pelvis_drift_cm"]
                - 0.1 * rep["median_lock_rim_dist_mm"]
            )
            rankings.append({"checkpoint": str(cp), "name": cp.name, "val_score": round(score, 3), "details": rep})
            print(f"[SELECT_VAL reach_rim] {cp.name} -> score={score:.2f} | strict_SR={rep['strict_zero_col_zero_jam_reach_sr_pct']:.1f}% | lock_mm={rep['median_lock_rim_dist_mm']:.1f}", flush=True)
        rankings.sort(key=lambda r: r["val_score"], reverse=True)
        winner = rankings[0]
        dst = out_dir / "model_val_selected.pt"
        shutil.copy2(winner["checkpoint"], dst)
        (out_dir / "val_selection_reach_rim.json").write_text(json.dumps({
            "task": "reach_rim",
            "split": "val",
            "val_poses": N,
            "selected_checkpoint": winner["name"],
            "saved_to": str(dst),
            "rankings": rankings,
        }, indent=2), encoding="utf-8")
        os._exit(0)
    else:
        ckpt_p = Path(args_cli.ckpt).resolve()
        pol = StandalonePolicy(ckpt_p, obs_dim=108, critic_dim=116, act_dim=31, device="cuda:0")
        seed_runs = [eval_reach_once(pol, sd) for sd in seeds]
        agg = aggregate_seed_dicts(seed_runs, ["reach"])
        report = {
            "task": "reach_rim",
            "checkpoint": ckpt_p.name,
            "checkpoint_infos_skill_id": pol.infos.get("skill_id", ""),
            "split": eval_split,
            "num_poses": N,
            "has_real_arrival_bank": bool(cfg.arrival_bank_path),
            "self_collisions_enabled": True,
            "seeds": seeds,
            "aggregate_mean_std": agg,
            "per_seed": seed_runs,
        }
        out_p = Path(args_cli.out).resolve() if args_cli.out else (EVAL_REPORTS_DIR / f"reach_rim_{eval_split}.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[EVAL reach_rim] Saved -> {out_p}", flush=True)
        print(json.dumps(agg, indent=2), flush=True)
        os._exit(0)


# ==============================================================================
# TASK 4: ZERO-TELEPORT CHAINED HANDOFF (`stage2_to_handwheel`)
# ==============================================================================
if args_cli.task == "stage2_to_handwheel":
    from rv_heavy_skills.envs.handwheel_dn50_env import (
        ACTION_EMA_ALPHA,
        ACTION_SCALES_29,
        HandwheelValveV2Env,
        HandwheelValveV2EnvCfg,
    )
    from rv_heavy_skills.envs.reach_rim_env import (
        REACH_ACTION_SCALES_29,
        REACH_EMA_ALPHA,
        compute_stage2_pregrasp_prior,
        compute_toroidal_rim_target,
    )

    assert args_cli.ckpt_reach and Path(args_cli.ckpt_reach).is_file(), "Must provide --ckpt-reach <reach_rim_deploy.pt>!"
    ckpt_reach_p = Path(args_cli.ckpt_reach).resolve()
    ckpt_turn_p = Path(args_cli.ckpt).resolve()
    arr_p = Path(args_cli.arrival_bank).resolve()
    assert arr_p.is_file(), f"Missing walk_arrival_bank.pt at {arr_p}!"

    open_turns_list = [float(x) for x in args_cli.open_turns.split(",") if x.strip()]
    scales = [float(s) for s in args_cli.scales.split(",") if s.strip()]
    eval_split = args_cli.split

    arr_raw = torch.load(str(arr_p), map_location="cpu")
    arr_total = int(arr_raw["count"])
    sel_arr = split_pose_indices(arr_total, eval_split, seed=SPLIT_SEED)
    N = int(sel_arr.numel())

    cfg = HandwheelValveV2EnvCfg()
    cfg.scene.num_envs = N
    cfg.episode_length_s = 70.0
    cfg.step1_dir = str(assets_dir)
    cfg.bank_path = str(INIT_BANKS_DIR / "grasp_init_bank_B.pt")
    cfg.bank_split = eval_split
    cfg.sequential_poses = True
    cfg.enable_self_collisions = True
    cfg.contact_safety_v22 = bool(args_cli.v22_safety)
    cfg.eval_full_10_5_turns = True
    cfg.enable_dr = False
    cfg.fixed_res_scale = scales[0]

    raw_env = HandwheelValveV2Env(cfg=cfg)
    dev = raw_env.device

    arr_bank = {
        k: (v[sel_arr].to(dev) if isinstance(v, torch.Tensor) and v.shape[0] == arr_total else v)
        for k, v in arr_raw.items()
    }
    pol_s2 = StandalonePolicy(ckpt_reach_p, obs_dim=108, critic_dim=116, act_dim=31, device=str(dev))
    pol_s3 = StandalonePolicy(ckpt_turn_p, obs_dim=124, critic_dim=134, act_dim=31, device=str(dev))

    reach_scales = torch.tensor(REACH_ACTION_SCALES_29, dtype=torch.float32, device=dev)
    turn_scales = torch.tensor(ACTION_SCALES_29, dtype=torch.float32, device=dev)
    default_q_all = raw_env.robot.data.default_joint_pos.clone()

    def compute_imu_reflex_q_tgt(base_q: torch.Tensor) -> torch.Tensor:
        q_t = base_q.clone()
        g_b = raw_env.robot.data.projected_gravity_b
        w_b = raw_env.robot.data.root_ang_vel_b
        ank_p = torch.clamp(1.2 * g_b[:, 0] + 0.18 * w_b[:, 1], -0.25, 0.25)
        ank_r = torch.clamp(1.2 * g_b[:, 1] - 0.18 * w_b[:, 0], -0.20, 0.20)
        hip_p = torch.clamp(-0.25 * g_b[:, 0] - 0.05 * w_b[:, 1], -0.15, 0.15)
        q_t[:, raw_env.l_ank_p_id] += ank_p
        q_t[:, raw_env.r_ank_p_id] += ank_p
        q_t[:, raw_env.l_ank_r_id] += ank_r
        q_t[:, raw_env.r_ank_r_id] += ank_r
        q_t[:, raw_env.l_hip_p_id] += hip_p
        q_t[:, raw_env.r_hip_p_id] += hip_p
        return q_t

    def build_stage2_obs(q_prior_s2: torch.Tensor, act_s2: torch.Tensor, grip_r_s2: torch.Tensor, grip_l_s2: torch.Tensor):
        q_rel = raw_env.robot.data.joint_pos[:, raw_env.body29_ids_t] - q_prior_s2
        qd = raw_env.robot.data.joint_vel[:, raw_env.body29_ids_t] * 0.10
        ang_v = raw_env.robot.data.root_ang_vel_b * 0.25
        grav = raw_env.robot.data.projected_gravity_b
        pz = raw_env.robot.data.root_pos_w[:, 2:3] - 0.78
        net_f = raw_env.robot_contact.data.net_forces_w
        rf_ft = (torch.linalg.norm(net_f[:, raw_env.r_foot_c, :], dim=-1).sum(dim=-1, keepdim=True) > 5.0).float()
        lf_ft = (torch.linalg.norm(net_f[:, raw_env.l_foot_c, :], dim=-1).sum(dim=-1, keepdim=True) > 5.0).float()
        fr_h = torch.clamp(torch.linalg.norm(net_f[:, raw_env.r_hand_c, :].sum(dim=1), dim=-1, keepdim=True) / 60.0, 0.0, 2.0)
        fl_h = torch.clamp(torch.linalg.norm(net_f[:, raw_env.l_hand_c, :].sum(dim=1), dim=-1, keepdim=True) / 60.0, 0.0, 2.0)
        wc = raw_env.scene.env_origins + raw_env.wheel_ctr_rel.unsqueeze(0)
        q_r = raw_env.robot.data.body_quat_w[:, raw_env.r_palm_idx, :]
        q_l = raw_env.robot.data.body_quat_w[:, raw_env.l_palm_idx, :]
        _, _, _, _, _, _, tcp_r, tcp_l = raw_env._compute_hand_rim_geometry()
        _, _, vec_r, vec_l, d_r, d_l = compute_toroidal_rim_target(wc, raw_env.rim_r, tcp_r, tcp_l, q_r, q_l)
        obs = torch.cat([
            q_rel, qd, ang_v, grav, pz, act_s2, rf_ft, lf_ft, fr_h, fl_h,
            vec_r * 4.0, vec_l * 4.0, grip_r_s2.unsqueeze(-1), grip_l_s2.unsqueeze(-1),
        ], dim=-1)
        return torch.clamp(torch.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0), d_r, d_l

    def eval_chain_once(seed: int) -> dict:
        dt_ctrl = 0.02
        out_s: dict = {"seed": seed}
        for sc in scales:
            for init_open in open_turns_list:
                key = f"{init_open:g}turns_{sc:.1f}x"
                horizon_s = 22.0 if init_open <= 3.5 else 64.0
                max_steps = int(round(horizon_s / dt_ctrl))

                torch.manual_seed(seed)
                np.random.seed(seed)
                raw_env.cfg.fixed_res_scale = sc
                raw_env.reset()

                # Place all N envs at exact held-out Test real post-walk arrival states (ZERO teleportation!)
                root_state = raw_env.robot.data.default_root_state.clone()
                root_state[:, :3] = raw_env.scene.env_origins + arr_bank["root_pos_rel"]
                root_state[:, 3:7] = arr_bank["root_quat"]
                root_state[:, 7:10] = arr_bank["root_lin_vel"]
                root_state[:, 10:13] = arr_bank["root_ang_vel"]
                q0 = arr_bank["joint_pos"].clone()
                qd0 = arr_bank["joint_vel"].clone()
                raw_env.robot.write_root_state_to_sim(root_state)
                raw_env.robot.write_joint_state_to_sim(q0, qd0)

                init_wheel_turns = max(0.0, 10.5 - init_open)
                init_wheel_rad = init_wheel_turns * (2.0 * math.pi)
                init_ball_deg = (init_wheel_turns / 10.5) * 90.0
                vq0 = torch.zeros((N, len(raw_env.valve.joint_names)), device=dev)
                vq0[:, raw_env.w_dof] = init_wheel_rad
                vq0[:, raw_env.b_dof] = math.radians(init_ball_deg)
                raw_env.valve.write_joint_state_to_sim(vq0, torch.zeros_like(vq0))
                raw_env.start_wheel_deg.fill_(init_wheel_turns * 360.0)
                raw_env.prev_wheel_deg.fill_(init_wheel_turns * 360.0)
                raw_env.res_model.reset(stem_scale=sc, efficiency=raw_env.nom_efficiency)
                raw_env._last_active_lim.fill_(-1.0)
                raw_env.scene.update(dt=0.0)

                # Reflex-free planted leg targets saved directly in walk_arrival_bank.pt!
                if "joint_pos_target" in arr_bank:
                    q_planted_legs_12 = arr_bank["joint_pos_target"][:, raw_env.body29_ids_t[:12]].clone()
                else:
                    q_planted_legs_12 = q0[:, raw_env.body29_ids_t[:12]].clone()

                pos_rel0 = root_state[:, :3] - raw_env.scene.env_origins
                anchor_xy = pos_rel0[:, :2].clone()
                d_bank0 = torch.cdist(anchor_xy, raw_env.bank_root_rel[:, :2])
                near_pick0 = torch.argmin(d_bank0, dim=-1)

                s2_start_body29 = q0[:, raw_env.body29_ids_t].clone()
                s2_start_body29[:, :12] = q_planted_legs_12
                s2_bank_body29 = raw_env.bank_joint_tgt[near_pick0][:, raw_env.body29_ids_t].clone()
                s2_bank_body29[:, :12] = q_planted_legs_12
                stage3_q_ref = raw_env.bank_joint_tgt[near_pick0].clone()
                stage3_q_ref[:, raw_env.body29_ids_t[:12]] = q_planted_legs_12

                phase_id = torch.full((N,), 2, dtype=torch.long, device=dev)  # 2=Reach, 3=Turn, 4=Released
                stage2_steps = torch.zeros((N,), dtype=torch.long, device=dev)
                stage2_ready = torch.zeros((N,), dtype=torch.long, device=dev)
                stage2_retries = torch.zeros((N,), dtype=torch.long, device=dev)
                stage3_blend = torch.zeros((N,), dtype=torch.long, device=dev)
                stage4_hold = torch.zeros((N,), dtype=torch.long, device=dev)
                act_s2 = torch.zeros((N, 31), dtype=torch.float32, device=dev)
                q_tgt_prev = compute_imu_reflex_q_tgt(default_q_all)
                s4_grip_r0 = torch.full((N,), 0.72, dtype=torch.float32, device=dev)
                s4_grip_l0 = torch.full((N,), 0.72, dtype=torch.float32, device=dev)

                reached_s3 = torch.zeros((N,), dtype=torch.bool, device=dev)
                closed_s4 = torch.zeros((N,), dtype=torch.bool, device=dev)
                done_hold = torch.zeros((N,), dtype=torch.bool, device=dev)
                fallen_any = torch.zeros((N,), dtype=torch.bool, device=dev)
                alive = torch.ones((N,), dtype=torch.bool, device=dev)
                max_drift_m = torch.zeros((N,), dtype=torch.float32, device=dev)
                max_env_f = torch.zeros((N,), dtype=torch.float32, device=dev)
                max_hh_f = torch.zeros((N,), dtype=torch.float32, device=dev)
                spoke_jam_ep = torch.zeros((N,), dtype=torch.bool, device=dev)
                gear_jam_ep = torch.zeros((N,), dtype=torch.bool, device=dev)
                t_handoff = torch.full((N,), -1.0, dtype=torch.float32, device=dev)
                t_shutoff = torch.full((N,), -1.0, dtype=torch.float32, device=dev)

                for step in range(max_steps):
                    active = alive & (~done_hold)
                    if step % 25 == 0 and not active.any():
                        break
                    t_now = (step + 1) * dt_ctrl

                    # Stage 2 Reach-to-Rim action
                    q_prior_s2, grip_prior_s2 = compute_stage2_pregrasp_prior(stage2_steps, s2_start_body29, s2_bank_body29)
                    grip_r_s2 = torch.clamp(grip_prior_s2 + 0.35 * act_s2[:, 29], 0.0, 1.0)
                    grip_l_s2 = torch.clamp(grip_prior_s2 + 0.35 * act_s2[:, 30], 0.0, 1.0)
                    obs_s2, d_r_s2, d_l_s2 = build_stage2_obs(q_prior_s2, act_s2, grip_r_s2, grip_l_s2)
                    a2_raw = torch.clamp(pol_s2(obs_s2), -1.0, 1.0)
                    m_s2 = phase_id == 2
                    act_s2 = torch.where(
                        m_s2.unsqueeze(-1),
                        torch.cat([
                            act_s2[:, :29] * (1.0 - REACH_EMA_ALPHA) + a2_raw[:, :29] * REACH_EMA_ALPHA,
                            act_s2[:, 29:31] * 0.15 + a2_raw[:, 29:31] * 0.85,
                        ], dim=-1),
                        act_s2,
                    )
                    grip_r_s2 = torch.clamp(grip_prior_s2 + 0.35 * act_s2[:, 29], 0.0, 1.0)
                    grip_l_s2 = torch.clamp(grip_prior_s2 + 0.35 * act_s2[:, 30], 0.0, 1.0)
                    q_base_s2 = default_q_all.clone()
                    q_base_s2[:, raw_env.body29_ids_t] = q_prior_s2
                    q_tgt_s2 = compute_imu_reflex_q_tgt(q_base_s2)
                    q_tgt_s2[:, raw_env.body29_ids_t] = torch.clamp(
                        q_tgt_s2[:, raw_env.body29_ids_t] + act_s2[:, :29] * reach_scales, raw_env.q_low, raw_env.q_high
                    )
                    q_tgt_s2[:, raw_env.r_finger_ids_t] = (1.0 - grip_r_s2.unsqueeze(-1)) * raw_env.r_finger_open + grip_r_s2.unsqueeze(-1) * raw_env.r_finger_close
                    q_tgt_s2[:, raw_env.l_finger_ids_t] = (1.0 - grip_l_s2.unsqueeze(-1)) * raw_env.l_finger_open + grip_l_s2.unsqueeze(-1) * raw_env.l_finger_close

                    # Stage 3 Handwheel Turning action
                    obs_s3 = raw_env._get_observations()["policy"]
                    a3_raw = torch.clamp(pol_s3(obs_s3), -1.0, 1.0)
                    m_s3 = phase_id == 3
                    if m_s3.any():
                        raw_env.prev_actions.copy_(raw_env.actions)
                        new_a3 = torch.cat([
                            raw_env.actions[:, :29] * (1.0 - ACTION_EMA_ALPHA) + a3_raw[:, :29] * ACTION_EMA_ALPHA,
                            raw_env.actions[:, 29:31] * 0.12 + a3_raw[:, 29:31] * 0.88,
                        ], dim=-1)
                        raw_env.actions = torch.where(m_s3.unsqueeze(-1), new_a3, raw_env.actions)
                        raw_env.grip_r = torch.clamp(0.76 + 0.68 * raw_env.actions[:, 29], 0.0, 1.0)
                        raw_env.grip_l = torch.clamp(0.76 + 0.68 * raw_env.actions[:, 30], 0.0, 1.0)
                    q_tgt_s3 = compute_imu_reflex_q_tgt(stage3_q_ref)
                    q_tgt_s3[:, raw_env.body29_ids_t] = torch.clamp(
                        q_tgt_s3[:, raw_env.body29_ids_t] + raw_env.actions[:, :29] * turn_scales, raw_env.q_low, raw_env.q_high
                    )
                    q_tgt_s3[:, raw_env.r_finger_ids_t] = (1.0 - raw_env.grip_r.unsqueeze(-1)) * raw_env.r_finger_open + raw_env.grip_r.unsqueeze(-1) * raw_env.r_finger_close
                    q_tgt_s3[:, raw_env.l_finger_ids_t] = (1.0 - raw_env.grip_l.unsqueeze(-1)) * raw_env.l_finger_open + raw_env.grip_l.unsqueeze(-1) * raw_env.l_finger_close

                    # Stage 4 Post-Close Composed Release
                    m_s4 = phase_id == 4
                    if m_s4.any():
                        u_open = 0.5 * (1.0 - torch.cos(math.pi * torch.clamp(stage4_hold.float() / 22.0, 0.0, 1.0)))
                        u_ret = 0.5 * (1.0 - torch.cos(math.pi * torch.clamp((stage4_hold.float() - 22.0) / 45.0, 0.0, 1.0)))
                        q_ret_base = stage3_q_ref.clone()
                        b29_ret = q_ret_base[:, raw_env.body29_ids_t].clone()
                        b29_ret[:, 16] += 0.16 * u_ret
                        b29_ret[:, 23] -= 0.16 * u_ret
                        b29_ret[:, 18] += 0.24 * u_ret
                        b29_ret[:, 25] += 0.24 * u_ret
                        b29_ret[:, 15] += 0.14 * u_ret
                        b29_ret[:, 22] += 0.14 * u_ret
                        q_ret_base[:, raw_env.body29_ids_t] = b29_ret
                        q_tgt_s4 = compute_imu_reflex_q_tgt(q_ret_base)
                        s4_decay = (1.0 - u_open).unsqueeze(-1)
                        q_tgt_s4[:, raw_env.body29_ids_t] = torch.clamp(
                            q_tgt_s4[:, raw_env.body29_ids_t] + (raw_env.actions[:, :29] * turn_scales) * s4_decay,
                            raw_env.q_low, raw_env.q_high,
                        )
                        g_r_s4 = (1.0 - u_open) * s4_grip_r0 + u_open * 0.06
                        g_l_s4 = (1.0 - u_open) * s4_grip_l0 + u_open * 0.06
                        raw_env.grip_r = torch.where(m_s4, g_r_s4, raw_env.grip_r)
                        raw_env.grip_l = torch.where(m_s4, g_l_s4, raw_env.grip_l)
                        q_tgt_s4[:, raw_env.r_finger_ids_t] = (1.0 - g_r_s4.unsqueeze(-1)) * raw_env.r_finger_open + g_r_s4.unsqueeze(-1) * raw_env.r_finger_close
                        q_tgt_s4[:, raw_env.l_finger_ids_t] = (1.0 - g_l_s4.unsqueeze(-1)) * raw_env.l_finger_open + g_l_s4.unsqueeze(-1) * raw_env.l_finger_close
                        q_tgt_s3 = torch.where(m_s4.unsqueeze(-1), q_tgt_s4, q_tgt_s3)

                    u_bl = torch.clamp(stage3_blend.float() / 15.0, 0.0, 1.0).unsqueeze(-1)
                    blend_alpha = 0.5 * (1.0 - torch.cos(math.pi * u_bl))
                    q_tgt_s3_smooth = (1.0 - blend_alpha) * q_tgt_prev + blend_alpha * q_tgt_s3
                    q_tgt_cmd = torch.where((phase_id == 2).unsqueeze(-1), q_tgt_s2, q_tgt_s3_smooth)
                    q_tgt_prev = torch.where((phase_id == 2).unsqueeze(-1), q_tgt_s2, q_tgt_prev)

                    # 200 Hz passive Coulomb + 42:1 worm-gear self-lock substeps
                    wq = raw_env.valve.data.joint_pos[:, raw_env.w_dof]
                    wqd = raw_env.valve.data.joint_vel[:, raw_env.w_dof]
                    _, moving_lim = raw_env.res_model.compute_limits(wq, wqd)
                    start_c = raw_env.res_model.close_y[0] * raw_env.res_model.scale
                    start_o = raw_env.res_model.open_y[0] * raw_env.res_model.scale
                    start_nm = torch.where(raw_env.res_model.direction > 0, start_c, start_o)
                    base_active_lim = torch.where(raw_env.res_model.moving, moving_lim, torch.maximum(start_nm, moving_lim))

                    for _ in range(raw_env.cfg.decimation):
                        wq_sub = raw_env.valve.data.joint_pos[:, raw_env.w_dof]
                        wqd_sub = raw_env.valve.data.joint_vel[:, raw_env.w_dof]
                        active_lim = raw_env.res_model.substep_limit(wq_sub, wqd_sub, base_active_lim)
                        if torch.max(torch.abs(active_lim - raw_env._last_active_lim)).item() > 0.01:
                            raw_env.valve.write_joint_effort_limit_to_sim(active_lim.unsqueeze(-1), joint_ids=[raw_env.w_dof])
                            raw_env._last_active_lim.copy_(active_lim)
                        raw_env.valve.set_joint_velocity_target(torch.zeros((N, 1), device=dev), joint_ids=[raw_env.w_dof])
                        raw_env.robot.set_joint_position_target(q_tgt_cmd)
                        raw_env.scene.write_data_to_sim()
                        raw_env.sim.step(render=False)
                        raw_env.scene.update(dt=raw_env.cfg.sim.dt)

                    if m_s3.any():
                        raw_env._get_rewards()

                    pos_rel = raw_env.robot.data.root_pos_w - raw_env.scene.env_origins
                    pz = raw_env.robot.data.root_pos_w[:, 2]
                    tilt_cos = (-raw_env.robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)
                    fell_now = (pz < 0.45) | (tilt_cos < math.cos(math.radians(42.0)))
                    fallen_any |= active & fell_now
                    alive &= ~fell_now
                    active = alive & (~done_hold)

                    max_drift_m = torch.where(active, torch.maximum(max_drift_m, torch.linalg.norm(pos_rel[:, :2] - anchor_xy, dim=-1)), max_drift_m)
                    net_f = raw_env.robot_contact.data.net_forces_w
                    f_env = torch.linalg.norm(net_f[:, raw_env.env_c, :], dim=-1).max(dim=-1).values
                    f_hh = raw_env.get_hand_to_hand_force()
                    max_env_f = torch.where(active, torch.maximum(max_env_f, f_env), max_env_f)
                    max_hh_f = torch.where(active, torch.maximum(max_hh_f, f_hh), max_hh_f)
                    _, sp_j, gr_j = raw_env._detect_spoke_gearbox_jam()
                    spoke_jam_ep |= active & sp_j
                    gear_jam_ep |= active & gr_j

                    stage2_steps = torch.where(phase_id == 2, stage2_steps + 1, stage2_steps)
                    s2_ok = active & (phase_id == 2) & (d_r_s2 < 0.032) & (d_l_s2 < 0.032) & (grip_r_s2 > 0.55) & (grip_l_s2 > 0.55)
                    stage2_ready = torch.where(s2_ok, stage2_ready + 1, torch.zeros_like(stage2_ready))
                    go_s3 = active & (phase_id == 2) & (stage2_ready >= 10)
                    s2_retry = active & (phase_id == 2) & (~go_s3) & (stage2_steps >= 140) & (stage2_retries < 1)
                    if s2_retry.any():
                        ids_rt = torch.nonzero(s2_retry, as_tuple=False).squeeze(-1)
                        stage2_retries[ids_rt] += 1
                        stage2_steps[ids_rt] = 0
                        stage2_ready[ids_rt] = 0
                        act_s2[ids_rt] = 0.0
                        s2_start_body29[ids_rt] = raw_env.robot.data.joint_pos[ids_rt][:, raw_env.body29_ids_t].clone()
                        s2_start_body29[ids_rt, :12] = q_planted_legs_12[ids_rt]
                    if go_s3.any():
                        ids = torch.nonzero(go_s3, as_tuple=False).squeeze(-1)
                        phase_id[ids] = 3
                        reached_s3[ids] = True
                        t_handoff[ids] = t_now
                        stage3_blend[ids] = 0
                        d_bank = torch.cdist(pos_rel[ids, :2], raw_env.bank_root_rel[:, :2])
                        near_pick = torch.argmin(d_bank, dim=-1)
                        stage3_q_ref[ids] = raw_env.bank_joint_tgt[near_pick].clone()
                        stage3_q_ref[ids][:, raw_env.body29_ids_t[:12]] = q_planted_legs_12[ids]
                        raw_env.q_ref_all[ids] = stage3_q_ref[ids]
                        raw_env.prev_wheel_deg[ids] = raw_env.valve.data.joint_pos[ids, raw_env.w_dof] * (180.0 / math.pi)
                        raw_env.actions[ids] = 0.0
                        raw_env.prev_actions[ids] = 0.0
                        raw_env.grip_r[ids] = 0.76
                        raw_env.grip_l[ids] = 0.76
                        raw_env.active_hand[ids] = 0
                        raw_env.phase_timer[ids] = 0.0

                    stage3_blend = torch.where(phase_id >= 3, stage3_blend + 1, stage3_blend)
                    b_deg = raw_env.valve.data.joint_pos[:, raw_env.b_dof] * (180.0 / math.pi)
                    go_s4 = active & (phase_id == 3) & (b_deg >= 88.5)
                    if go_s4.any():
                        s4_grip_r0[go_s4] = raw_env.grip_r[go_s4].clone()
                        s4_grip_l0[go_s4] = raw_env.grip_l[go_s4].clone()
                        t_shutoff = torch.where(go_s4 & (t_shutoff < 0.0), torch.full_like(t_shutoff, t_now), t_shutoff)
                        phase_id[go_s4] = 4
                        closed_s4 |= go_s4

                    stage4_hold = torch.where(phase_id == 4, stage4_hold + 1, stage4_hold)
                    done_hold |= (stage4_hold >= 50)

                succ = closed_s4 & (~fallen_any)
                succ_strict = succ & (max_env_f <= 1.5) & (max_hh_f <= 3.0) & (~spoke_jam_ep) & (~gear_jam_ep)
                valid_th = t_handoff[t_handoff > 0.0].cpu().numpy()
                valid_ts = t_shutoff[succ & (t_shutoff > 0.0)].cpu().numpy()
                out_s[key] = {
                    "init_open_turns": init_open,
                    "res_scale": sc,
                    "num_episodes": N,
                    "horizon_s": horizon_s,
                    "stage2_grasp_handoff_SR_pct": round(float((reached_s3 & (~fallen_any)).float().mean().item() * 100.0), 2),
                    "chained_shutoff_SR_pct": round(float(succ.float().mean().item() * 100.0), 2),
                    "strict_zero_col_zero_jam_chained_SR_pct": round(float(succ_strict.float().mean().item() * 100.0), 2),
                    "fall_rate_pct": round(float(fallen_any.float().mean().item() * 100.0), 2),
                    "spoke_jam_pct": round(float(spoke_jam_ep.float().mean().item() * 100.0), 2),
                    "gearbox_jam_pct": round(float(gear_jam_ep.float().mean().item() * 100.0), 2),
                    "env_col_gt1_5N_pct": round(float((max_env_f > 1.5).float().mean().item() * 100.0), 2),
                    "hand_to_hand_gt3N_pct": round(float((max_hh_f > 3.0).float().mean().item() * 100.0), 2),
                    "median_handoff_time_s": round(float(np.median(valid_th)), 2) if len(valid_th) else -1.0,
                    "median_total_shutoff_time_s": round(float(np.median(valid_ts)), 2) if len(valid_ts) else -1.0,
                    "median_pelvis_drift_cm": round(float(max_drift_m.median().item() * 100.0), 2),
                }
        return out_s

    subkeys = [f"{ot:g}turns_{sc:.1f}x" for sc in scales for ot in open_turns_list]
    seed_runs = [eval_chain_once(sd) for sd in seeds]
    agg = aggregate_seed_dicts(seed_runs, subkeys)
    report = {
        "task": "stage2_to_handwheel",
        "stage2_checkpoint": ckpt_reach_p.name,
        "handwheel_checkpoint": ckpt_turn_p.name,
        "split": eval_split,
        "num_poses": N,
        "zero_teleport_handoff": True,
        "self_collisions_enabled": True,
        "seeds": seeds,
        "aggregate_mean_std": agg,
        "per_seed": seed_runs,
    }
    out_p = Path(args_cli.out).resolve() if args_cli.out else (EVAL_REPORTS_DIR / f"stage2_to_handwheel_{eval_split}.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[EVAL stage2_to_handwheel] Saved -> {out_p}", flush=True)
    print(json.dumps(agg, indent=2), flush=True)
    os._exit(0)
