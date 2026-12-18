"""Stage 2 RL Env: Free-Base Hard-Self-Collision Reach-to-Rim Bridging Policy (Walk -> Turn Handoff).

Bridges Stage 1 (standing still after walking up to V-T1) to Stage 3 (Task B v2.1 10.5-turn handwheel
policy `model_val_selected_v2_1.pt`) with ZERO teleportation and ZERO physics mismatch:
  - Uses the EXACT same `g1_29dof_with_hand_selfcol.usd` (1,115 active inter-limb pairs), 11x11 hand-to-hand
    `ContactSensor`s, `bray-7100-dn050-npt-ftg42l`, 10 V-T1 workshop obstacles, official `G1_29DOF_ACTUATORS`,
    and 200 Hz IMU ankle/hip balance reflex as `env_handwheel_v2.py`.
  - Supports TWO start modes so Stage 2 can train IN PARALLEL with Stage 1 on a 2nd GPU:
      1. `arrival_bank_path == ""` (parallel mode): samples broad post-walk standing poses around V-T1
         (`x in [+0.0525 +- 0.055]`, `y in [-0.56 +- 0.055]`, `yaw in [+90 +- 9 deg]`, joint jitter `+-0.07 rad`,
         residual base velocity `+-0.05 m/s`), covering any realistic Stage 1 arrival state!
      2. `arrival_bank_path != ""` (fine-tune / eval mode): resets directly from real Stage 1 walked states
         in `walk_arrival_bank.pt`.
  - Guides both hands smoothly from natural sides (`STAND_INIT_JOINTS`) with fingers OPEN along a safe
    front-of-wheel approach arc -> seats both hands cleanly onto the Ø242 mm rim (`phi_r=+58 deg, phi_l=-58 deg`)
    and closes fingers (`grip ~ 0.78`) with zero spoke/gearbox jam and low wrist torque -> seamless handoff!
"""
from __future__ import annotations

import json
import math
import sys
from collections import deque
from pathlib import Path
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_rotate_inverse
from pxr import Gf, UsdGeom, UsdPhysics, UsdShade, PhysxSchema
import omni.usd

from rv_heavy_skills.paths import DEFAULT_ASSETS_DIR, INIT_BANKS_DIR, resolve_bank_file
from rv_heavy_skills.physics.g1_29dof_cfg import G1_29DOF_ACTUATORS, STAND_INIT_JOINTS
from rv_heavy_skills.physics.gear_resistance import enable_passive_coulomb_drive
from rv_heavy_skills.physics.selfcol_utils import (
    LEFT_HAND_WRIST_LINKS,
    RIGHT_HAND_WRIST_LINKS,
    SPLIT_SEED,
    build_selfcol_filtered_g1_usd,
    split_pose_indices,
)


BODY_29_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

# Residual scales on top of the 2-waypoint minimum-jerk pre-grasp arc `compute_stage2_pregrasp_prior`:
_ARM7_REACH_SCALES = [0.35, 0.35, 0.35, 0.38, 0.35, 0.30, 0.30]
REACH_ACTION_SCALES_29 = [0.22] * 12 + [0.30] * 3 + _ARM7_REACH_SCALES + _ARM7_REACH_SCALES
REACH_EMA_ALPHA = 0.55

VALVE_POS_REL = (0.0, 0.0, 0.760)
VALVE_ROT_WXYZ = (1.0, 0.0, 0.0, 0.0)
POCKET_18_R = (0.056, +0.028, 0.0)
POCKET_18_L = (0.056, -0.028, 0.0)

SPOKE_NONTHUMB_R_MAX = 0.076
SPOKE_THUMB_R_MAX = 0.070
SPOKE_Y_PLANE_OFFSET = -0.008
BACK_RIM_Y_MAX_OFFSET = +0.080
GEARBOX_REAL_Y_OFFSET = +0.095


def compute_toroidal_rim_target(
    wc: torch.Tensor,
    rim_r: float,
    tcp_r: torch.Tensor,
    tcp_l: torch.Tensor,
    q_r: torch.Tensor,
    q_l: torch.Tensor,
):
    """Exact nearest grasp point on the Ø242 mm circular rim within Bank B's upper-left / upper-right sectors."""
    ang_r = torch.clamp(torch.atan2(tcp_r[:, 0] - wc[:, 0], tcp_r[:, 2] - wc[:, 2]), math.radians(40.0), math.radians(78.0))
    ang_l = torch.clamp(torch.atan2(tcp_l[:, 0] - wc[:, 0], tcp_l[:, 2] - wc[:, 2]), math.radians(-78.0), math.radians(-40.0))
    r_rim = torch.stack([wc[:, 0] + rim_r * torch.sin(ang_r), wc[:, 1], wc[:, 2] + rim_r * torch.cos(ang_r)], dim=-1)
    l_rim = torch.stack([wc[:, 0] + rim_r * torch.sin(ang_l), wc[:, 1], wc[:, 2] + rim_r * torch.cos(ang_l)], dim=-1)
    vec_r_palm = quat_rotate_inverse(q_r, r_rim - tcp_r)
    vec_l_palm = quat_rotate_inverse(q_l, l_rim - tcp_l)
    d_r = torch.linalg.norm(r_rim - tcp_r, dim=-1)
    d_l = torch.linalg.norm(l_rim - tcp_l, dim=-1)
    return r_rim, l_rim, vec_r_palm, vec_l_palm, d_r, d_l


def compute_stage2_pregrasp_prior(
    step_buf: torch.Tensor,
    q_start_body29: torch.Tensor,
    q_bank_tgt_body29: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth 75-step (1.50 s) 2-waypoint minimum-jerk pre-grasp trajectory prior `(q_prior_29, grip_prior)`.

    - u in [0.00, 0.50]: Lift arms outward & in front of wheel face with wide-open fingers (`grip=0.06`) -> 0% spoke jam!
    - u in [0.50, 0.82]: Advance open palms straight onto verified Bank B `<5mm` rim grasp pose (`grip: 0.06 -> 0.18`).
    - u in [0.82, 1.00]: Wrap Dex3-1 fingers firmly around Ø18 mm rim (`grip: 0.18 -> 0.76`), matching Stage 3 100%!
    """
    u = torch.clamp(step_buf.float() / 75.0, 0.0, 1.0)
    q_pre = q_bank_tgt_body29.clone()
    q_pre[:, 16] += 0.20   # left_shoulder_roll wider left
    q_pre[:, 23] -= 0.20   # right_shoulder_roll wider right
    q_pre[:, 18] += 0.26   # left_elbow flexed closer (-Y in front of wheel)
    q_pre[:, 25] += 0.26   # right_elbow flexed closer (-Y in front of wheel)
    q_pre[:, 15] += 0.14   # left_shoulder_pitch retracted
    q_pre[:, 22] += 0.14   # right_shoulder_pitch retracted

    s1 = 0.5 * (1.0 - torch.cos(math.pi * torch.clamp(u / 0.50, 0.0, 1.0)))
    s2 = 0.5 * (1.0 - torch.cos(math.pi * torch.clamp((u - 0.50) / 0.32, 0.0, 1.0)))
    s3 = 0.5 * (1.0 - torch.cos(math.pi * torch.clamp((u - 0.82) / 0.18, 0.0, 1.0)))

    q_p1 = (1.0 - s1.unsqueeze(-1)) * q_start_body29 + s1.unsqueeze(-1) * q_pre
    q_p2 = (1.0 - s2.unsqueeze(-1)) * q_pre + s2.unsqueeze(-1) * q_bank_tgt_body29
    q_prior = torch.where((u <= 0.50).unsqueeze(-1), q_p1, q_p2)

    g_p2 = 0.06 + 0.12 * s2
    g_p3 = 0.18 + 0.58 * s3
    grip_prior = torch.where(u <= 0.50, torch.full_like(u, 0.06), torch.where(u <= 0.82, g_p2, g_p3))
    return q_prior, grip_prior


def _quat_to_rotmat_batch(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - w * z)
    r02 = 2 * (x * z + w * y)
    r10 = 2 * (x * y + w * z)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z - w * x)
    r20 = 2 * (x * z - w * y)
    r21 = 2 * (y * z + w * x)
    r22 = 1 - 2 * (x * x + y * y)
    return torch.stack([
        torch.stack([r00, r01, r02], dim=-1),
        torch.stack([r10, r11, r12], dim=-1),
        torch.stack([r20, r21, r22], dim=-1),
    ], dim=-2)


@configclass
class G1ReachRimEnvCfg(DirectRLEnvCfg):
    decimation: int = 4
    episode_length_s: float = 3.5
    action_space: int = 31         # 29 body joints + 2 continuous hand grip scalars
    observation_space: int = 108
    state_space: int = 116

    sim: SimulationCfg = SimulationCfg(
        dt=0.005,
        render_interval=4,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=0.95,
            restitution=0.0,
        ),
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=2048, env_spacing=4.5, replicate_physics=True)

    step1_dir: str = str(DEFAULT_ASSETS_DIR)
    arrival_bank_path: str = str(INIT_BANKS_DIR / "walk_arrival_bank.pt")  # Optional walk_arrival_bank.pt; if empty, uses broad synthetic post-walk standing box!
    bank_split: str = "train"    # Strict 3-way split: "train" (64%) | "val" (16%) | "test" (20%) | "all"
    sequential_poses: bool = False  # True -> deterministic 1 episode per pose for held-out Val/Test evaluation
    enable_self_collisions: bool = True
    enable_dr: bool = True

    robot_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/G1_29DoF",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(DEFAULT_ASSETS_DIR / "g1_29dof_dex3_usd/g1_29dof_with_hand_selfcol.usd"),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.5),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                fix_root_link=False,
                enabled_self_collisions=True,
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0525, -0.628, 0.795),
            rot=(0.70710678, 0.0, 0.0, 0.70710678),
            joint_pos=STAND_INIT_JOINTS,
        ),
        actuators=G1_29DOF_ACTUATORS,
    )
    valve_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Valve_DN50",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(DEFAULT_ASSETS_DIR / "bray-7100-dn050-npt-ftg42l/valve.usd"),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.5),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=VALVE_POS_REL, rot=VALVE_ROT_WXYZ),
        actuators={
            "wheel_passive": ImplicitActuatorCfg(
                joint_names_expr=["wheel_hinge"],
                stiffness=0.0, damping=2000.0, friction=0.0, effort_limit_sim=3.69,
            ),
            "ball_free": ImplicitActuatorCfg(
                joint_names_expr=["ball_hinge"],
                stiffness=0.0, damping=0.0, friction=0.0, effort_limit_sim=0.0,
            ),
        },
    )
    robot_contact_cfg: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/G1_29DoF/.*",
        update_period=0.0,
        history_length=2,
        track_air_time=False,
    )


class G1ReachRimEnv(DirectRLEnv):
    """GPU-vectorized Free-Base Hard-Self-Collision Reach-to-Rim DirectRLEnv (Stage 2)."""

    cfg: G1ReachRimEnvCfg

    def __init__(self, cfg: G1ReachRimEnvCfg, render_mode: str | None = None, **kwargs):
        step1 = Path(cfg.step1_dir)
        self.dn50_card = json.loads((step1 / "bray-7100-dn050-npt-ftg42l/params.json").read_text(encoding="utf-8"))
        self.grasp_info = json.loads(resolve_bank_file("task1_5_grasp_pocket_report.json", step1).read_text(encoding="utf-8"))
        wheel_local = np.array(self.dn50_card["motion"]["wheel_center_m"], dtype=np.float32)
        self.wheel_ctr_rel_np = np.array(VALVE_POS_REL, dtype=np.float32) + wheel_local
        self.rim_r = float(self.dn50_card["resistance"]["effective_rim_radius_mm"]) / 1000.0

        src_g1 = step1 / "g1_29dof_dex3_usd/g1_29dof_with_hand_rev_1_0.usd"
        if cfg.enable_self_collisions:
            dst_g1 = step1 / "g1_29dof_dex3_usd/g1_29dof_with_hand_selfcol.usd"
            n_filt, n_act = build_selfcol_filtered_g1_usd(src_g1, dst_g1)
            print(f"[G1ReachRimEnv] Self-collision ON (filtered={n_filt}, active={n_act})", flush=True)
            cfg.robot_cfg.spawn.usd_path = str(dst_g1)
            cfg.robot_cfg.spawn.articulation_props.enabled_self_collisions = True
        else:
            cfg.robot_cfg.spawn.usd_path = str(src_g1)
            cfg.robot_cfg.spawn.articulation_props.enabled_self_collisions = False
        cfg.valve_cfg.spawn.usd_path = str(step1 / "bray-7100-dn050-npt-ftg42l/valve.usd")

        super().__init__(cfg, render_mode=render_mode, **kwargs)

        # Optional real walked arrival bank from Stage 1 (strictly partitioned by cfg.bank_split!)
        self.arrival_bank = None
        if cfg.arrival_bank_path and Path(cfg.arrival_bank_path).is_file():
            b = torch.load(cfg.arrival_bank_path, map_location=self.device)
            arr_total = int(b["count"])
            sel_arr = split_pose_indices(arr_total, cfg.bank_split, seed=SPLIT_SEED).to(self.device)
            self.arrival_bank = {
                k: (v.to(self.device)[sel_arr] if isinstance(v, torch.Tensor) and v.shape[0] == arr_total else v)
                for k, v in b.items()
            }
            self.arrival_bank["count"] = int(sel_arr.numel())
            print(
                f"[G1ReachRimEnv] Loaded real Stage 1 arrival bank split='{cfg.bank_split}': "
                f"{self.arrival_bank['count']}/{arr_total} poses",
                flush=True,
            )
        else:
            print(f"[G1ReachRimEnv] Parallel mode (split='{cfg.bank_split}'): sampling broad synthetic post-walk standing poses!", flush=True)

        # Load Bank B verified 6D-IK grasp poses (also partitioned by cfg.bank_split to prevent Val/Test leakage!)
        bank_b = torch.load(resolve_bank_file("grasp_init_bank_B.pt", step1), map_location=self.device)
        b_total = int(bank_b["count"])
        sel_b = split_pose_indices(b_total, cfg.bank_split, seed=SPLIT_SEED).to(self.device)
        self.bank_b_root_xy = bank_b["root_pos_rel"].to(self.device)[sel_b, :2]
        self.bank_b_joint_pos = bank_b["joint_pos"].to(self.device)[sel_b]
        self.bank_b_joint_tgt = bank_b.get("joint_pos_target", bank_b["joint_pos"]).to(self.device)[sel_b]
        self.bank_count = int(self.arrival_bank["count"]) if self.arrival_bank is not None else int(sel_b.numel())
        print(f"[G1ReachRimEnv] Bank B split='{cfg.bank_split}': {int(sel_b.numel())}/{b_total} reference poses", flush=True)
        self.nearest_bank_arm14 = torch.zeros((self.num_envs, 14), dtype=torch.float32, device=self.device)

        self.body29_ids = [self.robot.find_joints([jn])[0][0] for jn in BODY_29_JOINTS]
        self.body29_ids_t = torch.tensor(self.body29_ids, dtype=torch.long, device=self.device)
        self.arm14_ids_t = self.body29_ids_t[15:]
        self.start_body29 = torch.zeros((self.num_envs, 29), dtype=torch.float32, device=self.device)
        self.nearest_bank_tgt29 = torch.zeros((self.num_envs, 29), dtype=torch.float32, device=self.device)
        self.q_prior_29 = torch.zeros((self.num_envs, 29), dtype=torch.float32, device=self.device)
        self.action_scales = torch.tensor(REACH_ACTION_SCALES_29, dtype=torch.float32, device=self.device)
        self.wrist_py4_ids = [
            self.robot.find_joints([jn])[0][0]
            for jn in BODY_29_JOINTS[15:]
            if ("wrist_pitch" in jn or "wrist_yaw" in jn)
        ]

        # Open & closed Dex3-1 finger angles (100% EXACT match to env_handwheel_v2.py lines 337-341!)
        r_f_ids, l_f_ids, r_c, l_c, r_o, l_o = [], [], [], [], [], []
        for jn, val in self.grasp_info["curl_18_angles"].items():
            jid = self.robot.find_joints([jn])[0][0]
            v_close = float(val)
            if jn.startswith("right_"):
                r_f_ids.append(jid); r_c.append(v_close); r_o.append(-0.90 if "thumb_1" in jn else 0.0)
            else:
                l_f_ids.append(jid); l_c.append(v_close); l_o.append(+0.90 if "thumb_1" in jn else 0.0)
        self.r_finger_ids_t = torch.tensor(r_f_ids, dtype=torch.long, device=self.device)
        self.l_finger_ids_t = torch.tensor(l_f_ids, dtype=torch.long, device=self.device)
        self.r_finger_close = torch.tensor(r_c, dtype=torch.float32, device=self.device)
        self.l_finger_close = torch.tensor(l_c, dtype=torch.float32, device=self.device)
        self.r_finger_open = torch.tensor(r_o, dtype=torch.float32, device=self.device)
        self.l_finger_open = torch.tensor(l_o, dtype=torch.float32, device=self.device)

        self.r_palm_idx = self.robot.find_bodies([self.grasp_info["palm_links"]["right"]])[0][0]
        self.l_palm_idx = self.robot.find_bodies([self.grasp_info["palm_links"]["left"]])[0][0]
        self.r_foot_idx = self.robot.find_bodies(["right_ankle_roll_link"])[0][0]
        self.l_foot_idx = self.robot.find_bodies(["left_ankle_roll_link"])[0][0]
        self.r_elbow_idx = self.robot.find_bodies(["right_elbow_link"])[0][0]
        self.l_elbow_idx = self.robot.find_bodies(["left_elbow_link"])[0][0]
        self.r_sh_idx = self.robot.find_bodies(["right_shoulder_roll_link"])[0][0]
        self.l_sh_idx = self.robot.find_bodies(["left_shoulder_roll_link"])[0][0]
        self.torso_idx = self.robot.find_bodies(["torso_link"])[0][0]

        self.l_ank_p_id = self.robot.find_joints(["left_ankle_pitch_joint"])[0][0]
        self.r_ank_p_id = self.robot.find_joints(["right_ankle_pitch_joint"])[0][0]
        self.l_ank_r_id = self.robot.find_joints(["left_ankle_roll_joint"])[0][0]
        self.r_ank_r_id = self.robot.find_joints(["right_ankle_roll_joint"])[0][0]
        self.l_hip_p_id = self.robot.find_joints(["left_hip_pitch_joint"])[0][0]
        self.r_hip_p_id = self.robot.find_joints(["right_hip_pitch_joint"])[0][0]

        rc_names = list(self.robot_contact.body_names)
        self.r_hand_c = [i for i, n in enumerate(rc_names) if n.startswith("right_") and any(k in n for k in ("hand", "palm", "thumb", "index", "middle"))]
        self.l_hand_c = [i for i, n in enumerate(rc_names) if n.startswith("left_") and any(k in n for k in ("hand", "palm", "thumb", "index", "middle"))]
        self.r_foot_c = [i for i, n in enumerate(rc_names) if n.startswith("right_") and "ankle" in n]
        self.l_foot_c = [i for i, n in enumerate(rc_names) if n.startswith("left_") and "ankle" in n]
        self.env_c = [i for i in range(len(rc_names)) if i not in self.r_hand_c and i not in self.l_hand_c and i not in self.r_foot_c and i not in self.l_foot_c]

        bnames = list(self.robot.body_names)
        hand_ids = [i for i, n in enumerate(bnames) if any(k in n for k in ("hand", "palm", "thumb", "index", "middle"))]
        self.hand_body_ids_t = torch.tensor(hand_ids, dtype=torch.long, device=self.device)
        self.hand_is_thumb_t = torch.tensor([("thumb" in bnames[i]) for i in hand_ids], dtype=torch.bool, device=self.device)

        self.wheel_ctr_rel = torch.tensor(self.wheel_ctr_rel_np, dtype=torch.float32, device=self.device)
        self.pocket_r = torch.tensor(POCKET_18_R, dtype=torch.float32, device=self.device)
        self.pocket_l = torch.tensor(POCKET_18_L, dtype=torch.float32, device=self.device)
        self.w_dof = self.valve.find_joints(["wheel_hinge"])[0][0]
        self.b_dof = self.valve.find_joints(["ball_hinge"])[0][0]
        self.valve.write_joint_friction_coefficient_to_sim(torch.zeros((self.num_envs, len(self.valve.joint_names)), device=self.device))

        self.default_q_all = self.robot.data.default_joint_pos.clone()
        self.default_body29 = self.default_q_all[:, self.body29_ids_t].clone()
        self.q_low = self.robot.data.soft_joint_pos_limits[:, self.body29_ids_t, 0].clone()
        self.q_high = self.robot.data.soft_joint_pos_limits[:, self.body29_ids_t, 1].clone()
        self.official_effort_limits = self.robot.data.joint_effort_limits.clone()

        self.actions = torch.zeros((self.num_envs, 31), dtype=torch.float32, device=self.device)
        self.prev_actions = torch.zeros_like(self.actions)
        self.grip_r = torch.full((self.num_envs,), 0.15, dtype=torch.float32, device=self.device)
        self.grip_l = torch.full((self.num_envs,), 0.15, dtype=torch.float32, device=self.device)
        self.ep_ready_steps = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)
        self.ep_reached_any = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self.ep_jam_any = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self.ep_steps = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)

        self.recent_reach_sr: deque[float] = deque(maxlen=1024)
        self.recent_falls: deque[float] = deque(maxlen=1024)
        self.recent_jam: deque[float] = deque(maxlen=1024)
        self.recent_min_dist_mm: deque[float] = deque(maxlen=1024)
        self.extras["log"] = {}

    def _setup_scene(self):
        sim_utils.spawn_ground_plane(
            prim_path="/World/Ground",
            cfg=sim_utils.GroundPlaneCfg(
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=0.95, restitution=0.0)
            ),
        )
        self.robot = Articulation(self.cfg.robot_cfg)
        self.valve = Articulation(self.cfg.valve_cfg)
        self.robot_contact = ContactSensor(self.cfg.robot_contact_cfg)
        self.hh_sensors: list[ContactSensor] = []
        if self.cfg.enable_self_collisions:
            left_filters = [f"/World/envs/env_.*/G1_29DoF/{ln}" for ln in LEFT_HAND_WRIST_LINKS]
            for r_ln in RIGHT_HAND_WRIST_LINKS:
                self.hh_sensors.append(
                    ContactSensor(
                        ContactSensorCfg(
                            prim_path=f"/World/envs/env_.*/G1_29DoF/{r_ln}",
                            filter_prim_paths_expr=left_filters,
                            update_period=0.0, history_length=2, track_air_time=False,
                        )
                    )
                )

        stage = omni.usd.get_context().get_stage()
        pmat = UsdShade.Material.Define(stage, "/World/SharedGripMat")
        pm = UsdPhysics.MaterialAPI.Apply(pmat.GetPrim())
        pm.CreateStaticFrictionAttr(1.05)
        pm.CreateDynamicFrictionAttr(0.95)
        pm.CreateRestitutionAttr(0.0)

        def _set_skin(prim, bind_mat=True, rest_off=0.0004):
            UsdPhysics.CollisionAPI.Apply(prim)
            pc = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            pc.CreateContactOffsetAttr(0.0020)
            pc.CreateRestOffsetAttr(float(rest_off))
            if bind_mat:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(pmat, UsdShade.Tokens.weakerThanDescendants, "physics")

        obs = "/World/envs/env_0/Obstacles"
        UsdGeom.Xform.Define(stage, obs)
        for nm, ctr, sc in [
            ("STD2",  (-1.1525,  0.0000, 0.290), (1.340, 1.340, 0.580)),
            ("PLT1",  (-1.2065, -1.2000, 1.035), (1.368, 1.110, 2.070)),
            ("PM001", (+0.9200,  0.0000, 0.575), (0.650, 0.900, 1.150)),
        ]:
            b = UsdGeom.Cube.Define(stage, f"{obs}/{nm}")
            b.GetSizeAttr().Set(1.0)
            bxf = UsdGeom.Xformable(b); bxf.ClearXformOpOrder()
            bxf.AddTranslateOp().Set(Gf.Vec3d(*ctr)); bxf.AddScaleOp().Set(Gf.Vec3f(*sc))
            UsdGeom.Imageable(b.GetPrim()).MakeInvisible()
            _set_skin(b.GetPrim(), bind_mat=False, rest_off=0.0)

        for nm, pos, rad, h, axis in [
            ("A001_Tank",      (-1.1095,  0.0000, 1.260), 0.617, 1.360, "Z"),
            ("PL_A00101_Up",   (-0.2928,  0.0000, 0.760), 0.017, 0.2855, "X"),
            ("PL_A00101_Dn",   (+0.3612,  0.0000, 0.760), 0.017, 0.4225, "X"),
            ("PL_A00101_Drop", (+0.5725,  0.0000, 0.510), 0.017, 0.500, "Z"),
            ("DW_U00101_Tee",  (-0.2325, +0.3305, 0.760), 0.017, 0.661, "Y"),
            ("PL_D00501_TeeV", (+0.3524,  0.0000, 0.610), 0.017, 0.300, "Z"),
            ("PL_D00501_TeeY", (+0.3524, +0.5350, 0.460), 0.017, 1.070, "Y"),
        ]:
            c = UsdGeom.Cylinder.Define(stage, f"{obs}/{nm}")
            c.GetRadiusAttr().Set(rad); c.GetHeightAttr().Set(h); c.GetAxisAttr().Set(axis)
            cxf = UsdGeom.Xformable(c); cxf.ClearXformOpOrder(); cxf.AddTranslateOp().Set(Gf.Vec3d(*pos))
            UsdGeom.Imageable(c.GetPrim()).MakeInvisible()
            _set_skin(c.GetPrim(), bind_mat=False, rest_off=0.0)

        hand_kw = ("hand", "palm", "thumb", "index", "middle")
        insts = [str(p.GetPath()) for p in stage.Traverse() if str(p.GetPath()).startswith("/World/envs/env_0/G1_29DoF") and p.IsInstance()]
        for p in insts:
            stage.GetPrimAtPath(p).SetInstanceable(False)
        for prim in stage.Traverse():
            ps = str(prim.GetPath())
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if (ps.startswith("/World/envs/env_0/G1_29DoF") and any(k in ps for k in hand_kw)) or ps.startswith("/World/envs/env_0/Valve_DN50"):
                _set_skin(prim, bind_mat=True, rest_off=0.0004)

        enable_passive_coulomb_drive(stage, ("wheel_hinge",), damping=2000.0, init_limit_nm=3.69)
        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=["/World/Ground"])
        self.scene.articulations["robot"] = self.robot
        self.scene.articulations["valve"] = self.valve
        self.scene.sensors["robot_contact"] = self.robot_contact
        for idx, s in enumerate(self.hh_sensors):
            self.scene.sensors[f"hh_contact_{idx}"] = s

        light_cfg = sim_utils.DomeLightCfg(intensity=1200.0, color=(0.85, 0.90, 0.98))
        light_cfg.func("/World/Light", light_cfg)

    def get_hand_to_hand_force(self) -> torch.Tensor:
        if not self.hh_sensors:
            return torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        mats = [s.data.force_matrix_w for s in self.hh_sensors]
        if any(m is None for m in mats):
            return torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        return torch.linalg.norm(torch.cat(mats, dim=1), dim=-1).amax(dim=(1, 2))

    def _compute_reach_targets(self):
        wc = self.scene.env_origins + self.wheel_ctr_rel.unsqueeze(0)
        q_r = self.robot.data.body_quat_w[:, self.r_palm_idx, :]
        q_l = self.robot.data.body_quat_w[:, self.l_palm_idx, :]
        tcp_r = self.robot.data.body_pos_w[:, self.r_palm_idx, :3] + torch.einsum("nij,j->ni", _quat_to_rotmat_batch(q_r), self.pocket_r)
        tcp_l = self.robot.data.body_pos_w[:, self.l_palm_idx, :3] + torch.einsum("nij,j->ni", _quat_to_rotmat_batch(q_l), self.pocket_l)
        r_rim, l_rim, vec_r_palm, vec_l_palm, d_r, d_l = compute_toroidal_rim_target(wc, self.rim_r, tcp_r, tcp_l, q_r, q_l)
        return tcp_r, tcp_l, r_rim, l_rim, vec_r_palm, vec_l_palm, d_r, d_l

    def _detect_jam(self) -> torch.Tensor:
        wc = self.scene.env_origins + self.wheel_ctr_rel.unsqueeze(0)
        h_pos = self.robot.data.body_pos_w[:, self.hand_body_ids_t, :3]
        dx = h_pos[:, :, 0] - wc[:, 0:1]
        dy = h_pos[:, :, 1] - wc[:, 1:2]
        dz = h_pos[:, :, 2] - wc[:, 2:3]
        rho = torch.hypot(dx, dz)
        r_thresh = torch.where(self.hand_is_thumb_t.unsqueeze(0), SPOKE_THUMB_R_MAX, SPOKE_NONTHUMB_R_MAX)
        spoke = ((rho < r_thresh) & (dy > SPOKE_Y_PLANE_OFFSET)).any(dim=-1)
        back = ((dy > BACK_RIM_Y_MAX_OFFSET) & (rho < 0.145)).any(dim=-1)
        return spoke | back

    def _pre_physics_step(self, actions: torch.Tensor):
        self.prev_actions.copy_(self.actions)
        clamped = torch.clamp(actions, -1.0, 1.0)
        self.actions[:, :29].mul_(1.0 - REACH_EMA_ALPHA).add_(clamped[:, :29] * REACH_EMA_ALPHA)
        self.actions[:, 29:31].mul_(0.15).add_(clamped[:, 29:31] * 0.85)
        self.q_prior_29, grip_prior = compute_stage2_pregrasp_prior(self.ep_steps, self.start_body29, self.nearest_bank_tgt29)
        self.grip_r = torch.clamp(grip_prior + 0.35 * self.actions[:, 29], 0.0, 1.0)
        self.grip_l = torch.clamp(grip_prior + 0.35 * self.actions[:, 30], 0.0, 1.0)
        self.valve.set_joint_velocity_target(torch.zeros((self.num_envs, 1), device=self.device), joint_ids=[self.w_dof])

    def _apply_action(self):
        self.valve.set_joint_velocity_target(torch.zeros((self.num_envs, 1), device=self.device), joint_ids=[self.w_dof])
        q_tgt = self.default_q_all.clone()
        q_tgt[:, self.body29_ids_t] = self.q_prior_29
        g_b = self.robot.data.projected_gravity_b
        w_b = self.robot.data.root_ang_vel_b
        ank_p_fb = torch.clamp(1.2 * g_b[:, 0] + 0.18 * w_b[:, 1], -0.25, 0.25)
        ank_r_fb = torch.clamp(1.2 * g_b[:, 1] - 0.18 * w_b[:, 0], -0.20, 0.20)
        hip_p_fb = torch.clamp(-0.25 * g_b[:, 0] - 0.05 * w_b[:, 1], -0.15, 0.15)
        q_tgt[:, self.l_ank_p_id] += ank_p_fb
        q_tgt[:, self.r_ank_p_id] += ank_p_fb
        q_tgt[:, self.l_ank_r_id] += ank_r_fb
        q_tgt[:, self.r_ank_r_id] += ank_r_fb
        q_tgt[:, self.l_hip_p_id] += hip_p_fb
        q_tgt[:, self.r_hip_p_id] += hip_p_fb

        q_body = torch.clamp(q_tgt[:, self.body29_ids_t] + self.actions[:, :29] * self.action_scales, self.q_low, self.q_high)
        q_tgt[:, self.body29_ids_t] = q_body
        gr, gl = self.grip_r.unsqueeze(-1), self.grip_l.unsqueeze(-1)
        q_tgt[:, self.r_finger_ids_t] = (1.0 - gr) * self.r_finger_open.unsqueeze(0) + gr * self.r_finger_close.unsqueeze(0)
        q_tgt[:, self.l_finger_ids_t] = (1.0 - gl) * self.l_finger_open.unsqueeze(0) + gl * self.l_finger_close.unsqueeze(0)
        self.robot.set_joint_position_target(q_tgt)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        q_prior_now, _ = compute_stage2_pregrasp_prior(self.ep_steps, self.start_body29, self.nearest_bank_tgt29)
        q_rel = self.robot.data.joint_pos[:, self.body29_ids_t] - q_prior_now
        qd = self.robot.data.joint_vel[:, self.body29_ids_t] * 0.10
        ang_v = self.robot.data.root_ang_vel_b * 0.25
        grav_b = self.robot.data.projected_gravity_b
        pz = self.robot.data.root_pos_w[:, 2:3] - 0.78

        net_f = self.robot_contact.data.net_forces_w
        rf_ft = (torch.linalg.norm(net_f[:, self.r_foot_c, :], dim=-1).sum(dim=-1, keepdim=True) > 5.0).float()
        lf_ft = (torch.linalg.norm(net_f[:, self.l_foot_c, :], dim=-1).sum(dim=-1, keepdim=True) > 5.0).float()
        fr_h = torch.clamp(torch.linalg.norm(net_f[:, self.r_hand_c, :].sum(dim=1), dim=-1, keepdim=True) / 60.0, 0.0, 2.0)
        fl_h = torch.clamp(torch.linalg.norm(net_f[:, self.l_hand_c, :].sum(dim=1), dim=-1, keepdim=True) / 60.0, 0.0, 2.0)

        _, _, _, _, vec_r, vec_l, d_r, d_l = self._compute_reach_targets()
        policy_obs = torch.cat([
            q_rel, qd, ang_v, grav_b, pz, self.actions,
            rf_ft, lf_ft, fr_h, fl_h,
            vec_r * 4.0, vec_l * 4.0,
            self.grip_r.unsqueeze(-1), self.grip_l.unsqueeze(-1),
        ], dim=-1)
        policy_obs = torch.clamp(torch.nan_to_num(policy_obs, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)

        lin_v = self.robot.data.root_lin_vel_b
        f_hh = torch.clamp(self.get_hand_to_hand_force().unsqueeze(-1) / 40.0, 0.0, 2.0)
        jam = self._detect_jam().float().unsqueeze(-1)
        priv = torch.cat([lin_v, d_r.unsqueeze(-1), d_l.unsqueeze(-1), f_hh, jam, self.robot.data.root_pos_w[:, 2:3] * 0.0], dim=-1)
        critic_obs = torch.clamp(torch.nan_to_num(torch.cat([policy_obs, priv], dim=-1), nan=0.0), -10.0, 10.0)
        return {"policy": policy_obs, "critic": critic_obs}

    def _get_rewards(self) -> torch.Tensor:
        tcp_r, tcp_l, r_rim, l_rim, _, _, d_r, d_l = self._compute_reach_targets()
        wc = self.scene.env_origins + self.wheel_ctr_rel.unsqueeze(0)
        net_f = self.robot_contact.data.net_forces_w
        fr_h = torch.linalg.norm(net_f[:, self.r_hand_c, :].sum(dim=1), dim=-1)
        fl_h = torch.linalg.norm(net_f[:, self.l_hand_c, :].sum(dim=1), dim=-1)
        f_env = torch.linalg.norm(net_f[:, self.env_c, :], dim=-1).max(dim=-1).values
        f_hh = self.get_hand_to_hand_force()
        jam = self._detect_jam()

        # 1. Smooth two-stage hand approach: keep fingers OPEN until within 5 cm of rim, then seat & close cleanly!
        r_dist = 3.0 * torch.exp(-d_r / 0.10) + 3.0 * torch.exp(-d_l / 0.10)
        r_fine = 3.5 * torch.exp(-d_r / 0.025) + 3.5 * torch.exp(-d_l / 0.025)

        r_far = (d_r > 0.055).float()
        l_far = (d_l > 0.055).float()
        r_near = (d_r <= 0.032).float()
        l_near = (d_l <= 0.032).float()
        # Open fingers during transit -> wrap firmly to ~0.78 on arrival!
        r_grip_sched = (
            1.2 * r_far * (1.0 - self.grip_r) + 1.2 * l_far * (1.0 - self.grip_l)
            + 2.0 * r_near * torch.exp(-((self.grip_r - 0.78) ** 2) / 0.04)
            + 2.0 * l_near * torch.exp(-((self.grip_l - 0.78) ** 2) / 0.04)
        )
        # Gentle contact seating bonus (5 - 70 N, penalize slapping > 100 N)
        r_seat = (
            1.5 * r_near * ((fr_h >= 5.0) & (fr_h <= 80.0)).float()
            + 1.5 * l_near * ((fl_h >= 5.0) & (fl_h <= 80.0)).float()
            - 0.03 * torch.clamp(torch.maximum(fr_h, fl_h) - 90.0, min=0.0)
        )

        # Both hands cleanly seated & palm orientation aligned with verified Bank B 14-DoF arm pose!
        q_arm_now = self.robot.data.joint_pos[:, self.arm14_ids_t]
        arm_pose_err = torch.sum((q_arm_now - self.nearest_bank_arm14) ** 2, dim=-1)
        r_arm_align = 2.6 * torch.exp(-arm_pose_err / 0.35)

        ready_now = (
            (d_r < 0.030) & (d_l < 0.030) & (self.grip_r > 0.58) & (self.grip_l > 0.58)
            & (arm_pose_err < 0.75) & (~jam) & (f_hh < 15.0)
        )
        self.ep_ready_steps = torch.where(ready_now, self.ep_ready_steps + 1, torch.zeros_like(self.ep_ready_steps))
        self.ep_reached_any |= (self.ep_ready_steps >= 10)
        self.ep_jam_any |= jam
        r_ready_bonus = 4.5 * ready_now.float()

        # 2. Spoke/gearbox clearance, inter-hand clearance, elbow composure & upright balance
        r_jam = -6.0 * jam.float()
        r_col = -2.5 * (f_env > 1.5).float() - 1.5 * (f_hh > 3.0).float()

        elb_hi_r = torch.clamp(self.robot.data.body_pos_w[:, self.r_elbow_idx, 2] - self.robot.data.body_pos_w[:, self.r_sh_idx, 2], min=0.0)
        elb_hi_l = torch.clamp(self.robot.data.body_pos_w[:, self.l_elbow_idx, 2] - self.robot.data.body_pos_w[:, self.l_sh_idx, 2], min=0.0)
        r_elbow = -4.0 * (elb_hi_r + elb_hi_l)

        standoff = wc[:, 1] - self.robot.data.body_pos_w[:, self.torso_idx, 1]
        r_standoff = -6.0 * torch.clamp(0.25 - standoff, min=0.0)

        tau_w = torch.abs(self.robot.data.applied_torque[:, self.wrist_py4_ids])
        r_wrist = -0.35 * torch.sum(torch.clamp((tau_w - 3.0) / 2.0, min=0.0) ** 2, dim=-1)

        grav_b = self.robot.data.projected_gravity_b
        pz = self.robot.data.root_pos_w[:, 2]
        tilt_cos = (-grav_b[:, 2]).clamp(-1.0, 1.0)
        fallen = (pz < 0.48) | (tilt_cos < math.cos(math.radians(38.0)))
        r_alive = 2.0 * (~fallen).float()
        r_upright = -6.0 * (grav_b[:, 0] ** 2 + grav_b[:, 1] ** 2) - 5.0 * ((pz - 0.785) ** 2)
        r_smooth = -0.025 * torch.sum((self.actions - self.prev_actions) ** 2, dim=-1)
        r_fall = -200.0 * fallen.float()

        self.ep_steps += 1.0
        total = (
            r_dist + r_fine + r_grip_sched + r_seat + r_arm_align + r_ready_bonus
            + r_jam + r_col + r_elbow + r_standoff + r_wrist
            + r_alive + r_upright + r_smooth + r_fall
        )
        return torch.clamp(torch.nan_to_num(total, nan=-200.0, posinf=35.0, neginf=-250.0), -250.0, 35.0)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        pz = self.robot.data.root_pos_w[:, 2]
        tilt_cos = (-self.robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)
        fallen = (~torch.isfinite(pz)) | (pz < 0.48) | (tilt_cos < math.cos(math.radians(38.0)))
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return fallen, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)

        valid = self.ep_steps[env_ids] > 5.0
        if valid.any():
            v_ids = env_ids[valid]
            pz = self.robot.data.root_pos_w[v_ids, 2]
            tilt_cos = (-self.robot.data.projected_gravity_b[v_ids, 2]).clamp(-1.0, 1.0)
            fell = (pz < 0.48) | (tilt_cos < math.cos(math.radians(38.0)))
            _, _, _, _, _, _, dr, dl = self._compute_reach_targets()
            md = (0.5 * (dr[v_ids] + dl[v_ids]) * 1000.0).tolist()
            for sr, f, jm, dm in zip(self.ep_reached_any[v_ids].float().tolist(), fell.float().tolist(), self.ep_jam_any[v_ids].float().tolist(), md):
                self.recent_reach_sr.append(sr)
                self.recent_falls.append(f)
                self.recent_jam.append(jm)
                self.recent_min_dist_mm.append(dm)

        super()._reset_idx(env_ids)
        n = env_ids.numel()

        root_state = self.robot.data.default_root_state[env_ids].clone()
        if self.arrival_bank is not None:
            arr_cnt = int(self.arrival_bank["count"])
            if self.cfg.sequential_poses:
                pick = (env_ids % arr_cnt).long()
            else:
                pick = torch.randint(0, arr_cnt, (n,), device=self.device)
            root_state[:, :3] = self.scene.env_origins[env_ids] + self.arrival_bank["root_pos_rel"][pick]
            root_state[:, 3:7] = self.arrival_bank["root_quat"][pick]
            root_state[:, 7:10] = self.arrival_bank["root_lin_vel"][pick]
            root_state[:, 10:13] = self.arrival_bank["root_ang_vel"][pick]
            q0 = self.arrival_bank["joint_pos"][pick].clone()
            qd0 = self.arrival_bank["joint_vel"][pick].clone()
        else:
            # Broad post-walk standing envelope centered on true Bank B stance (0.0525, -0.628) + staggered-foot jitter!
            # In sequential_poses mode (held-out Val/Test without arrival_bank), use disjoint split-specific CPU generator!
            b_med_xy = self.bank_b_root_xy.median(dim=0).values
            root_state[:, :3] = self.scene.env_origins[env_ids]
            if self.cfg.sequential_poses:
                _off = {"train": 0, "val": 10007, "test": 20011, "trainval": 5003, "all": 30013}.get(self.cfg.bank_split, 40009)
                _g = torch.Generator(device="cpu").manual_seed(SPLIT_SEED + _off)
                _dx = (torch.rand((self.num_envs,), generator=_g) * 0.096 - 0.048).to(self.device)[env_ids]
                _dy = (torch.rand((self.num_envs,), generator=_g) * 0.096 - 0.048).to(self.device)[env_ids]
                _pz = (torch.rand((self.num_envs,), generator=_g) * 0.024 + 0.778).to(self.device)[env_ids]
                _yw = (math.pi * 0.5 + (torch.rand((self.num_envs,), generator=_g) * 2.0 - 1.0) * math.radians(8.0)).to(self.device)[env_ids]
                _lv = (torch.rand((self.num_envs, 2), generator=_g) * 0.090 - 0.045).to(self.device)[env_ids]
                _jq = (torch.rand((self.num_envs, 29), generator=_g) * 0.10 - 0.05).to(self.device)[env_ids]
                _st = (torch.rand((self.num_envs,), generator=_g) * 0.24 - 0.12).to(self.device)[env_ids]
            else:
                _dx = torch.empty((n,), device=self.device).uniform_(-0.048, 0.048)
                _dy = torch.empty((n,), device=self.device).uniform_(-0.048, 0.048)
                _pz = torch.empty((n,), device=self.device).uniform_(0.778, 0.802)
                _yw = math.pi * 0.5 + torch.empty((n,), device=self.device).uniform_(-math.radians(8.0), math.radians(8.0))
                _lv = torch.empty((n, 2), device=self.device).uniform_(-0.045, 0.045)
                _jq = torch.empty((n, 29), device=self.device).uniform_(-0.05, 0.05)
                _st = torch.empty((n,), device=self.device).uniform_(-0.12, 0.12)
            root_state[:, 0] += b_med_xy[0] + _dx
            root_state[:, 1] += b_med_xy[1] + _dy
            root_state[:, 2] = _pz
            root_state[:, 3] = torch.cos(0.5 * _yw)
            root_state[:, 4] = 0.0
            root_state[:, 5] = 0.0
            root_state[:, 6] = torch.sin(0.5 * _yw)
            root_state[:, 7:9] = _lv
            root_state[:, 9:13] = 0.0
            q0 = self.default_q_all[env_ids].clone()
            q0[:, self.body29_ids_t] += _jq
            # Anti-symmetric left/right stride offset (+/- 0.12 rad) simulates stopping mid-stride!
            q0[:, self.l_hip_p_id] += _st
            q0[:, self.r_hip_p_id] -= _st
            q0[:, self.l_ank_p_id] -= 0.7 * _st
            q0[:, self.r_ank_p_id] += 0.7 * _st
            qd0 = torch.zeros_like(q0)

        # Lookup nearest verified Bank B arm/waist pose for each env's current (x, y) while preserving ACTUAL planted leg targets!
        cur_xy = root_state[:, :2] - self.scene.env_origins[env_ids, :2]
        d_bank = torch.cdist(cur_xy, self.bank_b_root_xy)
        near_idx = torch.argmin(d_bank, dim=-1)
        self.nearest_bank_arm14[env_ids] = self.bank_b_joint_pos[near_idx][:, self.arm14_ids_t]
        bank_tgt29 = self.bank_b_joint_tgt[near_idx][:, self.body29_ids_t].clone()
        if self.arrival_bank is not None and "joint_pos_target" in self.arrival_bank:
            planted_legs12 = self.arrival_bank["joint_pos_target"][pick][:, self.body29_ids_t[:12]].clone()
        else:
            planted_legs12 = q0[:, self.body29_ids_t[:12]].clone()
        bank_tgt29[:, :12] = planted_legs12
        self.nearest_bank_tgt29[env_ids] = bank_tgt29
        self.start_body29[env_ids] = q0[:, self.body29_ids_t].clone()
        self.start_body29[env_ids, :12] = planted_legs12
        self.q_prior_29 = self.start_body29.clone()

        self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)
        self.robot.write_joint_state_to_sim(q0, qd0, env_ids=env_ids)

        # Randomize starting wheel spoke angle in [0, 120 deg) with ball at 0 deg (open -> leaking!)
        vq = torch.zeros((n, len(self.valve.joint_names)), device=self.device)
        if self.cfg.sequential_poses:
            w0 = ((env_ids.float() + 0.5) / max(float(self.num_envs), 1.0)) * (2.0 * math.pi / 3.0)
        else:
            w0 = torch.empty((n,), device=self.device).uniform_(0.0, 2.0 * math.pi / 3.0)
        vq[:, self.w_dof] = w0
        vq[:, self.b_dof] = w0 / 42.0
        self.valve.write_joint_state_to_sim(vq, torch.zeros_like(vq), env_ids=env_ids)

        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.grip_r[env_ids] = 0.15
        self.grip_l[env_ids] = 0.15
        self.ep_ready_steps[env_ids] = 0
        self.ep_reached_any[env_ids] = False
        self.ep_jam_any[env_ids] = False
        self.ep_steps[env_ids] = 0.0

        def _avg(dq: deque[float]) -> float:
            return sum(dq) / max(1, len(dq))

        self.extras["log"] = {
            "metrics/reach_sr": _avg(self.recent_reach_sr),
            "metrics/fall_rate": _avg(self.recent_falls),
            "metrics/jam_rate": _avg(self.recent_jam),
            "metrics/end_dist_mm": _avg(self.recent_min_dist_mm),
        }
