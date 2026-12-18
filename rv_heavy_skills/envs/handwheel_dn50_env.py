"""Step 2B v2.1: Self-Contained, Reproducible, Self-Collision-Enabled Whole-Body Handwheel RL Env.

Design & audit fixes built into this unified environment:
  1. Single-command reproducible 2-phase pipeline support (`training_phase=1` gait discovery with
     `enable_self_collisions=False` -> `training_phase=2` hard self-collision refinement with
     `enable_self_collisions=True`, 1,201 active inter-limb PhysX pairs via shared `selfcol_utils.py`).
  2. Strict 3-way Train / Val / Test split (`170 / 42 / 53` from `grasp_init_bank_B.pt`, `SPLIT_SEED=20261211`)
     plus `sequential_poses=True` for strictly independent 1-episode-per-pose evaluation.
  3. Dedicated Left-Hand/Wrist <-> Right-Hand/Wrist filtered `ContactSensor` (`11x11` link force matrix)
     to explicitly measure and penalize hand-to-hand collisions separately from wheel-rim turning forces.
  4. Calm human cadence (capped at +3.60 deg/step = 0.50 rev/s, strong overspeed brake >0.60 rev/s,
     per-joint residual scaling: 0.70-0.75 rad shoulder/elbow vs 0.40 rad 5 N*m wrist pitch/yaw, EMA alpha=0.62).
  5. Mixed-resistance curriculum (50% nominal [0.90x, 1.10x] anchored at all times + 50% high-res DR up to 2.0x)
     preventing late-stage degradation, paired with strong spoke (<76/70 mm) & gearbox (+95 mm) protection.
  6. 15% near-close episode resets (9.80-10.20 turns = 84.5-88.0 deg ball) in every stage + strong post-close
     release reward (ball >= 88.5 deg: open fingers, retract hands 9 cm clear of wheel, zero residual force).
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
from rv_heavy_skills.physics.gear_resistance import TensorPassiveGear, enable_passive_coulomb_drive
from rv_heavy_skills.physics.selfcol_utils import (
    LEFT_HAND_WRIST_LINKS,
    RIGHT_HAND_WRIST_LINKS,
    SPLIT_SEED,
    build_selfcol_filtered_g1_usd,
    split_pose_indices,
)


BODY_29_JOINTS = [
    # 12 Leg joints
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    # 3 Waist joints
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    # 14 Arm joints
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

# Per-joint residual scales: full 0.70-0.75 rad reach on 25 N*m shoulder/elbow joints for multi-turn re-gripping,
# paired with tight 0.40 rad cap on 5 N*m wrist pitch/yaw + EMA low-pass filter to prevent slap spikes & wrist saturation!
_ARM7_SCALES = [0.75, 0.70, 0.70, 0.75, 0.60, 0.40, 0.40]
ACTION_SCALES_29 = [0.26] * 12 + [0.36] * 3 + _ARM7_SCALES + _ARM7_SCALES
ACTION_EMA_ALPHA = 0.62
STAGE_NAMES = ("P-1", "P-2", "P-3")

VT1_WORLD_XY = (5.0525, 8.1500)
VALVE_POS_REL = (0.0, 0.0, 0.760)
VALVE_ROT_WXYZ = (1.0, 0.0, 0.0, 0.0)

POCKET_18_R = (0.056, +0.028, 0.0)
POCKET_18_L = (0.056, -0.028, 0.0)

# Bank-B-verified spoke & gearbox clearance thresholds:
# In valid cylindrical rim grasp, curled index/middle sit at rho>=0.096, dy<=+0.050; thumb sits at rho>=0.080, dy<=-0.016.
SPOKE_NONTHUMB_R_MAX = 0.076     # True inner spoke/hub zone (<76 mm, leaving 20 mm margin for curled cylindrical grasp)
SPOKE_THUMB_R_MAX = 0.070        # Thumb front-face clearance (<70 mm inside spoke plane)
SPOKE_Y_PLANE_OFFSET = -0.008    # Spoke disk plane starts at y >= wc_y - 8 mm
BACK_RIM_Y_MAX_OFFSET = +0.080   # 15 mm safety buffer in front of gearbox (+95 mm), avoids false positive on curled fingertips (+50..+72 mm)
GEARBOX_REAL_Y_OFFSET = +0.095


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


def _quat_mul_z(q: torch.Tensor, dyaw: torch.Tensor) -> torch.Tensor:
    half = 0.5 * dyaw
    cw, cz = torch.cos(half), torch.sin(half)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.stack([
        cw * w - cz * z,
        cw * x - cz * y,
        cw * y + cz * x,
        cw * z + cz * w,
    ], dim=-1)


def _wrap_angle_rad(ang: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(ang), torch.cos(ang))


@configclass
class HandwheelValveV2EnvCfg(DirectRLEnvCfg):
    # 200 Hz physics (dt=0.005), 50 Hz policy (decimation=4); 14-26 s training, 60 s in 10.5-turn eval
    decimation: int = 4
    episode_length_s: float = 20.0
    action_space: int = 31         # 29 body joints + 2 continuous hand grip scalars
    observation_space: int = 124
    state_space: int = 134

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
    bank_path: str = str(INIT_BANKS_DIR / "grasp_init_bank_B.pt")
    bank_split: str = "train"             # "train" (170) | "val" (42) | "test" (53) | "trainval" (212) | "all" (265)
    eval_ood_xy_m: float = 0.0
    eval_ood_yaw_deg: float = 0.0
    fixed_pose_idx: int | None = None
    sequential_poses: bool = False        # True -> env i uses pose i (strictly 1 independent episode per pose!)

    enable_self_collisions: bool = True   # Phase 1: False (gait discovery); Phase 2 & all eval/render: True (1,201 pairs)
    training_phase: int = 2               # 1 = from-scratch gait discovery | 2 = hard self-collision refinement

    fixed_res_scale: float | None = None
    eval_full_10_5_turns: bool = False
    enable_dr: bool = True

    arm_torque_penalty_weight: float = -0.10
    wrist_protect_weight: float = -0.55

    robot_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/G1_29DoF",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(DEFAULT_ASSETS_DIR / "g1_29dof_dex3_usd/g1_29dof_with_hand_rev_1_0.usd"),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                max_depenetration_velocity=1.5,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                fix_root_link=False,              # STRICTLY FREE BASE!
                enabled_self_collisions=True,     # Configured dynamically from cfg.enable_self_collisions in __init__
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0525, -0.56, 0.805),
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
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                max_depenetration_velocity=1.5,
            ),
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
                stiffness=0.0,
                damping=2000.0,
                friction=0.0,
                effort_limit_sim=3.69,
            ),
            "ball_free": ImplicitActuatorCfg(
                joint_names_expr=["ball_hinge"],
                stiffness=0.0,
                damping=0.0,
                friction=0.0,
                effort_limit_sim=0.0,
            ),
        },
    )
    robot_contact_cfg: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/G1_29DoF/.*",
        update_period=0.0,
        history_length=2,
        track_air_time=False,
    )
    # Dedicated Left-Hand/Wrist <-> Right-Hand/Wrist filtered ContactSensor (11x11 force matrix)
    contact_safety_v22: bool = False  # Step 2B v2.2: 13 cm inter-hand cushion + stronger hh penalty + waist_rp/ankle saturation guard
    hand_to_hand_contact_cfg: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/G1_29DoF/right_(wrist|hand)_.*_link",
        filter_prim_paths_expr=[
            f"/World/envs/env_.*/G1_29DoF/{ln}" for ln in LEFT_HAND_WRIST_LINKS
        ],
        update_period=0.0,
        history_length=2,
        track_air_time=False,
    )


class HandwheelValveV2Env(DirectRLEnv):
    """GPU-vectorized Self-Collision-Enabled Calm Human-Paced Whole-Body Handwheel DirectRLEnv (Step 2B v2.1)."""

    cfg: HandwheelValveV2EnvCfg

    def __init__(self, cfg: HandwheelValveV2EnvCfg, render_mode: str | None = None, **kwargs):
        step1 = Path(cfg.step1_dir)
        self.dn50_card = json.loads((step1 / "bray-7100-dn050-npt-ftg42l/params.json").read_text(encoding="utf-8"))
        self.grasp_info = json.loads(resolve_bank_file("task1_5_grasp_pocket_report.json", step1).read_text(encoding="utf-8"))

        self.gear_ratio = float(self.dn50_card["motion"]["gear_ratio"])
        self.ball_travel_deg = float(self.dn50_card["motion"]["ball_travel_deg"])
        self.wheel_travel_deg = self.ball_travel_deg * self.gear_ratio
        self.nom_efficiency = float(self.dn50_card["resistance"]["efficiency"])
        self.nom_breakaway_nm = float(self.dn50_card["resistance"]["stem_close"][0][1]) / (self.gear_ratio * self.nom_efficiency)
        wheel_local = np.array(self.dn50_card["motion"]["wheel_center_m"], dtype=np.float32)
        self.wheel_ctr_rel_np = np.array(VALVE_POS_REL, dtype=np.float32) + wheel_local
        self.rim_r = float(self.dn50_card["resistance"]["effective_rim_radius_mm"]) / 1000.0

        src_g1 = step1 / "g1_29dof_dex3_usd/g1_29dof_with_hand_rev_1_0.usd"
        if cfg.enable_self_collisions:
            dst_g1 = step1 / "g1_29dof_dex3_usd/g1_29dof_with_hand_selfcol.usd"
            n_filt, n_act = build_selfcol_filtered_g1_usd(src_g1, dst_g1)
            print(
                f"[HandwheelValveV2Env] Phase={cfg.training_phase} | self_collisions=True "
                f"(filtered={n_filt}, active_interlimb_pairs={n_act})",
                flush=True,
            )
            cfg.robot_cfg.spawn.usd_path = str(dst_g1)
            cfg.robot_cfg.spawn.articulation_props.enabled_self_collisions = True
        else:
            print(f"[HandwheelValveV2Env] Phase={cfg.training_phase} | self_collisions=False (Phase-1 gait discovery)", flush=True)
            cfg.robot_cfg.spawn.usd_path = str(src_g1)
            cfg.robot_cfg.spawn.articulation_props.enabled_self_collisions = False
        cfg.valve_cfg.spawn.usd_path = str(step1 / "bray-7100-dn050-npt-ftg42l/valve.usd")

        super().__init__(cfg, render_mode=render_mode, **kwargs)

        self.wheel_ctr_rel = torch.tensor(self.wheel_ctr_rel_np, dtype=torch.float32, device=self.device)
        self.pocket_r = torch.tensor(POCKET_18_R, dtype=torch.float32, device=self.device)
        self.pocket_l = torch.tensor(POCKET_18_L, dtype=torch.float32, device=self.device)
        self.head_tip_local = torch.tensor([0.05, 0.0, 0.45], dtype=torch.float32, device=self.device)

        bank = torch.load(cfg.bank_path, map_location=self.device)
        total_cnt = int(bank["count"])
        sel = split_pose_indices(total_cnt, cfg.bank_split, seed=SPLIT_SEED).to(self.device)

        self.bank_count = int(sel.numel())
        self.bank_root_rel = bank["root_pos_rel"].to(self.device)[sel]
        self.bank_root_quat = bank["root_quat"].to(self.device)[sel]
        self.bank_joint_pos = bank["joint_pos"].to(self.device)[sel]
        self.bank_joint_tgt = bank.get("joint_pos_target", bank["joint_pos"]).to(self.device)[sel]
        self.bank_valve_pos = bank["valve_joint_pos"].to(self.device)[sel]
        print(
            f"[HandwheelValveV2Env] Split='{cfg.bank_split}' -> {self.bank_count}/{total_cnt} poses | "
            f"self_collisions={cfg.enable_self_collisions} | sequential={cfg.sequential_poses} | "
            f"wheel_ctr={np.round(self.wheel_ctr_rel_np, 4).tolist()}",
            flush=True,
        )

        # Joint & body mappings
        self.body29_ids = [self.robot.find_joints([jn])[0][0] for jn in BODY_29_JOINTS]
        self.body29_ids_t = torch.tensor(self.body29_ids, dtype=torch.long, device=self.device)
        self.action_scales = torch.tensor(ACTION_SCALES_29, dtype=torch.float32, device=self.device)

        self.leg12_ids = self.body29_ids[:12]
        self.waist3_ids = self.body29_ids[12:15]
        self.waist_rp2_ids = self.body29_ids[13:15]  # waist_roll_joint, waist_pitch_joint (official limit 35.0 Nm)
        self.ankle4_ids = [
            self.robot.find_joints([jn])[0][0]
            for jn in ("left_ankle_pitch_joint", "right_ankle_pitch_joint", "left_ankle_roll_joint", "right_ankle_roll_joint")
        ]
        self.arm14_ids = self.body29_ids[15:]
        self.arm_main10_ids = [
            self.robot.find_joints([jn])[0][0]
            for jn in BODY_29_JOINTS[15:]
            if not ("wrist_pitch" in jn or "wrist_yaw" in jn)
        ]
        self.wrist_py4_ids = [
            self.robot.find_joints([jn])[0][0]
            for jn in BODY_29_JOINTS[15:]
            if ("wrist_pitch" in jn or "wrist_yaw" in jn)
        ]
        self.wrist_py4_ids_t = torch.tensor(self.wrist_py4_ids, dtype=torch.long, device=self.device)
        self.l_sh_roll_id = self.robot.find_joints(["left_shoulder_roll_joint"])[0][0]
        self.r_sh_roll_id = self.robot.find_joints(["right_shoulder_roll_joint"])[0][0]

        # Dex3-1 open <-> closed (Ø18 mm rim) finger targets
        r_idx, r_close, r_open = [], [], []
        l_idx, l_close, l_open = [], [], []
        for jn, val in self.grasp_info["curl_18_angles"].items():
            jid = self.robot.find_joints([jn])[0][0]
            if jn.startswith("right_"):
                r_idx.append(jid)
                r_close.append(float(val))
                r_open.append(-0.90 if "thumb_1" in jn else 0.0)
            else:
                l_idx.append(jid)
                l_close.append(float(val))
                l_open.append(+0.90 if "thumb_1" in jn else 0.0)
        self.r_finger_ids_t = torch.tensor(r_idx, dtype=torch.long, device=self.device)
        self.r_finger_close = torch.tensor(r_close, dtype=torch.float32, device=self.device)
        self.r_finger_open = torch.tensor(r_open, dtype=torch.float32, device=self.device)
        self.l_finger_ids_t = torch.tensor(l_idx, dtype=torch.long, device=self.device)
        self.l_finger_close = torch.tensor(l_close, dtype=torch.float32, device=self.device)
        self.l_finger_open = torch.tensor(l_open, dtype=torch.float32, device=self.device)

        # Key bodies for posture, elbow tuck, and hand-to-hand / arm-to-torso clearance audit
        self.r_palm_idx = self.robot.find_bodies([self.grasp_info["palm_links"]["right"]])[0][0]
        self.l_palm_idx = self.robot.find_bodies([self.grasp_info["palm_links"]["left"]])[0][0]
        self.r_elbow_idx = self.robot.find_bodies(["right_elbow_link"])[0][0]
        self.l_elbow_idx = self.robot.find_bodies(["left_elbow_link"])[0][0]
        self.r_sh_idx = self.robot.find_bodies(["right_shoulder_roll_link"])[0][0]
        self.l_sh_idx = self.robot.find_bodies(["left_shoulder_roll_link"])[0][0]
        self.torso_idx = self.robot.find_bodies(["torso_link"])[0][0]
        self.r_foot_idx = self.robot.find_bodies(["right_ankle_roll_link"])[0][0]
        self.l_foot_idx = self.robot.find_bodies(["left_ankle_roll_link"])[0][0]
        self.head_idx = self.robot.find_bodies(["head_link"])[0][0]
        self.pelvis_body_id = [self.robot.find_bodies(["pelvis"])[0][0]]

        all_bnames = list(self.robot.body_names)
        hand_kw = ("hand", "palm", "thumb", "index", "middle")
        hand_ids = [i for i, n in enumerate(all_bnames) if any(k in n for k in hand_kw)]
        self.hand_body_ids_t = torch.tensor(hand_ids, dtype=torch.long, device=self.device)
        self.hand_is_thumb_t = torch.tensor(
            ["thumb" in all_bnames[i] for i in hand_ids], dtype=torch.bool, device=self.device
        )
        self.r_armhand_ids_t = torch.tensor(
            [i for i, n in enumerate(all_bnames) if n.startswith("right_") and any(k in n for k in ("wrist", "hand", "palm", "thumb", "index", "middle"))],
            dtype=torch.long, device=self.device,
        )
        self.l_armhand_ids_t = torch.tensor(
            [i for i, n in enumerate(all_bnames) if n.startswith("left_") and any(k in n for k in ("wrist", "hand", "palm", "thumb", "index", "middle"))],
            dtype=torch.long, device=self.device,
        )

        self.l_ank_p_id = self.robot.find_joints(["left_ankle_pitch_joint"])[0][0]
        self.r_ank_p_id = self.robot.find_joints(["right_ankle_pitch_joint"])[0][0]
        self.l_ank_r_id = self.robot.find_joints(["left_ankle_roll_joint"])[0][0]
        self.r_ank_r_id = self.robot.find_joints(["right_ankle_roll_joint"])[0][0]
        self.l_hip_p_id = self.robot.find_joints(["left_hip_pitch_joint"])[0][0]
        self.r_hip_p_id = self.robot.find_joints(["right_hip_pitch_joint"])[0][0]

        rc_names = list(self.robot_contact.body_names)
        self.r_hand_c = [i for i, n in enumerate(rc_names) if n.startswith("right_") and any(k in n for k in hand_kw)]
        self.l_hand_c = [i for i, n in enumerate(rc_names) if n.startswith("left_") and any(k in n for k in hand_kw)]
        self.r_foot_c = [i for i, n in enumerate(rc_names) if n.startswith("right_") and "ankle" in n]
        self.l_foot_c = [i for i, n in enumerate(rc_names) if n.startswith("left_") and "ankle" in n]
        self.env_c = [
            i for i in range(len(rc_names))
            if i not in self.r_hand_c and i not in self.l_hand_c and i not in self.r_foot_c and i not in self.l_foot_c
        ]

        self.w_dof = self.valve.find_joints(["wheel_hinge"])[0][0]
        self.b_dof = self.valve.find_joints(["ball_hinge"])[0][0]
        self.valve.write_joint_friction_coefficient_to_sim(
            torch.zeros((self.num_envs, len(self.valve.joint_names)), device=self.device)
        )

        init_scale = float(cfg.fixed_res_scale) if cfg.fixed_res_scale is not None else 0.50
        self.stage_idx = 0
        self.train_scale_lo = init_scale
        self.train_scale_hi = init_scale
        self.mix_nominal_prob = 0.0
        self.near_close_prob = 0.15 if cfg.fixed_res_scale is None else 0.0
        self.strict_w = 1.0
        self.comfort_zone_w = 0.40 if cfg.fixed_res_scale is None else 1.0
        self.relay_guide_w = 1.0 if cfg.fixed_res_scale is None else 0.45
        self.enable_push_stage = False

        self.res_model = TensorPassiveGear(
            self.dn50_card,
            num_envs=self.num_envs,
            dt=cfg.sim.dt * cfg.decimation,
            device=self.device,
            stem_scale=init_scale,
            efficiency=self.nom_efficiency,
        )
        self._base_active_lim = torch.full((self.num_envs,), 3.69, dtype=torch.float32, device=self.device)
        self._last_active_lim = torch.full((self.num_envs,), -1.0, dtype=torch.float32, device=self.device)

        self.official_effort_limits = self.robot.data.joint_effort_limits.clone()
        self.q_low = self.robot.data.soft_joint_pos_limits[:, self.body29_ids_t, 0].clone()
        self.q_high = self.robot.data.soft_joint_pos_limits[:, self.body29_ids_t, 1].clone()
        self.default_body29 = self.robot.data.default_joint_pos[:, self.body29_ids_t].clone()

        self.ep_ground_fric = torch.full((self.num_envs,), 0.85, dtype=torch.float32, device=self.device)
        self.ep_grip_fric = torch.full((self.num_envs,), 1.00, dtype=torch.float32, device=self.device)
        self.ep_mass_scale = torch.ones((self.num_envs,), dtype=torch.float32, device=self.device)
        self.ep_stem_scale = torch.full((self.num_envs,), init_scale, dtype=torch.float32, device=self.device)
        self.ep_efficiency = torch.full((self.num_envs,), self.nom_efficiency, dtype=torch.float32, device=self.device)
        self._apply_physx_dr()

        # Runtime buffers (with EMA smoothed actions!)
        self.q_ref_all = self.robot.data.default_joint_pos.clone()
        self.actions = torch.zeros((self.num_envs, 31), dtype=torch.float32, device=self.device)
        self.raw_actions = torch.zeros_like(self.actions)
        self.prev_actions = torch.zeros_like(self.actions)
        self.delayed_actions = torch.zeros_like(self.actions)
        self.action_delay_mask = torch.zeros((self.num_envs, 1), dtype=torch.float32, device=self.device)
        self.grip_r = torch.full((self.num_envs,), 0.95, dtype=torch.float32, device=self.device)
        self.grip_l = torch.full((self.num_envs,), 0.95, dtype=torch.float32, device=self.device)

        self.start_wheel_deg = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.prev_wheel_deg = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.ep_max_turn_deg = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.ep_last_turn_milestone = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)
        self.prev_f_r = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.prev_f_l = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)

        # Deliberate slow alternating relay state (0 = Right drives [+20..+98 deg], 1 = Left drives [-98..-20 deg])
        self.active_hand = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)
        self.phase_timer = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.phase_start_turn_deg = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)

        self.r_in_contact = torch.ones((self.num_envs,), dtype=torch.bool, device=self.device)
        self.l_in_contact = torch.ones((self.num_envs,), dtype=torch.bool, device=self.device)
        self.r_air_time = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.l_air_time = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.r_rel_phi = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.l_rel_phi = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.last_regrip_turn_deg = torch.full((self.num_envs,), -90.0, dtype=torch.float32, device=self.device)

        self.push_timer = torch.empty((self.num_envs,), device=self.device).uniform_(3.5, 5.5)
        self.push_rem = torch.zeros((self.num_envs,), device=self.device)
        self.push_force = torch.zeros((self.num_envs, 1, 3), device=self.device)

        # Telemetry accumulators
        self.ep_regrips = torch.zeros((self.num_envs,), device=self.device)
        self.ep_jam_steps = torch.zeros((self.num_envs,), device=self.device)
        self.ep_arm_peak_max = torch.zeros((self.num_envs,), device=self.device)
        self.ep_arm_mean_sum = torch.zeros((self.num_envs,), device=self.device)
        self.ep_arm_sat_steps = torch.zeros((self.num_envs,), device=self.device)
        self.ep_wrist_sat_steps = torch.zeros((self.num_envs,), device=self.device)
        self.ep_max_env_f = torch.zeros((self.num_envs,), device=self.device)
        self.ep_max_hh_f = torch.zeros((self.num_envs,), device=self.device)
        self.ep_max_hand_f = torch.zeros((self.num_envs,), device=self.device)
        self.ep_min_hh_dist = torch.full((self.num_envs,), 1.0, device=self.device)
        self.ep_steps_active = torch.zeros((self.num_envs,), device=self.device)

        self.recent_turns: deque[float] = deque(maxlen=1024)
        self.recent_regrips: deque[float] = deque(maxlen=1024)
        self.recent_jam_ep: deque[float] = deque(maxlen=1024)
        self.recent_falls: deque[float] = deque(maxlen=1024)
        self.recent_env_cols: deque[float] = deque(maxlen=1024)
        self.recent_hh_cols: deque[float] = deque(maxlen=1024)
        self.recent_arm_mean: deque[float] = deque(maxlen=1024)
        self.recent_arm_peak: deque[float] = deque(maxlen=1024)
        self.recent_wrist_sat: deque[float] = deque(maxlen=1024)
        self.recent_peak_hf: deque[float] = deque(maxlen=1024)
        self.recent_min_hh_mm: deque[float] = deque(maxlen=1024)
        self.recent_ball_deg: deque[float] = deque(maxlen=1024)
        self.extras["log"] = {}

    def _apply_physx_dr(self):
        all_ids_cpu = torch.arange(self.num_envs, dtype=torch.int32, device="cpu")
        if self.cfg.enable_dr and self.cfg.fixed_res_scale is None:
            g_fric = torch.empty((self.num_envs,), device="cpu").uniform_(0.60, 1.00)
            h_fric = torch.empty((self.num_envs,), device="cpu").uniform_(0.85, 1.20)
            m_scale = torch.empty((self.num_envs,), device="cpu").uniform_(0.92, 1.08)
        else:
            g_fric = torch.full((self.num_envs,), 0.85, device="cpu")
            h_fric = torch.full((self.num_envs,), 1.05, device="cpu")
            m_scale = torch.ones((self.num_envs,), device="cpu")

        self.ep_ground_fric.copy_(g_fric.to(self.device))
        self.ep_grip_fric.copy_(h_fric.to(self.device))
        self.ep_mass_scale.copy_(m_scale.to(self.device))

        masses = self.robot.root_physx_view.get_masses().clone() * m_scale.unsqueeze(-1)
        self.robot.root_physx_view.set_masses(masses, all_ids_cpu)

        r_mats = self.robot.root_physx_view.get_material_properties().clone()
        hand_mask = r_mats[0, :, 0] > 1.02
        non_hand = ~hand_mask
        r_mats[:, non_hand, 0] = g_fric.unsqueeze(-1)
        r_mats[:, non_hand, 1] = (0.90 * g_fric).unsqueeze(-1)
        r_mats[:, non_hand, 2] = 0.0
        if hand_mask.any():
            r_mats[:, hand_mask, 0] = 1.0
            r_mats[:, hand_mask, 1] = 0.95
            r_mats[:, hand_mask, 2] = 0.0
        self.robot.root_physx_view.set_material_properties(r_mats, all_ids_cpu)

        v_mats = self.valve.root_physx_view.get_material_properties().clone()
        v_mats[:, :, 0] = h_fric.unsqueeze(-1)
        v_mats[:, :, 1] = (0.90 * h_fric).unsqueeze(-1)
        v_mats[:, :, 2] = 0.0
        self.valve.root_physx_view.set_material_properties(v_mats, all_ids_cpu)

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
                            update_period=0.0,
                            history_length=2,
                            track_air_time=False,
                        )
                    )
                )
        self.hand_to_hand_contact = self.hh_sensors if self.hh_sensors else None

        stage = omni.usd.get_context().get_stage()
        pmat = UsdShade.Material.Define(stage, "/World/SharedGripMat")
        pm = UsdPhysics.MaterialAPI.Apply(pmat.GetPrim())
        pm.CreateStaticFrictionAttr(1.05)
        pm.CreateDynamicFrictionAttr(0.95)
        pm.CreateRestitutionAttr(0.0)

        def _set_skin(prim, bind_mat=True, rest_off=0.0005):
            UsdPhysics.CollisionAPI.Apply(prim)
            pc = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            pc.CreateContactOffsetAttr(0.0020)
            pc.CreateRestOffsetAttr(float(rest_off))
            if bind_mat:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(pmat, UsdShade.Tokens.weakerThanDescendants, "physics")

        # Complete V-T1 workshop obstacles from scene_meta.json
        obs = "/World/envs/env_0/Obstacles"
        UsdGeom.Xform.Define(stage, obs)
        for nm, ctr, sc in [
            ("STD2",  (-1.1525,  0.0000, 0.290), (1.340, 1.340, 0.580)),
            ("PLT1",  (-1.2065, -1.2000, 1.035), (1.368, 1.110, 2.070)),
            ("PM001", (+0.9200,  0.0000, 0.575), (0.650, 0.900, 1.150)),
        ]:
            b = UsdGeom.Cube.Define(stage, f"{obs}/{nm}")
            b.GetSizeAttr().Set(1.0)
            bxf = UsdGeom.Xformable(b)
            bxf.ClearXformOpOrder()
            bxf.AddTranslateOp().Set(Gf.Vec3d(*ctr))
            bxf.AddScaleOp().Set(Gf.Vec3f(*sc))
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
            c.GetRadiusAttr().Set(rad)
            c.GetHeightAttr().Set(h)
            c.GetAxisAttr().Set(axis)
            cxf = UsdGeom.Xformable(c)
            cxf.ClearXformOpOrder()
            cxf.AddTranslateOp().Set(Gf.Vec3d(*pos))
            UsdGeom.Imageable(c.GetPrim()).MakeInvisible()
            _set_skin(c.GetPrim(), bind_mat=False, rest_off=0.0)

        # De-instance robot colliders, apply +0.5 mm positive skin rest_offset to hands & valve rim,
        # and filter ONLY hop<=2 internal gimbal/knuckle pairs so true inter-limb self-collisions work cleanly!
        hand_kw = ("hand", "palm", "thumb", "index", "middle")
        inst_paths = [
            str(p.GetPath()) for p in stage.Traverse()
            if str(p.GetPath()).startswith("/World/envs/env_0/G1_29DoF") and p.IsInstance()
        ]
        for p in inst_paths:
            stage.GetPrimAtPath(p).SetInstanceable(False)

        for prim in stage.Traverse():
            ps = str(prim.GetPath())
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if ps.startswith("/World/envs/env_0/G1_29DoF") and any(k in ps for k in hand_kw):
                _set_skin(prim, bind_mat=True, rest_off=0.0004)
            elif ps.startswith("/World/envs/env_0/Valve_DN50"):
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

    def get_hand_to_hand_force_matrix(self) -> torch.Tensor | None:
        """Return (N, 11, 11, 3) pairwise force matrix across all 11x11 Right <-> Left hand/wrist links."""
        if not self.hh_sensors:
            return None
        mats = [s.data.force_matrix_w for s in self.hh_sensors]
        if any(m is None for m in mats):
            return None
        return torch.cat(mats, dim=1)

    def get_hand_to_hand_force(self) -> torch.Tensor:
        """Return max pairwise contact force (N) across all 11x11 Right-Hand/Wrist <-> Left-Hand/Wrist pairs."""
        fm = self.get_hand_to_hand_force_matrix()
        if fm is None:
            return torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        return torch.linalg.norm(fm, dim=-1).amax(dim=(1, 2))

    def set_curriculum_schedule(self, iter_now: int):
        """Deterministic 2-phase schedule with full 2.0x mastery in Phase 1 + smooth self-collision refinement in Phase 2:

        Phase 1 (training_phase=1, self_collisions=False, 750 iters from scratch):
          P-1 (  0-180): 0.45x-0.55x, strict_w=0.40, near_close=12%, 14 s (discovers single-hand-on-rim alternating gait)
          P-2 (180-420): 0.50x->1.15x ramp, strict_w=0.40->0.80, near_close=15%, 16 s (masters 1.0x + post-close release)
          P-3 (420-750): 50% nominal [0.90, 1.10] + 50% [1.10, 2.05] + eff DR + pushes <=15N, strict_w=0.90, 22 s

        Phase 2 (training_phase=2, self_collisions=True, 550 iters refinement):
          P-1 (  0-150): 50% nominal [0.90, 1.10] + 50% [1.00, 1.65], strict_w=1.0, near_close=15%, 20 s
          P-2 (150-350): 50% nominal [0.90, 1.10] + 50% [1.10, 2.05], strict_w=1.0, near_close=15%, 22 s
          P-3 (350-550): 50% nominal [0.90, 1.10] + 50% [1.05, 2.05] + eff DR + pushes <=15N, near_close=15%, 24 s
        """
        if int(self.cfg.training_phase) == 1:
            if iter_now < 180:
                self.stage_idx = 0
                self.train_scale_lo, self.train_scale_hi = 0.45, 0.55
                self.mix_nominal_prob = 0.0
                self.comfort_zone_w = 0.35
                self.relay_guide_w = 1.0
                self.strict_w = 0.40
                self.near_close_prob = 0.12
                self.enable_push_stage = False
                self.cfg.episode_length_s = 14.0
            elif iter_now < 420:
                p = (iter_now - 180) / 240.0
                c = 0.50 + 0.65 * p
                self.stage_idx = 1
                self.train_scale_lo, self.train_scale_hi = 0.90 * c, 1.10 * c
                self.mix_nominal_prob = 0.0
                self.comfort_zone_w = float(0.35 + 0.65 * p)
                self.relay_guide_w = float(1.0 - 0.30 * p)
                self.strict_w = float(0.40 + 0.40 * p)
                self.near_close_prob = 0.15
                self.enable_push_stage = False
                self.cfg.episode_length_s = 16.0
            else:
                self.stage_idx = 2
                self.train_scale_lo, self.train_scale_hi = 1.10, 2.05
                self.mix_nominal_prob = 0.50
                self.comfort_zone_w = 1.0
                self.relay_guide_w = 0.60
                self.strict_w = 0.90
                self.near_close_prob = 0.15
                self.enable_push_stage = True
                self.cfg.episode_length_s = 22.0
        else:
            if iter_now < 150:
                self.stage_idx = 0
                self.train_scale_lo, self.train_scale_hi = 1.00, 1.65
                self.mix_nominal_prob = 0.50
                self.comfort_zone_w = 1.0
                self.relay_guide_w = 0.70
                self.strict_w = 1.0
                self.near_close_prob = 0.15
                self.enable_push_stage = False
                self.cfg.episode_length_s = 20.0
            elif iter_now < 350:
                self.stage_idx = 1
                self.train_scale_lo, self.train_scale_hi = 1.10, 2.05
                self.mix_nominal_prob = 0.50
                self.comfort_zone_w = 1.0
                self.relay_guide_w = 0.60
                self.strict_w = 1.0
                self.near_close_prob = 0.15
                self.enable_push_stage = False
                self.cfg.episode_length_s = 22.0
            else:
                self.stage_idx = 2
                self.train_scale_lo, self.train_scale_hi = 1.05, 2.05
                self.mix_nominal_prob = 0.50
                self.comfort_zone_w = 1.0
                self.relay_guide_w = 0.55
                self.strict_w = 1.0
                self.near_close_prob = 0.15
                self.enable_push_stage = True
                self.cfg.episode_length_s = 24.0

    def _pre_physics_step(self, actions: torch.Tensor):
        self.prev_actions.copy_(self.actions)
        clamped = torch.clamp(actions, -1.0, 1.0)
        if self.cfg.enable_dr and self.cfg.fixed_res_scale is None:
            raw = torch.where(self.action_delay_mask > 0.5, self.delayed_actions, clamped)
            self.delayed_actions.copy_(clamped)
        else:
            raw = clamped
        self.raw_actions.copy_(raw)
        # EMA low-pass filter on 29 body joints (smooth trajectories, zero 20 ms slap teleports!) + responsive grip channels
        self.actions[:, :29].mul_(1.0 - ACTION_EMA_ALPHA).add_(raw[:, :29] * ACTION_EMA_ALPHA)
        self.actions[:, 29:31].mul_(0.12).add_(raw[:, 29:31] * 0.88)

        self.grip_r = torch.clamp(0.76 + 0.68 * self.actions[:, 29], 0.0, 1.0)
        self.grip_l = torch.clamp(0.76 + 0.68 * self.actions[:, 30], 0.0, 1.0)

        wq = self.valve.data.joint_pos[:, self.w_dof]
        wqd = self.valve.data.joint_vel[:, self.w_dof]
        _, moving_lim = self.res_model.compute_limits(wq, wqd)
        # Base forward limit (before 200 Hz reverse self-lock check in _apply_action)
        start_c = self.res_model.close_y[0] * self.res_model.scale
        start_o = self.res_model.open_y[0] * self.res_model.scale
        start_nm = torch.where(self.res_model.direction > 0, start_c, start_o)
        self._base_active_lim = torch.where(self.res_model.moving, moving_lim, torch.maximum(start_nm, moving_lim))
        active_lim = self.res_model.substep_limit(wq, wqd, self._base_active_lim)
        if torch.max(torch.abs(active_lim - self._last_active_lim)).item() > 0.01:
            self.valve.write_joint_effort_limit_to_sim(active_lim.unsqueeze(-1), joint_ids=[self.w_dof])
            self._last_active_lim.copy_(active_lim)
        self.valve.set_joint_velocity_target(torch.zeros((self.num_envs, 1), device=self.device), joint_ids=[self.w_dof])

        dt_ctrl = self.cfg.sim.dt * self.cfg.decimation
        if self.cfg.enable_dr and self.cfg.fixed_res_scale is None and self.enable_push_stage:
            self.push_timer -= dt_ctrl
            trigger = self.push_timer <= 0.0
            if trigger.any():
                idx = torch.nonzero(trigger, as_tuple=False).squeeze(-1)
                self.push_timer[idx] = torch.empty((idx.numel(),), device=self.device).uniform_(3.5, 5.5)
                self.push_rem[idx] = 0.10
                ang = torch.empty((idx.numel(),), device=self.device).uniform_(0.0, 2.0 * math.pi)
                mag = torch.empty((idx.numel(),), device=self.device).uniform_(6.0, 15.0)
                self.push_force[idx, 0, 0] = mag * torch.cos(ang)
                self.push_force[idx, 0, 1] = mag * torch.sin(ang)
                self.push_force[idx, 0, 2] = 0.0
            active_push = self.push_rem > 0.0
            self.push_rem = torch.clamp(self.push_rem - dt_ctrl, min=0.0)
            f_apply = torch.where(active_push.view(-1, 1, 1), self.push_force, torch.zeros_like(self.push_force))
            self.robot.set_external_force_and_torque(f_apply, torch.zeros_like(f_apply), body_ids=self.pelvis_body_id)
        else:
            self.robot.set_external_force_and_torque(
                torch.zeros((self.num_envs, 1, 3), device=self.device),
                torch.zeros((self.num_envs, 1, 3), device=self.device),
                body_ids=self.pelvis_body_id,
            )

    def _apply_action(self):
        wq_sub = self.valve.data.joint_pos[:, self.w_dof]
        wqd_sub = self.valve.data.joint_vel[:, self.w_dof]
        sub_lim = self.res_model.substep_limit(wq_sub, wqd_sub, self._base_active_lim)
        if torch.max(torch.abs(sub_lim - self._last_active_lim)).item() > 0.01:
            self.valve.write_joint_effort_limit_to_sim(sub_lim.unsqueeze(-1), joint_ids=[self.w_dof])
            self._last_active_lim.copy_(sub_lim)
        self.valve.set_joint_velocity_target(torch.zeros((self.num_envs, 1), device=self.device), joint_ids=[self.w_dof])

        q_tgt = self.q_ref_all.clone()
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

        delta_29 = self.actions[:, :29] * self.action_scales
        q_body = torch.clamp(q_tgt[:, self.body29_ids_t] + delta_29, self.q_low, self.q_high)
        q_tgt[:, self.body29_ids_t] = q_body

        gr = self.grip_r.unsqueeze(-1)
        gl = self.grip_l.unsqueeze(-1)
        q_tgt[:, self.r_finger_ids_t] = (1.0 - gr) * self.r_finger_open.unsqueeze(0) + gr * self.r_finger_close.unsqueeze(0)
        q_tgt[:, self.l_finger_ids_t] = (1.0 - gl) * self.l_finger_open.unsqueeze(0) + gl * self.l_finger_close.unsqueeze(0)
        self.robot.set_joint_position_target(q_tgt)

    def _compute_hand_rim_geometry(self):
        wc = self.scene.env_origins + self.wheel_ctr_rel.unsqueeze(0)
        q_r = self.robot.data.body_quat_w[:, self.r_palm_idx, :]
        q_l = self.robot.data.body_quat_w[:, self.l_palm_idx, :]
        R_r = _quat_to_rotmat_batch(q_r)
        R_l = _quat_to_rotmat_batch(q_l)
        tcp_r = self.robot.data.body_pos_w[:, self.r_palm_idx, :3] + torch.einsum("nij,j->ni", R_r, self.pocket_r)
        tcp_l = self.robot.data.body_pos_w[:, self.l_palm_idx, :3] + torch.einsum("nij,j->ni", R_l, self.pocket_l)

        def _closest_rim(tcp: torch.Tensor, q_palm: torch.Tensor):
            dx = tcp[:, 0] - wc[:, 0]
            dy = tcp[:, 1] - wc[:, 1]
            dz = tcp[:, 2] - wc[:, 2]
            rho = torch.hypot(dx, dz).clamp(min=1e-5)
            phi = torch.atan2(dx, dz)
            rim_pt = torch.stack([
                wc[:, 0] + self.rim_r * (dx / rho),
                wc[:, 1],
                wc[:, 2] + self.rim_r * (dz / rho),
            ], dim=-1)
            vec_palm = quat_rotate_inverse(q_palm, rim_pt - tcp)
            dist = torch.hypot(rho - self.rim_r, dy)
            return vec_palm, dist, phi

        vec_r, d_r, phi_r = _closest_rim(tcp_r, q_r)
        vec_l, d_l, phi_l = _closest_rim(tcp_l, q_l)
        return vec_r, vec_l, d_r, d_l, phi_r, phi_l, tcp_r, tcp_l

    def _compute_relay_targets(self, phi_r: torch.Tensor, phi_l: torch.Tensor, tcp_r: torch.Tensor, tcp_l: torch.Tensor, b_deg: torch.Tensor):
        """True single-hand-on-rim upper-hemisphere relay + 8.5 cm front retract hover + clean post-close park pose!
        - Right drives [+16 deg .. +108 deg]; hover/entry = +26 deg (8.5 cm in front while Left drives -> ZERO 12:00 collision!)
        - Left  drives [-108 deg .. -16 deg]; hover/entry = -96 deg (8.5 cm in front while Right drives -> ZERO self-braking!)
        - Post-close (ball >= 88.5 deg): both hands park 9.0 cm in front of 10:00 and 2:00 with fingers open!
        """
        wc = self.scene.env_origins + self.wheel_ctr_rel.unsqueeze(0)
        q_r = self.robot.data.body_quat_w[:, self.r_palm_idx, :]
        q_l = self.robot.data.body_quat_w[:, self.l_palm_idx, :]

        r_ready_phi = math.radians(+26.0)
        l_ready_phi = math.radians(-96.0)
        r_ready_rim = torch.stack([
            wc[:, 0] + self.rim_r * math.sin(r_ready_phi),
            wc[:, 1],
            wc[:, 2] + self.rim_r * math.cos(r_ready_phi),
        ], dim=-1)
        l_ready_rim = torch.stack([
            wc[:, 0] + self.rim_r * math.sin(l_ready_phi),
            wc[:, 1],
            wc[:, 2] + self.rim_r * math.cos(l_ready_phi),
        ], dim=-1)

        # 8.5 cm front retract hover -> resting hand stays completely clear of rim, spokes & driving hand!
        r_hover = r_ready_rim.clone()
        r_hover[:, 1] -= 0.085
        l_hover = l_ready_rim.clone()
        l_hover[:, 1] -= 0.085

        # Post-close park targets: 9.0 cm in front of 10:00 and 2:00 with fingers open!
        r_park = torch.stack([wc[:, 0] + 0.12, wc[:, 1] - 0.090, wc[:, 2] + 0.04], dim=-1)
        l_park = torch.stack([wc[:, 0] - 0.12, wc[:, 1] - 0.090, wc[:, 2] + 0.04], dim=-1)

        r_in_transit = (self.active_hand == 1)
        l_in_transit = (self.active_hand == 0)

        # Calm +14 deg lead target along rim for driving hand
        r_drive_pt = torch.stack([
            wc[:, 0] + self.rim_r * torch.sin(torch.clamp(phi_r + math.radians(14.0), min=math.radians(20.0), max=math.radians(104.0))),
            wc[:, 1],
            wc[:, 2] + self.rim_r * torch.cos(torch.clamp(phi_r + math.radians(14.0), min=math.radians(20.0), max=math.radians(104.0))),
        ], dim=-1)
        l_drive_pt = torch.stack([
            wc[:, 0] + self.rim_r * torch.sin(torch.clamp(phi_l + math.radians(14.0), min=math.radians(-104.0), max=math.radians(-16.0))),
            wc[:, 1],
            wc[:, 2] + self.rim_r * torch.cos(torch.clamp(phi_l + math.radians(14.0), min=math.radians(-104.0), max=math.radians(-16.0))),
        ], dim=-1)

        closed_done = (b_deg >= 88.5).unsqueeze(-1)
        r_active_tgt = torch.where((self.active_hand == 0).unsqueeze(-1), r_drive_pt, r_hover)
        l_active_tgt = torch.where((self.active_hand == 1).unsqueeze(-1), l_drive_pt, l_hover)
        r_tgt_w = torch.where(closed_done, r_park, r_active_tgt)
        l_tgt_w = torch.where(closed_done, l_park, l_active_tgt)

        vec_r_tgt_palm = quat_rotate_inverse(q_r, r_tgt_w - tcp_r)
        vec_l_tgt_palm = quat_rotate_inverse(q_l, l_tgt_w - tcp_l)
        d_r_hover = torch.linalg.norm(r_hover - tcp_r, dim=-1)
        d_l_hover = torch.linalg.norm(l_hover - tcp_l, dim=-1)
        d_r_ready = torch.linalg.norm(r_ready_rim - tcp_r, dim=-1)
        d_l_ready = torch.linalg.norm(l_ready_rim - tcp_l, dim=-1)
        d_r_park = torch.linalg.norm(r_park - tcp_r, dim=-1)
        d_l_park = torch.linalg.norm(l_park - tcp_l, dim=-1)
        return vec_r_tgt_palm, vec_l_tgt_palm, r_in_transit, l_in_transit, d_r_hover, d_l_hover, d_r_ready, d_l_ready, d_r_park, d_l_park

    def _detect_spoke_gearbox_jam(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (any_jam, spoke_jam, real_gearbox_jam) across all 16 Dex3-1 hand/finger links."""
        wc = self.scene.env_origins + self.wheel_ctr_rel.unsqueeze(0)
        h_pos = self.robot.data.body_pos_w[:, self.hand_body_ids_t, :3]
        dx = h_pos[:, :, 0] - wc[:, 0:1]
        dy = h_pos[:, :, 1] - wc[:, 1:2]
        dz = h_pos[:, :, 2] - wc[:, 2:3]
        rho = torch.hypot(dx, dz)

        r_thresh = torch.where(self.hand_is_thumb_t.unsqueeze(0), SPOKE_THUMB_R_MAX, SPOKE_NONTHUMB_R_MAX)
        spoke_jam = ((rho < r_thresh) & (dy > SPOKE_Y_PLANE_OFFSET)).any(dim=-1)
        back_margin_jam = ((dy > BACK_RIM_Y_MAX_OFFSET) & (rho < 0.145)).any(dim=-1)
        real_gear_jam = ((dy > GEARBOX_REAL_Y_OFFSET) & (rho < 0.130)).any(dim=-1)
        return (spoke_jam | back_margin_jam), spoke_jam, real_gear_jam

    def _compute_min_interhand_dist(self) -> torch.Tensor:
        """Exact pairwise minimum 3D link-origin distance between Right Wrist/Hand and Left Wrist/Hand."""
        pr = self.robot.data.body_pos_w[:, self.r_armhand_ids_t, :3]  # (N, Hr, 3)
        pl = self.robot.data.body_pos_w[:, self.l_armhand_ids_t, :3]  # (N, Hl, 3)
        diff = pr.unsqueeze(2) - pl.unsqueeze(1)                      # (N, Hr, Hl, 3)
        return torch.linalg.norm(diff, dim=-1).amin(dim=(1, 2))

    def _get_observations(self) -> dict[str, torch.Tensor]:
        q_rel = self.robot.data.joint_pos[:, self.body29_ids_t] - self.default_body29
        qd = self.robot.data.joint_vel[:, self.body29_ids_t] * 0.1
        ang_vel_b = self.robot.data.root_ang_vel_b * 0.25
        grav_b = self.robot.data.projected_gravity_b
        pelvis_z = self.robot.data.root_pos_w[:, 2:3] - 0.75

        net_f = self.robot_contact.data.net_forces_w
        f_r_foot = (torch.linalg.norm(net_f[:, self.r_foot_c, :], dim=-1).sum(dim=-1, keepdim=True) > 5.0).float()
        f_l_foot = (torch.linalg.norm(net_f[:, self.l_foot_c, :], dim=-1).sum(dim=-1, keepdim=True) > 5.0).float()
        f_r_hand_raw = torch.linalg.norm(net_f[:, self.r_hand_c, :].sum(dim=1), dim=-1, keepdim=True)
        f_l_hand_raw = torch.linalg.norm(net_f[:, self.l_hand_c, :].sum(dim=1), dim=-1, keepdim=True)
        f_r_hand = torch.clamp(f_r_hand_raw / 60.0, 0.0, 2.0)
        f_l_hand = torch.clamp(f_l_hand_raw / 60.0, 0.0, 2.0)

        w_rad = self.valve.data.joint_pos[:, self.w_dof:self.w_dof + 1]
        w_vel = self.valve.data.joint_vel[:, self.w_dof:self.w_dof + 1] * 0.2
        turns_done = (w_rad * (180.0 / math.pi) - self.start_wheel_deg.unsqueeze(-1)) / 360.0
        b_deg = self.valve.data.joint_pos[:, self.b_dof] * (180.0 / math.pi)
        ball_frac = b_deg.unsqueeze(-1) / 90.0

        vec_r, vec_l, _, _, phi_r, phi_l, tcp_r, tcp_l = self._compute_hand_rim_geometry()
        vec_r_tgt, vec_l_tgt, _, _, _, _, _, _, _, _ = self._compute_relay_targets(phi_r, phi_l, tcp_r, tcp_l, b_deg)
        active_sign = torch.where(b_deg >= 88.5, 0.0, torch.where(self.active_hand == 0, 1.0, -1.0)).unsqueeze(-1)
        r_geo = torch.cat([vec_r * 4.0, torch.sin(phi_r).unsqueeze(-1), torch.cos(phi_r).unsqueeze(-1), self.grip_r.unsqueeze(-1)], dim=-1)
        l_geo = torch.cat([vec_l * 4.0, torch.sin(phi_l).unsqueeze(-1), torch.cos(phi_l).unsqueeze(-1), self.grip_l.unsqueeze(-1)], dim=-1)

        policy_obs = torch.cat([
            q_rel, qd, ang_vel_b, grav_b, pelvis_z, self.actions,
            f_r_foot, f_l_foot, f_r_hand, f_l_hand,
            torch.sin(w_rad), torch.cos(w_rad), w_vel, turns_done, ball_frac,
            r_geo, l_geo, active_sign, vec_r_tgt * 3.0, vec_l_tgt * 3.0,
        ], dim=-1)
        policy_obs = torch.clamp(torch.nan_to_num(policy_obs, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)

        priv = torch.cat([
            (self.ep_stem_scale / 2.0).unsqueeze(-1),
            (self.ep_efficiency / 0.35).unsqueeze(-1),
            self.ep_ground_fric.unsqueeze(-1),
            self.ep_grip_fric.unsqueeze(-1),
            self.ep_mass_scale.unsqueeze(-1),
            self.robot.data.root_lin_vel_b * 0.5,
            torch.clamp(f_r_hand_raw / 100.0, 0.0, 2.0),
            torch.clamp(f_l_hand_raw / 100.0, 0.0, 2.0),
        ], dim=-1)
        priv = torch.clamp(torch.nan_to_num(priv, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
        return {"policy": policy_obs, "critic": torch.cat([policy_obs, priv], dim=-1)}

    def _get_rewards(self) -> torch.Tensor:
        dt_ctrl = self.cfg.sim.dt * self.cfg.decimation
        w_deg = self.valve.data.joint_pos[:, self.w_dof] * (180.0 / math.pi)
        w_vel_rev = self.valve.data.joint_vel[:, self.w_dof] / (2.0 * math.pi)
        b_deg = self.valve.data.joint_pos[:, self.b_dof] * (180.0 / math.pi)
        delta_deg = w_deg - self.prev_wheel_deg
        self.prev_wheel_deg.copy_(w_deg)

        turn_deg = w_deg - self.start_wheel_deg
        new_high = turn_deg - self.ep_max_turn_deg
        self.ep_max_turn_deg = torch.maximum(self.ep_max_turn_deg, turn_deg)

        grav_b = self.robot.data.projected_gravity_b
        pz = self.robot.data.root_pos_w[:, 2]
        tilt_cos = (-grav_b[:, 2]).clamp(-1.0, 1.0)
        tilt_deg = torch.rad2deg(torch.acos(tilt_cos))
        upright_gate = torch.clamp(1.0 - torch.clamp(tilt_deg - 12.0, min=0.0) / 16.0, 0.0, 1.0)
        fallen = (pz < 0.45) | (tilt_deg > 42.0)
        upright_ok = (tilt_deg < 22.0) & (pz >= 0.66) & (~fallen)

        net_f = self.robot_contact.data.net_forces_w
        f_env = torch.linalg.norm(net_f[:, self.env_c, :], dim=-1).max(dim=-1).values
        self.ep_max_env_f = torch.maximum(self.ep_max_env_f, f_env)
        f_r_mag = torch.linalg.norm(net_f[:, self.r_hand_c, :].sum(dim=1), dim=-1)
        f_l_mag = torch.linalg.norm(net_f[:, self.l_hand_c, :].sum(dim=1), dim=-1)

        _, _, d_r, d_l, phi_r, phi_l, tcp_r, tcp_l = self._compute_hand_rim_geometry()
        d_r_c = torch.clamp(torch.nan_to_num(d_r, nan=1.0), 0.0, 1.0)
        d_l_c = torch.clamp(torch.nan_to_num(d_l, nan=1.0), 0.0, 1.0)

        # Smooth alternating two-hand relay phase (dwell >=0.45 s and either stroke completion OR >=1.35 s)
        self.phase_timer += dt_ctrl
        flip_0_to_1 = (self.active_hand == 0) & (self.phase_timer >= 0.45) & (
            (phi_r >= math.radians(94.0)) | (self.phase_timer >= 1.35)
        )
        flip_1_to_0 = (self.active_hand == 1) & (self.phase_timer >= 0.45) & (
            (phi_l >= math.radians(-18.0)) | (self.phase_timer >= 1.35)
        )
        flipped = flip_0_to_1 | flip_1_to_0
        self.active_hand = torch.where(flip_0_to_1, torch.ones_like(self.active_hand), self.active_hand)
        self.active_hand = torch.where(flip_1_to_0, torch.zeros_like(self.active_hand), self.active_hand)
        self.phase_timer = torch.where(flipped, torch.zeros_like(self.phase_timer), self.phase_timer)
        self.phase_start_turn_deg = torch.where(flipped, turn_deg, self.phase_start_turn_deg)

        _, _, r_in_transit, l_in_transit, d_r_hover, d_l_hover, d_r_ready, d_l_ready, d_r_park, d_l_park = self._compute_relay_targets(
            phi_r, phi_l, tcp_r, tcp_l, b_deg
        )

        jammed, spoke_jam, real_gear_jam = self._detect_spoke_gearbox_jam()
        self.ep_jam_steps += jammed.float()
        hh_dist = self._compute_min_interhand_dist()
        self.ep_min_hh_dist = torch.minimum(self.ep_min_hh_dist, hh_dist)
        f_hh_max = self.get_hand_to_hand_force()
        self.ep_max_hh_f = torch.maximum(self.ep_max_hh_f, torch.where(~fallen, f_hh_max, torch.zeros_like(f_hh_max)))

        r_clean_grasp = (d_r_c < 0.035) & (self.grip_r > 0.65) & (f_r_mag > 2.0) & (phi_r >= math.radians(+10.0)) & (phi_r <= math.radians(110.0))
        l_clean_grasp = (d_l_c < 0.035) & (self.grip_l > 0.65) & (f_l_mag > 2.0) & (phi_l >= math.radians(-110.0)) & (phi_l <= math.radians(-10.0))
        any_clean_grasp = (r_clean_grasp | l_clean_grasp) & (f_hh_max <= 2.0)

        # 1. CALM HUMAN-PACED PROGRESS: capped at +3.60 deg/step = 0.50 rev/s (~21-25 s for 10.5 turns)!
        #    Symmetric base progress + +45% bonus for clean, collision-free cylindrical rim grasp!
        eff_delta = torch.clamp(delta_deg, min=-6.5, max=3.60)
        pos_delta = torch.clamp(eff_delta, min=0.0)
        cur_milestone = torch.clamp(torch.floor(self.ep_max_turn_deg / 360.0).long(), min=0)
        new_milestones = torch.clamp(cur_milestone - self.ep_last_turn_milestone, min=0)
        self.ep_last_turn_milestone = torch.maximum(self.ep_last_turn_milestone, cur_milestone)
        r_prog = (
            upright_gate * 1.25 * eff_delta
            + upright_gate * 0.55 * pos_delta * (any_clean_grasp & (~jammed)).float()
            + 36.0 * (new_milestones.float() * upright_ok.float() * (f_env <= 1.5).float() * (f_hh_max <= 2.0).float() * (~jammed).float())
        )

        # 2. Calm human speed band (0.25-0.55 rev/s ONLY on monotonic new high!) + overspeed brake (>0.65 rev/s)!
        in_band = ((new_high > 0.16) & (w_vel_rev >= 0.25) & (w_vel_rev <= 0.55) & (b_deg < 88.5) & upright_ok & (~jammed)).float()
        overspeed = torch.clamp(torch.abs(w_vel_rev) - 0.65, min=0.0)
        r_cadence = 1.40 * in_band - torch.clamp(3.0 * overspeed + 2.0 * (overspeed ** 2), max=4.0)

        # 3. True single-hand-on-rim relay: driving hand grips rim; resting hand opens & hovers 8.5 cm in front!
        r_on_rim = (f_r_mag > 2.0) & (d_r_c < 0.042)
        l_on_rim = (f_l_mag > 2.0) & (d_l_c < 0.042)
        r_relay = 0.65 * ((new_high > 0.10) & (r_on_rim ^ l_on_rim) & upright_ok).float()

        r_is_drv = (self.active_hand == 0).float()
        l_is_drv = (self.active_hand == 1).float()
        r_drv_term = r_is_drv * (0.85 * torch.exp(-d_r_c / 0.025) + 0.35 * self.grip_r + 0.40 * r_clean_grasp.float())
        l_drv_term = l_is_drv * (0.85 * torch.exp(-d_l_c / 0.025) + 0.35 * self.grip_l + 0.40 * l_clean_grasp.float())

        r_rst_hover = l_is_drv * (0.85 * (1.0 - self.grip_r) + 0.45 * (f_r_mag < 1.0).float() + 1.25 * torch.exp(-d_r_hover / 0.07))
        l_rst_hover = r_is_drv * (0.85 * (1.0 - self.grip_l) + 0.45 * (f_l_mag < 1.0).float() + 1.25 * torch.exp(-d_l_hover / 0.07))

        r_prox = self.relay_guide_w * upright_ok.float() * (b_deg < 88.5).float() * (
            r_drv_term + l_drv_term + r_rst_hover + l_rst_hover
        ) - 0.45 * (torch.clamp(d_r_c - 0.25, min=0.0) + torch.clamp(d_l_c - 0.25, min=0.0))

        # 4. Disjoint quadrants (Left [-108, -14] deg, Right [+14, +108] deg) + smooth inter-hand separation (>=9.5 cm)!
        r_near = (r_on_rim | (d_r_c < 0.042)).float()
        l_near = (l_on_rim | (d_l_c < 0.042)).float()
        exc_r = (torch.clamp(math.radians(+14.0) - phi_r, min=0.0) + torch.clamp(phi_r - math.radians(108.0), min=0.0)) * r_near
        exc_l = (torch.clamp(phi_l - math.radians(-14.0), min=0.0) + torch.clamp(math.radians(-108.0) - phi_l, min=0.0)) * l_near
        r_comfort = -1.6 * self.comfort_zone_w * torch.clamp(exc_r * exc_r + exc_l * exc_l, max=2.0)
        if self.cfg.contact_safety_v22:
            # 13.0 cm early warning cushion (>11.0 cm Dex3-1 hand span) prevents shells from brushing during handovers!
            r_hand_sep = -9.0 * torch.clamp(0.130 - hh_dist, min=0.0)
        else:
            r_hand_sep = -4.5 * torch.clamp(0.095 - hh_dist, min=0.0)

        # 5. Re-grip tracker & gentle re-contact speed penalty (eliminates 400-700 N slaps!)
        v_r_palm = torch.linalg.norm(self.robot.data.body_lin_vel_w[:, self.r_palm_idx, :3], dim=-1)
        v_l_palm = torch.linalg.norm(self.robot.data.body_lin_vel_w[:, self.l_palm_idx, :3], dim=-1)
        r_just_rel = self.r_in_contact & (~r_on_rim)
        l_just_rel = self.l_in_contact & (~l_on_rim)
        self.r_rel_phi = torch.where(r_just_rel, phi_r, self.r_rel_phi)
        self.l_rel_phi = torch.where(l_just_rel, phi_l, self.l_rel_phi)

        r_recontact = (~self.r_in_contact) & r_on_rim
        l_recontact = (~self.l_in_contact) & l_on_rim
        r_valid_rg = r_recontact & (self.r_air_time >= 0.15) & (torch.abs(_wrap_angle_rad(phi_r - self.r_rel_phi)) >= math.radians(25.0))
        l_valid_rg = l_recontact & (self.l_air_time >= 0.15) & (torch.abs(_wrap_angle_rad(phi_l - self.l_rel_phi)) >= math.radians(25.0))
        rg_count_step = r_valid_rg.float() + l_valid_rg.float()
        self.ep_regrips += rg_count_step

        rg_productive = (rg_count_step > 0.0) & ((turn_deg - self.last_regrip_turn_deg) >= 40.0) & (b_deg < 88.5) & upright_ok & (~jammed) & (f_hh_max <= 2.0)
        self.last_regrip_turn_deg = torch.where(rg_productive, turn_deg, self.last_regrip_turn_deg)
        r_regrip_bonus = 2.8 * rg_productive.float()
        r_regrip_slam = -0.35 * (
            r_recontact.float() * torch.clamp(v_r_palm - 0.35, min=0.0, max=2.0)
            + l_recontact.float() * torch.clamp(v_l_palm - 0.35, min=0.0, max=2.0)
        )

        self.r_air_time = torch.where(r_on_rim, torch.zeros_like(self.r_air_time), self.r_air_time + dt_ctrl)
        self.l_air_time = torch.where(l_on_rim, torch.zeros_like(self.l_air_time), self.l_air_time + dt_ctrl)
        self.r_in_contact.copy_(r_on_rim)
        self.l_in_contact.copy_(l_on_rim)

        # 6. Bounded spoke, back-plane (+80 mm), gearbox (+95 mm) & hand-to-hand penalties (strictly preserving V(stand) > V(fall)!)
        r_jam = -2.0 * jammed.float() - 3.5 * spoke_jam.float() - 4.5 * real_gear_jam.float()
        if self.cfg.contact_safety_v22:
            r_hh_col = self.strict_w * (-4.5 * (f_hh_max > 2.0).float() - 0.06 * torch.clamp(f_hh_max, 0.0, 80.0))
        else:
            r_hh_col = self.strict_w * (-2.0 * (f_hh_max > 2.0).float() - 0.03 * torch.clamp(f_hh_max, 0.0, 50.0))

        # 7. 2.0x-compatible hand contact force cap (< 130 N/hand allows 110 N 2.0x grip while suppressing >400 N slaps!)
        r_force_cap = -self.strict_w * torch.clamp(
            0.010 * (torch.clamp(f_r_mag - 130.0, min=0.0) + torch.clamp(f_l_mag - 130.0, min=0.0)),
            max=1.5,
        )
        df_hand = torch.abs(f_r_mag - self.prev_f_r) + torch.abs(f_l_mag - self.prev_f_l)
        jerk_c = 0.0045 if self.cfg.contact_safety_v22 else 0.0025
        jerk_cap = 0.80 if self.cfg.contact_safety_v22 else 0.50
        r_force_smooth = -self.strict_w * torch.clamp(jerk_c * df_hand, max=jerk_cap)
        self.prev_f_r.copy_(f_r_mag)
        self.prev_f_l.copy_(f_l_mag)

        # 8. Tucked-elbow & straight-wrist posture shaping (bounded so posture shaping never induces survival bail-out)
        z_r_elb = self.robot.data.body_pos_w[:, self.r_elbow_idx, 2]
        z_l_elb = self.robot.data.body_pos_w[:, self.l_elbow_idx, 2]
        z_r_sh = self.robot.data.body_pos_w[:, self.r_sh_idx, 2]
        z_l_sh = self.robot.data.body_pos_w[:, self.l_sh_idx, 2]
        elb_high = torch.clamp(z_r_elb - (z_r_sh - 0.02), min=0.0) + torch.clamp(z_l_elb - (z_l_sh - 0.02), min=0.0)
        q_sh_roll_exc = (
            torch.clamp(torch.abs(self.robot.data.joint_pos[:, self.r_sh_roll_id]) - 0.65, min=0.0)
            + torch.clamp(torch.abs(self.robot.data.joint_pos[:, self.l_sh_roll_id]) - 0.65, min=0.0)
        )
        q_wrist_py = self.robot.data.joint_pos[:, self.wrist_py4_ids_t]
        r_elbow_wrist_pose = torch.clamp(
            self.strict_w * (-4.5 * elb_high - 0.9 * q_sh_roll_exc - 0.25 * torch.sum(q_wrist_py ** 2, dim=-1)),
            min=-1.2,
        )

        tau_all = self.robot.data.applied_torque
        tau_arm_main = torch.abs(tau_all[:, self.arm_main10_ids])
        tau_wrist_py = torch.abs(tau_all[:, self.wrist_py4_ids])
        tau_arm14 = torch.abs(tau_all[:, self.arm14_ids])
        r_arm_soft = self.cfg.arm_torque_penalty_weight * torch.sum((torch.clamp(tau_arm_main - 11.0, min=0.0) / 14.0) ** 2, dim=-1)
        r_wrist = self.cfg.wrist_protect_weight * torch.sum((torch.clamp(tau_wrist_py - 2.5, min=0.0) / 2.5) ** 2, dim=-1)
        if self.cfg.contact_safety_v22:
            tau_waist_rp = torch.abs(tau_all[:, self.waist_rp2_ids])
            tau_ank = torch.abs(tau_all[:, self.ankle4_ids])
            r_waist_ank_sat = (
                -0.32 * torch.sum((torch.clamp(tau_waist_rp - 25.5, min=0.0) / 9.5) ** 2, dim=-1)
                - 0.18 * torch.sum((torch.clamp(tau_ank - 27.5, min=0.0) / 7.5) ** 2, dim=-1)
            )
        else:
            r_waist_ank_sat = 0.0

        # 9. Torso-to-wheel standoff (29.5-45 cm in front of wheel, bounded)
        wc = self.scene.env_origins + self.wheel_ctr_rel.unsqueeze(0)
        torso_w = self.robot.data.body_pos_w[:, self.torso_idx, :3]
        standoff_y = wc[:, 1] - torso_w[:, 1]
        standoff_err = torch.clamp(0.295 - standoff_y, min=0.0) * 3.0 + torch.clamp(standoff_y - 0.45, min=0.0)
        center_x_err = torch.clamp(torch.abs(torso_w[:, 0] - wc[:, 0]) - 0.09, min=0.0)
        foot_dist_x = torch.abs(self.robot.data.body_pos_w[:, self.l_foot_idx, 0] - self.robot.data.body_pos_w[:, self.r_foot_idx, 0])
        split_err = torch.clamp(foot_dist_x - 0.42, min=0.0)
        r_standoff = torch.clamp(self.strict_w * (-10.0 * standoff_err - 4.0 * center_x_err - 3.0 * split_err), min=-1.6)

        # 10. Obstacle / non-hand body self-collision penalty + head clearance
        q_head = self.robot.data.body_quat_w[:, self.head_idx, :]
        R_head = _quat_to_rotmat_batch(q_head)
        head_tip_w = self.robot.data.body_pos_w[:, self.head_idx, :3] + torch.einsum("nij,j->ni", R_head, self.head_tip_local)
        head_tip_y_rel = head_tip_w[:, 1] - self.scene.env_origins[:, 1]
        r_head_clear = -8.0 * torch.clamp(head_tip_y_rel - (-0.23), min=0.0)
        r_env = -2.5 * (f_env > 1.5).float() - 0.06 * torch.clamp(f_env - 0.5, 0.0, 40.0) + r_head_clear

        # 11. STRONG POST-CLOSE RELEASE & CALM HOLD (ball >= 88.5 deg): open fingers & retract 9 cm!
        at_stop = (b_deg >= 88.5).float()
        r_post_release = at_stop * upright_ok.float() * (
            3.50 * (1.0 - 0.5 * (self.grip_r + self.grip_l))
            + 3.00 * ((f_r_mag < 2.5) & (f_l_mag < 2.5)).float()
            + 2.00 * (torch.exp(-d_r_park / 0.06) + torch.exp(-d_l_park / 0.06))
        ) - at_stop * (
            1.00 * torch.clamp((f_r_mag + f_l_mag) / 25.0, 0.0, 3.0)
            + 1.20 * (self.grip_r + self.grip_l)
            + torch.clamp(2.0 * torch.abs(w_vel_rev), max=3.0)
        )

        # 12. Strictly positive upright survival invariant (+2.40/step vs -350.0 fall -> Fall <<< Stand <<< Turn!)
        r_alive = 2.40 * upright_ok.float()
        r_upright = -6.0 * (grav_b[:, 0] ** 2 + grav_b[:, 1] ** 2)
        h_err = torch.clamp(0.69 - pz, min=0.0) + torch.clamp(pz - 0.80, min=0.0)
        r_height = -5.0 * (h_err ** 2)
        r_fc = (torch.linalg.norm(net_f[:, self.r_foot_c, :], dim=-1).sum(dim=-1) > 5.0).float()
        l_fc = (torch.linalg.norm(net_f[:, self.l_foot_c, :], dim=-1).sum(dim=-1) > 5.0).float()
        v_rf = torch.linalg.norm(self.robot.data.body_lin_vel_w[:, self.r_foot_idx, :2], dim=-1)
        v_lf = torch.linalg.norm(self.robot.data.body_lin_vel_w[:, self.l_foot_idx, :2], dim=-1)
        r_slip = -0.50 * (r_fc * (v_rf ** 2) + l_fc * (v_lf ** 2))

        power = torch.sum(torch.abs(tau_all[:, self.body29_ids_t] * self.robot.data.joint_vel[:, self.body29_ids_t]), dim=-1)
        r_power = -torch.clamp(0.00008 * power, max=0.6)
        r_smooth = -0.015 * torch.sum((self.raw_actions - self.prev_actions) ** 2, dim=-1)
        q_body = self.robot.data.joint_pos[:, self.body29_ids_t]
        lim_viol = torch.clamp(self.q_low + 0.05 - q_body, min=0.0) + torch.clamp(q_body - (self.q_high - 0.05), min=0.0)
        r_lim = -0.50 * torch.sum(lim_viol, dim=-1)
        r_fall = -350.0 * fallen.float()

        # Telemetry accumulation (record hand rim force ONLY while upright/unfallen so ground impacts on falls don't skew rim force!)
        arm_peak_step = tau_arm_main.max(dim=-1).values
        wrist_peak_step = tau_wrist_py.max(dim=-1).values
        self.ep_arm_peak_max = torch.maximum(self.ep_arm_peak_max, arm_peak_step)
        self.ep_arm_mean_sum += tau_arm14.mean(dim=-1)
        self.ep_arm_sat_steps += (arm_peak_step >= 23.75).float()
        self.ep_wrist_sat_steps += (wrist_peak_step >= 4.75).float()
        hand_f_step = torch.where(~fallen, torch.maximum(f_r_mag, f_l_mag), torch.zeros_like(f_r_mag))
        self.ep_max_hand_f = torch.maximum(self.ep_max_hand_f, hand_f_step)
        self.ep_steps_active += 1.0

        total = (
            r_prog + r_cadence + r_relay + r_prox + r_comfort + r_hand_sep + r_hh_col
            + r_regrip_bonus + r_regrip_slam + r_jam
            + r_force_cap + r_force_smooth + r_elbow_wrist_pose + r_arm_soft + r_wrist + r_waist_ank_sat
            + r_standoff + r_env + r_post_release
            + r_alive + r_upright + r_height + r_slip + r_power + r_smooth + r_lim + r_fall
        )
        return torch.clamp(torch.nan_to_num(total, nan=-350.0, posinf=85.0, neginf=-400.0), -400.0, 85.0)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        pos_w = self.robot.data.root_pos_w
        pz = pos_w[:, 2]
        tilt_cos = (-self.robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)
        xy_dist = torch.linalg.norm(pos_w[:, :2] - self.scene.env_origins[:, :2], dim=-1)
        exploded = (~torch.isfinite(pz)) | (~torch.isfinite(xy_dist)) | (pz > 1.8) | (xy_dist > 2.2)
        fallen = (pz < 0.45) | (tilt_cos < math.cos(math.radians(42.0))) | exploded
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return fallen, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)

        valid = self.ep_steps_active[env_ids] > 5.0
        if valid.any():
            v_ids = env_ids[valid]
            w_end_deg = self.valve.data.joint_pos[v_ids, self.w_dof] * (180.0 / math.pi)
            turns_end = (w_end_deg - self.start_wheel_deg[v_ids]) / 360.0
            b_end_deg = self.valve.data.joint_pos[v_ids, self.b_dof] * (180.0 / math.pi)
            pz = self.robot.data.root_pos_w[v_ids, 2]
            tilt_cos = (-self.robot.data.projected_gravity_b[v_ids, 2]).clamp(-1.0, 1.0)
            fell = (pz < 0.45) | (tilt_cos < math.cos(math.radians(42.0)))
            col = self.ep_max_env_f[v_ids] > 1.0
            hh_col = self.ep_max_hh_f[v_ids] > 2.0
            jam_ep = self.ep_jam_steps[v_ids] > 0.0
            steps = self.ep_steps_active[v_ids]
            arm_m = self.ep_arm_mean_sum[v_ids] / steps
            wsat_pct = (self.ep_wrist_sat_steps[v_ids] / steps) * 100.0
            hh_mm = self.ep_min_hh_dist[v_ids] * 1000.0
            for t_val, rg, jm, f, c, hhc, am, ap, ws, hf, hm, bd in zip(
                turns_end.tolist(), self.ep_regrips[v_ids].tolist(), jam_ep.float().tolist(),
                fell.float().tolist(), col.float().tolist(), hh_col.float().tolist(), arm_m.tolist(),
                self.ep_arm_peak_max[v_ids].tolist(), wsat_pct.tolist(),
                self.ep_max_hand_f[v_ids].tolist(), hh_mm.tolist(), b_end_deg.tolist(),
            ):
                self.recent_turns.append(t_val)
                self.recent_regrips.append(rg)
                self.recent_jam_ep.append(jm)
                self.recent_falls.append(f)
                self.recent_env_cols.append(c)
                self.recent_hh_cols.append(hhc)
                self.recent_arm_mean.append(am)
                self.recent_arm_peak.append(ap)
                self.recent_wrist_sat.append(ws)
                self.recent_peak_hf.append(hf)
                self.recent_min_hh_mm.append(hm)
                self.recent_ball_deg.append(bd)

        super()._reset_idx(env_ids)
        n = env_ids.numel()

        if self.cfg.fixed_pose_idx is not None:
            pick = torch.full((n,), int(self.cfg.fixed_pose_idx) % self.bank_count, dtype=torch.long, device=self.device)
        elif self.cfg.sequential_poses:
            pick = (env_ids % self.bank_count).long()
        else:
            pick = torch.randint(0, self.bank_count, (n,), device=self.device)

        root_state = self.robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] = self.scene.env_origins[env_ids] + self.bank_root_rel[pick]
        root_state[:, 3:7] = self.bank_root_quat[pick]
        if self.cfg.eval_ood_xy_m > 0.0:
            root_state[:, 0] += torch.empty((n,), device=self.device).uniform_(-self.cfg.eval_ood_xy_m, self.cfg.eval_ood_xy_m)
            root_state[:, 1] += torch.empty((n,), device=self.device).uniform_(-self.cfg.eval_ood_xy_m, self.cfg.eval_ood_xy_m)
        if self.cfg.eval_ood_yaw_deg > 0.0:
            dyaw = torch.empty((n,), device=self.device).uniform_(-math.radians(self.cfg.eval_ood_yaw_deg), math.radians(self.cfg.eval_ood_yaw_deg))
            root_state[:, 3:7] = _quat_mul_z(root_state[:, 3:7], dyaw)
        root_state[:, 7:] = 0.0
        self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)

        q_init = self.bank_joint_pos[pick].clone()
        q_tgt_init = self.bank_joint_tgt[pick].clone()
        self.q_ref_all[env_ids] = q_tgt_init
        self.robot.write_joint_state_to_sim(q_init, torch.zeros_like(q_init), env_ids=env_ids)

        vq_bank = self.bank_valve_pos[pick].clone()
        w_base = torch.remainder(vq_bank[:, self.w_dof], 2.0 * math.pi / 3.0)
        if self.cfg.eval_full_10_5_turns:
            turn_off = torch.zeros((n,), dtype=torch.float32, device=self.device)
            w_init = w_base + turn_off
        else:
            turn_off = torch.randint(0, 6, (n,), device=self.device, dtype=torch.float32) * (2.0 * math.pi)
            w_init = w_base + turn_off
            # 15% near-close starts (84.5-88.0 deg ball = 9.85-10.27 turns) across ALL stages so policy masters post-close release!
            if self.near_close_prob > 0.0:
                near_end = torch.rand((n,), device=self.device) < self.near_close_prob
                near_w = torch.empty((n,), device=self.device).uniform_(9.85, 10.25) * (2.0 * math.pi)
                w_init = torch.where(near_end, near_w, w_init)
        vq_init = torch.zeros((n, len(self.valve.joint_names)), device=self.device)
        vq_init[:, self.w_dof] = w_init
        vq_init[:, self.b_dof] = w_init / self.gear_ratio
        self.valve.write_joint_state_to_sim(vq_init, torch.zeros_like(vq_init), env_ids=env_ids)

        if self.cfg.fixed_res_scale is not None:
            sc = torch.full((n,), float(self.cfg.fixed_res_scale), device=self.device)
            eff = torch.full((n,), self.nom_efficiency, device=self.device)
        else:
            if self.cfg.enable_dr:
                sc_hi = torch.empty((n,), device=self.device).uniform_(self.train_scale_lo, self.train_scale_hi)
                if self.mix_nominal_prob > 0.0:
                    sc_nom = torch.empty((n,), device=self.device).uniform_(0.90, 1.10)
                    use_nom = torch.rand((n,), device=self.device) < self.mix_nominal_prob
                    sc = torch.where(use_nom, sc_nom, sc_hi)
                else:
                    sc = sc_hi
                eff = (
                    torch.empty((n,), device=self.device).uniform_(0.23, 0.30)
                    if self.stage_idx >= 2
                    else torch.full((n,), self.nom_efficiency, device=self.device)
                )
            else:
                sc = torch.full((n,), 0.5 * (self.train_scale_lo + self.train_scale_hi), device=self.device)
                eff = torch.full((n,), self.nom_efficiency, device=self.device)
        self.ep_stem_scale[env_ids] = sc
        self.ep_efficiency[env_ids] = eff
        self.res_model.reset(env_ids=env_ids, stem_scale=sc, efficiency=eff)
        self._last_active_lim[env_ids] = -1.0

        if self.cfg.enable_dr and self.cfg.fixed_res_scale is None:
            strength = torch.empty((n, 1), device=self.device).uniform_(0.90, 1.00)
            self.robot.write_joint_effort_limit_to_sim(self.official_effort_limits[env_ids] * strength, env_ids=env_ids)
            self.action_delay_mask[env_ids] = (torch.rand((n, 1), device=self.device) < 0.5).float()
            self.push_timer[env_ids] = torch.empty((n,), device=self.device).uniform_(3.5, 5.5)
        else:
            self.robot.write_joint_effort_limit_to_sim(self.official_effort_limits[env_ids], env_ids=env_ids)
            self.action_delay_mask[env_ids] = 0.0
        self.push_rem[env_ids] = 0.0

        w_init_deg = w_init * (180.0 / math.pi)
        self.start_wheel_deg[env_ids] = w_init_deg
        self.prev_wheel_deg[env_ids] = w_init_deg
        self.ep_max_turn_deg[env_ids] = 0.0
        self.ep_last_turn_milestone[env_ids] = 0
        self.actions[env_ids] = 0.0
        self.raw_actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.delayed_actions[env_ids] = 0.0
        self.grip_r[env_ids] = 0.76
        self.grip_l[env_ids] = 0.76
        self.prev_f_r[env_ids] = 0.0
        self.prev_f_l[env_ids] = 0.0
        self.r_in_contact[env_ids] = True
        self.l_in_contact[env_ids] = True
        # Randomize starting active hand (0 or 1) during training for symmetric L/R strength!
        if self.cfg.fixed_res_scale is None:
            self.active_hand[env_ids] = torch.randint(0, 2, (n,), dtype=torch.long, device=self.device)
        else:
            self.active_hand[env_ids] = 0
        self.phase_timer[env_ids] = 0.0
        self.phase_start_turn_deg[env_ids] = 0.0
        self.r_air_time[env_ids] = 0.0
        self.l_air_time[env_ids] = 0.0
        self.r_rel_phi[env_ids] = math.radians(60.0)
        self.l_rel_phi[env_ids] = math.radians(-60.0)
        self.last_regrip_turn_deg[env_ids] = -90.0
        self.ep_regrips[env_ids] = 0.0
        self.ep_jam_steps[env_ids] = 0.0
        self.ep_arm_peak_max[env_ids] = 0.0
        self.ep_arm_mean_sum[env_ids] = 0.0
        self.ep_arm_sat_steps[env_ids] = 0.0
        self.ep_wrist_sat_steps[env_ids] = 0.0
        self.ep_max_env_f[env_ids] = 0.0
        self.ep_max_hh_f[env_ids] = 0.0
        self.ep_max_hand_f[env_ids] = 0.0
        self.ep_min_hh_dist[env_ids] = 1.0
        self.ep_steps_active[env_ids] = 0.0

        def _avg(dq: deque[float]) -> float:
            return sum(dq) / max(1, len(dq))

        self.extras["log"] = {
            "curriculum/stage_idx": float(self.stage_idx),
            "curriculum/res_scale": 0.5 * (self.train_scale_lo + self.train_scale_hi),
            "curriculum/comfort_w": float(self.comfort_zone_w),
            "metrics/mean_turns": _avg(self.recent_turns),
            "metrics/mean_regrips": _avg(self.recent_regrips),
            "metrics/jam_rate": _avg(self.recent_jam_ep),
            "metrics/fall_rate": _avg(self.recent_falls),
            "metrics/env_col_rate": _avg(self.recent_env_cols),
            "metrics/hh_col_rate": _avg(self.recent_hh_cols),
            "metrics/mean_arm_Nm": _avg(self.recent_arm_mean),
            "metrics/mean_arm_peak_Nm": _avg(self.recent_arm_peak),
            "metrics/mean_wrist_sat_pct": _avg(self.recent_wrist_sat),
            "metrics/mean_peak_hf_N": _avg(self.recent_peak_hf),
            "metrics/min_hh_mm": _avg(self.recent_min_hh_mm),
            "metrics/mean_ball_deg": _avg(self.recent_ball_deg),
        }
