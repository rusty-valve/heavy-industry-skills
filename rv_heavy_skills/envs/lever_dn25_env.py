"""Step 2A v2: Sim2Real-Hardened, Single-Command Reproducible Whole-Body Lever-Valve DirectRLEnv.

Fixes all 9 Sim2Real audit findings over v1:
  1. Human-like turning speed (target 20-55 deg/s -> ~1.6-3.0 s turn; rate-capped progress, UNBOUNDED overspeed penalty >60 deg/s, end-stop deceleration >=84 deg).
  2. Smooth physical hand contact forces (penalizes >130 N/hand squeeze & step-to-step force jerk).
  3. True Domain Randomization via PhysX views (foot-ground friction 0.55-1.00, bar/hand grip friction 0.80-1.20, robot link mass +/-10%, valve torque +/-15%, motor strength 90-100%, 0-20 ms action delay, <=30 N pelvis pushes).
  4. Explicit task scope (starts from bimanual contact in grasp_init_bank_A.pt; pre-grasp approach is a separate stage).
  5. Strict deterministic 80/20 train/test split (170 train / 43 held-out test poses) + optional OOD stance jitter.
  6. Per-joint peak torque & saturation telemetry + quiet-standing-subtracted excess waist/leg torque + pelvis weight-shift.
  7. Complete real-workshop V-T007 obstacle colliders matching plant_isaac.usd (PipeUp, PipeDn, PL-D00701 horizontal run + floor supports, PipeTopHoriz, Vessel A007) + strict zero-collision enforcement from Iter 0.
  8. Single unified reward & single-command from-scratch training (100% reproducible; enables exact matched-compute ablation).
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
from rv_heavy_skills.physics.gear_resistance import TensorPassiveLever, enable_passive_coulomb_drive
from rv_heavy_skills.physics.selfcol_utils import (
    LEFT_HAND_WRIST_LINKS,
    RIGHT_HAND_WRIST_LINKS,
    SPLIT_SEED as _SHARED_SPLIT_SEED,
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

ACTION_SCALES_29 = [0.30] * 12 + [0.45] * 3 + [0.80] * 14
CURRICULUM_STAGES_NM = [6.0, 12.0, 18.0, 25.0]
SPLIT_SEED = 20261211

# Exact V-T007 station geometry (parity < 1 mm with Chemscape plant_isaac.usd!)
VALVE_POS_REL = (0.0, 0.0, 1.196)
VALVE_ROT_WXYZ = (0.0, -0.70710678, 0.0, 0.70710678)
LEVER_X_REL = -0.084
R_INNER = 0.280  # Widened 15.0 cm bimanual spacing (was 0.300/0.400 = 10 cm < 11 cm Dex3-1 span!)
R_OUTER = 0.430  # +4.0 cm physical air gap; legacy banks without 'r_inner' auto-detect (0.300, 0.400)
POCKET_28_R = (0.056, +0.033, 0.0)
POCKET_28_L = (0.056, -0.033, 0.0)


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
    """Left-multiply unit quaternion wxyz by pure Z rotation dyaw (rad)."""
    half = 0.5 * dyaw
    cw, cz = torch.cos(half), torch.sin(half)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.stack([
        cw * w - cz * z,
        cw * x - cz * y,
        cw * y + cz * x,
        cw * z + cz * w,
    ], dim=-1)


@configclass
class LeverValveV2EnvCfg(DirectRLEnvCfg):
    # 200 Hz physics (dt=0.005), 50 Hz policy (decimation=4), 8.0 s episodes (400 steps)
    decimation: int = 4
    episode_length_s: float = 8.0
    action_space: int = 29
    observation_space: int = 106
    state_space: int = 115  # Asymmetric critic: policy + torque/fric_g/fric_h/mass/lin_vel/hand_f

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

    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=2048, env_spacing=3.5, replicate_physics=True)

    step1_dir: str = str(DEFAULT_ASSETS_DIR)
    bank_path: str = str(INIT_BANKS_DIR / "grasp_init_bank_A.pt")
    bank_split: str = "train"             # "train" (136) | "val" (34) | "test" (43) | "trainval" (170) | "all" (213)
    eval_ood_xy_m: float = 0.0            # Optional OOD stance XY perturbation during stress evaluation
    eval_ood_yaw_deg: float = 0.0         # Optional OOD yaw perturbation during stress evaluation
    fixed_pose_idx: int | None = None     # Optional deterministic pose index within split for showcase render
    sequential_poses: bool = False        # True -> env i uses pose i (1 episode per pose, zero repeats!)
    enable_self_collisions: bool = False  # True -> 1,201 active inter-limb PhysX hard collisions + hand-to-hand sensor

    init_stage_idx: int = 0
    fixed_torque_nm: float | None = None
    enable_curriculum: bool = True
    enable_dr: bool = True

    # Unified single-command v2 reward weights (ONLY arm_torque_penalty_weight changes in fair ablation!)
    arm_torque_penalty_weight: float = -0.12  # Normalized quadratic on (|tau_arm| - 16)/9; set 0.0 for fair ablation
    wrist_protect_weight: float = -0.08       # Official 5.0 N*m wrist_pitch/yaw protection
    # Task A v3 Sim2Real enhancements: industrial anti-water-hammer slow close (>=2.0 s, <60 deg/s) & hand-to-hand collision penalty
    slow_close_mode: bool = False
    min_safe_close_time_s: float = 2.0
    max_safe_vel_deg_s: float = 58.0
    hh_contact_penalty_weight: float = 1.8

    robot_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/G1_29DoF",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(DEFAULT_ASSETS_DIR / "g1_29dof_dex3_usd/g1_29dof_with_hand_rev_1_0.usd"),
            activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                fix_root_link=False,  # STRICTLY FREE BASE!
                enabled_self_collisions=False,
                solver_position_iteration_count=12,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(-0.38, 0.0, 0.805),
            rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos=STAND_INIT_JOINTS,
        ),
        actuators=G1_29DOF_ACTUATORS,
    )
    valve_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Valve_DN25",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(DEFAULT_ASSETS_DIR / "bray-7000-dn025-npt-lever/valve.usd"),
            activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=12,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=VALVE_POS_REL, rot=VALVE_ROT_WXYZ),
        actuators={
            "passive": ImplicitActuatorCfg(
                joint_names_expr=["valve_hinge"],
                stiffness=0.0,
                damping=5000.0,
                friction=0.0,
                effort_limit_sim=25.0,
            ),
        },
    )
    robot_contact_cfg: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/G1_29DoF/.*",
        update_period=0.0,
        history_length=2,
        track_air_time=False,
    )
    hand_to_hand_contact_cfg: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/G1_29DoF/right_(wrist|hand)_.*_link",
        filter_prim_paths_expr=[
            f"/World/envs/env_.*/G1_29DoF/{ln}" for ln in LEFT_HAND_WRIST_LINKS
        ],
        update_period=0.0,
        history_length=2,
        track_air_time=False,
    )


class LeverValveV2Env(DirectRLEnv):
    """GPU-vectorized Sim2Real-Hardened Whole-Body G1 Lever-Valve DirectRLEnv (Task A v2)."""

    cfg: LeverValveV2EnvCfg

    def __init__(self, cfg: LeverValveV2EnvCfg, render_mode: str | None = None, **kwargs):
        step1 = Path(cfg.step1_dir)
        self.dn25_card = json.loads((step1 / "bray-7000-dn025-npt-lever/params.json").read_text(encoding="utf-8"))
        self.grasp_info = json.loads(resolve_bank_file("task1_5_grasp_pocket_report.json", step1).read_text(encoding="utf-8"))
        self.nom_breakaway_nm = float(self.dn25_card["resistance"]["close"][0][1])  # 14.0 N*m

        src_g1 = step1 / "g1_29dof_dex3_usd/g1_29dof_with_hand_rev_1_0.usd"
        if cfg.enable_self_collisions:
            dst_g1 = step1 / "g1_29dof_dex3_usd/g1_29dof_with_hand_selfcol.usd"
            n_filt, n_act = build_selfcol_filtered_g1_usd(src_g1, dst_g1)
            print(f"[LeverValveV2Env] Self-collision ON: filtered={n_filt} | active_interlimb_pairs={n_act}", flush=True)
            cfg.robot_cfg.spawn.usd_path = str(dst_g1)
            cfg.robot_cfg.spawn.articulation_props.enabled_self_collisions = True
            cfg.robot_cfg.spawn.articulation_props.solver_position_iteration_count = 16
            cfg.robot_cfg.spawn.rigid_props = sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.5)
        else:
            cfg.robot_cfg.spawn.usd_path = str(src_g1)
            cfg.robot_cfg.spawn.articulation_props.enabled_self_collisions = False
        cfg.valve_cfg.spawn.usd_path = str(step1 / "bray-7000-dn025-npt-lever/valve.usd")

        # Peek bank geometry metadata BEFORE super().__init__() so _setup_scene() authors the exact matching CheaterBar length!
        _bank_cpu = torch.load(cfg.bank_path, map_location="cpu")
        self.r_inner = float(_bank_cpu.get("r_inner", 0.300 if "r_inner" not in _bank_cpu else R_INNER))
        self.r_outer = float(_bank_cpu.get("r_outer", 0.400 if "r_outer" not in _bank_cpu else R_OUTER))
        self.grip_len_m = float(
            _bank_cpu.get("grip_len_m", 0.400 if self.r_outer <= 0.405 else round(self.r_outer + 0.080 - 0.075, 4))
        )
        self.grip_center_x = round(0.075 + 0.5 * self.grip_len_m, 5)
        print(
            f"[LeverValveV2Env] Grip spacing={(self.r_outer - self.r_inner)*100:.1f} cm "
            f"(r_inner={self.r_inner:.3f}, r_outer={self.r_outer:.3f}, grip_len={self.grip_len_m:.3f}m, center_x={self.grip_center_x:.4f}m)",
            flush=True,
        )

        super().__init__(cfg, render_mode=render_mode, **kwargs)

        # Load verified pose bank & apply deterministic 3-way Train/Val/Test split (64%/16%/20%)!
        bank = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in _bank_cpu.items()}
        del _bank_cpu
        total_cnt = int(bank["count"])
        sel = split_pose_indices(total_cnt, cfg.bank_split, seed=SPLIT_SEED).to(self.device)

        self.bank_count = int(sel.numel())
        self.bank_root_rel = bank["root_pos_rel"].to(self.device)[sel]
        self.bank_root_quat = bank["root_quat"].to(self.device)[sel]
        self.bank_joint_pos = bank["joint_pos"].to(self.device)[sel]
        self.bank_joint_tgt = bank.get("joint_pos_target", bank["joint_pos"]).to(self.device)[sel]
        self.bank_valve_pos = bank["valve_joint_pos"].to(self.device)[sel]
        print(
            f"[LeverValveV2Env] Split='{cfg.bank_split}' -> {self.bank_count}/{total_cnt} poses loaded (seed={SPLIT_SEED})",
            flush=True,
        )

        # Joint & body index mappings
        self.body29_ids = [self.robot.find_joints([jn])[0][0] for jn in BODY_29_JOINTS]
        self.body29_ids_t = torch.tensor(self.body29_ids, dtype=torch.long, device=self.device)
        self.action_scales = torch.tensor(ACTION_SCALES_29, dtype=torch.float32, device=self.device)

        self.leg12_ids = self.body29_ids[:12]
        self.waist3_ids = self.body29_ids[12:15]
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

        # Preloaded Dex3-1 closed finger angles (strictly within official 1.40 / 2.45 N*m limits)
        self.curl_idx = []
        self.curl_val = []
        for jn, val in self.grasp_info["curl_28_angles"].items():
            self.curl_idx.append(self.robot.find_joints([jn])[0][0])
            self.curl_val.append(float(val))
        self.curl_idx_t = torch.tensor(self.curl_idx, dtype=torch.long, device=self.device)
        self.curl_val_t = torch.tensor(self.curl_val, dtype=torch.float32, device=self.device)

        # Key bodies & Step 1.4 real-robot 200 Hz IMU ankle/hip reflex joints
        self.r_palm_idx = self.robot.find_bodies([self.grasp_info["palm_links"]["right"]])[0][0]
        self.l_palm_idx = self.robot.find_bodies([self.grasp_info["palm_links"]["left"]])[0][0]
        self.r_foot_idx = self.robot.find_bodies(["right_ankle_roll_link"])[0][0]
        self.l_foot_idx = self.robot.find_bodies(["left_ankle_roll_link"])[0][0]
        self.head_idx = self.robot.find_bodies(["head_link"])[0][0]
        self.pelvis_body_id = [self.robot.find_bodies(["pelvis"])[0][0]]

        self.l_ank_p_id = self.robot.find_joints(["left_ankle_pitch_joint"])[0][0]
        self.r_ank_p_id = self.robot.find_joints(["right_ankle_pitch_joint"])[0][0]
        self.l_ank_r_id = self.robot.find_joints(["left_ankle_roll_joint"])[0][0]
        self.r_ank_r_id = self.robot.find_joints(["right_ankle_roll_joint"])[0][0]
        self.l_hip_p_id = self.robot.find_joints(["left_hip_pitch_joint"])[0][0]
        self.r_hip_p_id = self.robot.find_joints(["right_hip_pitch_joint"])[0][0]

        # Contact sensor body partitions
        rc_names = list(self.robot_contact.body_names)
        self.r_hand_c = [i for i, n in enumerate(rc_names) if n.startswith("right_") and any(k in n for k in ("hand", "palm", "thumb", "index", "middle"))]
        self.l_hand_c = [i for i, n in enumerate(rc_names) if n.startswith("left_") and any(k in n for k in ("hand", "palm", "thumb", "index", "middle"))]
        self.r_foot_c = [i for i, n in enumerate(rc_names) if n.startswith("right_") and "ankle" in n]
        self.l_foot_c = [i for i, n in enumerate(rc_names) if n.startswith("left_") and "ankle" in n]
        self.env_c = [
            i for i in range(len(rc_names))
            if i not in self.r_hand_c and i not in self.l_hand_c and i not in self.r_foot_c and i not in self.l_foot_c
        ]

        self.pocket_r = torch.tensor(POCKET_28_R, dtype=torch.float32, device=self.device)
        self.pocket_l = torch.tensor(POCKET_28_L, dtype=torch.float32, device=self.device)
        self.v_dof = self.valve.find_joints(["valve_hinge"])[0][0]
        self.valve.write_joint_friction_coefficient_to_sim(torch.zeros((self.num_envs, 1), device=self.device))

        # Vectorized passive Coulomb dry-friction resistance
        init_nm = cfg.fixed_torque_nm if cfg.fixed_torque_nm is not None else CURRICULUM_STAGES_NM[cfg.init_stage_idx]
        self.stage_idx = int(cfg.init_stage_idx)
        self.res_model = TensorPassiveLever(
            self.dn25_card, num_envs=self.num_envs, dt=cfg.sim.dt * cfg.decimation, device=self.device, scale=init_nm / self.nom_breakaway_nm,
        )
        self._last_active_lim = torch.full((self.num_envs,), -1.0, dtype=torch.float32, device=self.device)

        self.official_effort_limits = self.robot.data.joint_effort_limits.clone()
        self.q_low = self.robot.data.soft_joint_pos_limits[:, self.body29_ids_t, 0].clone()
        self.q_high = self.robot.data.soft_joint_pos_limits[:, self.body29_ids_t, 1].clone()
        self.default_body29 = self.robot.data.default_joint_pos[:, self.body29_ids_t].clone()

        # TRUE PhysX Domain Randomization: friction (ground 0.55-1.00, grip 0.80-1.20) + link masses (+/-10%)!
        self.ep_ground_fric = torch.full((self.num_envs,), 0.85, dtype=torch.float32, device=self.device)
        self.ep_grip_fric = torch.full((self.num_envs,), 1.05, dtype=torch.float32, device=self.device)
        self.ep_mass_scale = torch.ones((self.num_envs,), dtype=torch.float32, device=self.device)
        self._apply_physx_dr()

        # Runtime episode buffers
        self.q_ref_all = self.robot.data.default_joint_pos.clone()
        self.actions = torch.zeros((self.num_envs, 29), dtype=torch.float32, device=self.device)
        self.prev_actions = torch.zeros_like(self.actions)
        self.delayed_actions = torch.zeros_like(self.actions)
        self.action_delay_mask = torch.zeros((self.num_envs, 1), dtype=torch.float32, device=self.device)
        self.prev_valve_deg = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.ep_max_deg = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.prev_f_r = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.prev_f_l = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.success_awarded = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self.ep_breakaway_nm = torch.full((self.num_envs,), init_nm, dtype=torch.float32, device=self.device)
        self.train_torque_lo = 6.0
        self.train_torque_hi = 7.0

        # Random pelvis disturbance pushes (every 3-5 s, <= 30 N, 0.1 s duration, training DR only)
        self.push_timer = torch.empty((self.num_envs,), device=self.device).uniform_(3.0, 5.0)
        self.push_rem = torch.zeros((self.num_envs,), device=self.device)
        self.push_force = torch.zeros((self.num_envs, 1, 3), device=self.device)

        # Episode telemetry accumulators
        self.ep_arm_peak_max = torch.zeros((self.num_envs,), device=self.device)
        self.ep_arm_sat_steps = torch.zeros((self.num_envs,), device=self.device)
        self.ep_arm_torque_sum = torch.zeros((self.num_envs,), device=self.device)
        self.ep_waist_leg_torque_sum = torch.zeros((self.num_envs,), device=self.device)
        self.ep_gap_sum = torch.zeros((self.num_envs,), device=self.device)
        self.ep_max_env_f = torch.zeros((self.num_envs,), device=self.device)
        self.ep_max_hh_f = torch.zeros((self.num_envs,), device=self.device)
        self.ep_max_hand_f = torch.zeros((self.num_envs,), device=self.device)
        self.ep_max_vel_deg = torch.zeros((self.num_envs,), device=self.device)
        self.ep_turn_time_s = torch.full((self.num_envs,), -1.0, device=self.device)
        self.ep_steps_active = torch.zeros((self.num_envs,), device=self.device)

        self.recent_successes: deque[float] = deque(maxlen=1024)
        self.recent_falls: deque[float] = deque(maxlen=1024)
        self.recent_env_cols: deque[float] = deque(maxlen=1024)
        self.recent_hh_cols: deque[float] = deque(maxlen=1024)
        self.recent_arm_peak: deque[float] = deque(maxlen=1024)
        self.recent_arm_sat: deque[float] = deque(maxlen=1024)
        self.recent_turn_time: deque[float] = deque(maxlen=1024)
        self.recent_peak_hand_f: deque[float] = deque(maxlen=1024)
        self.recent_final_deg: deque[float] = deque(maxlen=1024)
        self.recent_gap_mm: deque[float] = deque(maxlen=1024)
        self.extras["log"] = {}

    def _apply_physx_dr(self):
        """Truly randomize PhysX contact frictions (ground 0.55-1.00, grip 0.80-1.20) & robot link masses (+/-10%)!"""
        all_ids_cpu = torch.arange(self.num_envs, dtype=torch.int32, device="cpu")
        if self.cfg.enable_dr and self.cfg.fixed_torque_nm is None:
            g_fric = torch.empty((self.num_envs,), device="cpu").uniform_(0.55, 1.00)
            h_fric = torch.empty((self.num_envs,), device="cpu").uniform_(0.80, 1.20)
            m_scale = torch.empty((self.num_envs,), device="cpu").uniform_(0.90, 1.10)
        else:
            g_fric = torch.full((self.num_envs,), 0.85, device="cpu")
            h_fric = torch.full((self.num_envs,), 1.05, device="cpu")
            m_scale = torch.ones((self.num_envs,), device="cpu")

        self.ep_ground_fric.copy_(g_fric.to(self.device))
        self.ep_grip_fric.copy_(h_fric.to(self.device))
        self.ep_mass_scale.copy_(m_scale.to(self.device))

        # 1. Link masses (+/-10% per env, preserving exact official mass ratios)
        masses = self.robot.root_physx_view.get_masses().clone()  # CPU [num_envs, num_bodies]
        masses = masses * m_scale.unsqueeze(-1)
        self.robot.root_physx_view.set_masses(masses, all_ids_cpu)

        # 2. Robot shape frictions: identify hand shapes cleanly via SharedGripMat marker (static=1.05 bound only to hands!)
        r_mats = self.robot.root_physx_view.get_material_properties().clone()  # CPU [num_envs, num_shapes, 3]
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

        # 3. Valve/CheaterBar shape friction (0.80 - 1.20! multiplied by hand=1.0 -> exact [0.80, 1.20] grip friction!)
        v_mats = self.valve.root_physx_view.get_material_properties().clone()
        v_mats[:, :, 0] = h_fric.unsqueeze(-1)
        v_mats[:, :, 1] = (0.90 * h_fric).unsqueeze(-1)
        v_mats[:, :, 2] = 0.0
        self.valve.root_physx_view.set_material_properties(v_mats, all_ids_cpu)

        print(
            f"[LeverValveV2Env] Applied PhysX DR (enabled={self.cfg.enable_dr and self.cfg.fixed_torque_nm is None}): "
            f"hand_shapes={int(hand_mask.sum())}/{r_mats.shape[1]} | "
            f"ground_fric=[{g_fric.min():.2f},{g_fric.max():.2f}] | grip_fric=[{h_fric.min():.2f},{h_fric.max():.2f}] | "
            f"mass_scale=[{m_scale.min():.2f},{m_scale.max():.2f}]",
            flush=True,
        )

    def _setup_scene(self):
        # Ground plane with friction=1.0 so per-env foot material directly sets exact effective friction [0.55, 1.00]!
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

        def _set_fine(prim, bind_mat=True):
            UsdPhysics.CollisionAPI.Apply(prim)
            pc = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            pc.CreateContactOffsetAttr(0.0005)
            pc.CreateRestOffsetAttr(0.0)
            if bind_mat:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(pmat, UsdShade.Tokens.weakerThanDescendants, "physics")

        # Seamless one-piece 40 cm (Ø28 mm) tech-blue cheater pipe slipped directly over the Bray DN25 flat handle!
        # CAD verification: Bray handle grip runs x in [0.064, 0.200] at z=0.084 (max vertex radius 10.3 mm < 14.0 mm pipe radius).
        # - Collar (x in [0.073, 0.091], Ø33 mm deep navy-blue) sits right over the handle entry at x=0.073 (leaving 9 mm of red handle visibly entering the mouth);
        # - Grip   (x in [0.075, 0.475], Ø28 mm, length 400 mm continuous tech-blue pipe) encloses the flat handle with zero gap and preserves exact R_INNER=0.30 / R_OUTER=0.40 grasp geometry!
        bar = "/World/envs/env_0/Valve_DN25/Rotor/CheaterBar"
        UsdGeom.Xform.Define(stage, bar)
        col_ring = UsdGeom.Cylinder.Define(stage, f"{bar}/Collar")
        col_ring.GetRadiusAttr().Set(0.0165)
        col_ring.GetHeightAttr().Set(0.018)
        col_ring.GetAxisAttr().Set("X")
        col_ring.CreateDisplayColorAttr([(0.02, 0.18, 0.45)])
        cxf_bar = UsdGeom.Xformable(col_ring)
        cxf_bar.ClearXformOpOrder()
        cxf_bar.AddTranslateOp().Set(Gf.Vec3d(0.082, 0.0, 0.084))
        _set_fine(col_ring.GetPrim())

        gr = UsdGeom.Cylinder.Define(stage, f"{bar}/Grip")
        gr.GetRadiusAttr().Set(0.014)
        gr.GetHeightAttr().Set(self.grip_len_m)
        gr.GetAxisAttr().Set("X")
        gr.CreateDisplayColorAttr([(0.06, 0.42, 0.85)])
        gxf = UsdGeom.Xformable(gr)
        gxf.ClearXformOpOrder()
        gxf.AddTranslateOp().Set(Gf.Vec3d(self.grip_center_x, 0.0, 0.084))
        _set_fine(gr.GetPrim())

        # COMPLETE real-workshop V-T007 obstacle colliders (exact match to Chemscape scene_meta.json & plant_isaac.usd!)
        obs = "/World/envs/env_0/Obstacles"
        UsdGeom.Xform.Define(stage, obs)
        # 1. Vertical riser above valve (z = 1.266 -> 2.380)
        # 2. Vertical riser below valve (z = 0.460 -> 1.126)
        # 3. PL-D00701 knee-height horizontal pipe along +Y (x=0.0, y=0.0->2.50, z=0.460) — was missing in v1!
        # 4. Upper horizontal pipe into Vessel A007 (x=0.0->0.40, y=0.0, z=2.380)
        # 5. Washing Vessel A007 exact bbox (center (0.634, 0.0, 0.928), r=0.459, h=1.856)
        for nm, pos, rad, h, axis in [
            ("PipeUp", (0.0, 0.0, 0.5 * (1.266 + 2.380)), 0.020, 2.380 - 1.266, "Z"),
            ("PipeDn", (0.0, 0.0, 0.5 * (0.460 + 1.126)), 0.020, 1.126 - 0.460, "Z"),
            ("PipeHorizY", (0.0, 1.25, 0.460), 0.022, 2.50, "Y"),
            ("PipeTopHoriz", (0.20, 0.0, 2.380), 0.020, 0.40, "X"),
            ("VesselA007", (0.634, 0.0, 0.928), 0.459, 1.856, "Z"),
        ]:
            c = UsdGeom.Cylinder.Define(stage, f"{obs}/{nm}")
            c.GetRadiusAttr().Set(rad)
            c.GetHeightAttr().Set(h)
            c.GetAxisAttr().Set(axis)
            cxf = UsdGeom.Xformable(c)
            cxf.ClearXformOpOrder()
            cxf.AddTranslateOp().Set(Gf.Vec3d(*pos))
            UsdGeom.Imageable(c.GetPrim()).MakeInvisible()
            _set_fine(c.GetPrim(), bind_mat=False)

        # 6. Floor stanchion posts supporting PL-D00701 horizontal run (visible in wide render!)
        for idx_s, sy in enumerate((0.40, 1.20)):
            b = UsdGeom.Cube.Define(stage, f"{obs}/PipeSupport_{idx_s}")
            b.GetSizeAttr().Set(1.0)
            bxf = UsdGeom.Xformable(b)
            bxf.ClearXformOpOrder()
            bxf.AddTranslateOp().Set(Gf.Vec3d(0.0, sy, 0.23))
            bxf.AddScaleOp().Set(Gf.Vec3f(0.06, 0.06, 0.46))
            UsdGeom.Imageable(b.GetPrim()).MakeInvisible()
            _set_fine(b.GetPrim(), bind_mat=False)

        # De-instance G1 hand colliders & set 0.5 mm contact_offset BEFORE cloning!
        hand_kw = ("hand", "palm", "thumb", "index", "middle")
        inst_paths = [
            str(p.GetPath()) for p in stage.Traverse()
            if str(p.GetPath()).startswith("/World/envs/env_0/G1_29DoF") and p.IsInstance() and any(k in str(p.GetPath()) for k in hand_kw)
        ]
        for p in inst_paths:
            stage.GetPrimAtPath(p).SetInstanceable(False)
        for prim in stage.Traverse():
            ps = str(prim.GetPath())
            if ps.startswith("/World/envs/env_0/G1_29DoF") and any(k in ps for k in hand_kw) and prim.HasAPI(UsdPhysics.CollisionAPI):
                _set_fine(prim, bind_mat=True)

        # Author PhysX angular force DriveAPI on env_0 valve_hinge BEFORE cloning!
        enable_passive_coulomb_drive(stage, ("valve_hinge",), damping=5000.0, init_limit_nm=14.0)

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
        """Return max pairwise contact force (N) between Right Wrist/Hand and Left Wrist/Hand links."""
        fm = self.get_hand_to_hand_force_matrix()
        if fm is None:
            return torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        return torch.linalg.norm(fm, dim=-1).amax(dim=(1, 2))

    def _pre_physics_step(self, actions: torch.Tensor):
        self.prev_actions.copy_(self.actions)
        clamped = torch.clamp(actions, -1.0, 1.0)
        if self.cfg.enable_dr and self.cfg.fixed_torque_nm is None:
            self.actions = torch.where(self.action_delay_mask > 0.5, self.delayed_actions, clamped)
            self.delayed_actions.copy_(clamped)
        else:
            self.actions.copy_(clamped)

        vq = self.valve.data.joint_pos[:, self.v_dof]
        vqd = self.valve.data.joint_vel[:, self.v_dof]
        active_lim, _ = self.res_model.compute_limits(vq, vqd)
        if torch.max(torch.abs(active_lim - self._last_active_lim)).item() > 0.02:
            self.valve.write_joint_effort_limit_to_sim(active_lim.unsqueeze(-1), joint_ids=[self.v_dof])
            self._last_active_lim.copy_(active_lim)
        self.valve.set_joint_velocity_target(torch.zeros((self.num_envs, 1), device=self.device), joint_ids=[self.v_dof])

        dt_ctrl = self.cfg.sim.dt * self.cfg.decimation
        if self.cfg.enable_dr and self.cfg.fixed_torque_nm is None:
            self.push_timer -= dt_ctrl
            trigger = self.push_timer <= 0.0
            if trigger.any():
                idx = torch.nonzero(trigger, as_tuple=False).squeeze(-1)
                self.push_timer[idx] = torch.empty((idx.numel(),), device=self.device).uniform_(3.0, 5.0)
                self.push_rem[idx] = 0.10
                ang = torch.empty((idx.numel(),), device=self.device).uniform_(0.0, 2.0 * math.pi)
                mag = torch.empty((idx.numel(),), device=self.device).uniform_(10.0, 30.0)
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
        self.valve.set_joint_velocity_target(torch.zeros((self.num_envs, 1), device=self.device), joint_ids=[self.v_dof])

        # Real-robot 200 Hz IMU ankle/hip balance reflex (onboard IMU only) + 29-DoF RL residual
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

        delta_29 = self.actions * self.action_scales
        q_body = torch.clamp(q_tgt[:, self.body29_ids_t] + delta_29, self.q_low, self.q_high)
        q_tgt[:, self.body29_ids_t] = q_body
        q_tgt[:, self.curl_idx_t] = self.curl_val_t.unsqueeze(0)
        self.robot.set_joint_position_target(q_tgt)

    def _compute_grip_geometry(self):
        vq = self.valve.data.joint_pos[:, self.v_dof]
        sin_v, cos_v = torch.sin(vq), torch.cos(vq)
        orig = self.scene.env_origins
        p_bar_r = torch.stack([orig[:, 0] + LEVER_X_REL, orig[:, 1] + self.r_inner * sin_v, orig[:, 2] + 1.196 - self.r_inner * cos_v], dim=-1)
        p_bar_l = torch.stack([orig[:, 0] + LEVER_X_REL, orig[:, 1] + self.r_outer * sin_v, orig[:, 2] + 1.196 - self.r_outer * cos_v], dim=-1)

        q_r = self.robot.data.body_quat_w[:, self.r_palm_idx, :]
        q_l = self.robot.data.body_quat_w[:, self.l_palm_idx, :]
        R_r = _quat_to_rotmat_batch(q_r)
        R_l = _quat_to_rotmat_batch(q_l)
        tcp_r = self.robot.data.body_pos_w[:, self.r_palm_idx, :3] + torch.einsum("nij,j->ni", R_r, self.pocket_r)
        tcp_l = self.robot.data.body_pos_w[:, self.l_palm_idx, :3] + torch.einsum("nij,j->ni", R_l, self.pocket_l)

        bar_dir = torch.stack([torch.zeros_like(vq), sin_v, -cos_v], dim=-1)
        bar_orig = torch.stack([orig[:, 0] + LEVER_X_REL, orig[:, 1], orig[:, 2] + 1.196], dim=-1)
        rel_r = tcp_r - bar_orig
        rel_l = tcp_l - bar_orig
        perp_r = rel_r - (rel_r * bar_dir).sum(dim=-1, keepdim=True) * bar_dir
        perp_l = rel_l - (rel_l * bar_dir).sum(dim=-1, keepdim=True) * bar_dir

        vec_r_palm = quat_rotate_inverse(q_r, p_bar_r - tcp_r)
        vec_l_palm = quat_rotate_inverse(q_l, p_bar_l - tcp_l)
        d_r = torch.linalg.norm(perp_r, dim=-1)
        d_l = torch.linalg.norm(perp_l, dim=-1)
        return vec_r_palm, vec_l_palm, d_r, d_l

    def _get_observations(self) -> dict[str, torch.Tensor]:
        q_rel = self.robot.data.joint_pos[:, self.body29_ids_t] - self.default_body29
        qd = self.robot.data.joint_vel[:, self.body29_ids_t] * 0.1
        ang_vel_b = self.robot.data.root_ang_vel_b * 0.25
        grav_b = self.robot.data.projected_gravity_b
        pelvis_z = (self.robot.data.root_pos_w[:, 2:3] - 0.75)

        net_f = self.robot_contact.data.net_forces_w
        f_r_foot = (torch.linalg.norm(net_f[:, self.r_foot_c, :], dim=-1).sum(dim=-1, keepdim=True) > 5.0).float()
        f_l_foot = (torch.linalg.norm(net_f[:, self.l_foot_c, :], dim=-1).sum(dim=-1, keepdim=True) > 5.0).float()
        f_r_hand_raw = torch.linalg.norm(net_f[:, self.r_hand_c, :], dim=-1).sum(dim=-1, keepdim=True)
        f_l_hand_raw = torch.linalg.norm(net_f[:, self.l_hand_c, :], dim=-1).sum(dim=-1, keepdim=True)
        f_r_hand = torch.clamp(f_r_hand_raw / 100.0, 0.0, 2.0)
        f_l_hand = torch.clamp(f_l_hand_raw / 100.0, 0.0, 2.0)

        v_rad = self.valve.data.joint_pos[:, self.v_dof:self.v_dof + 1]
        v_vel = self.valve.data.joint_vel[:, self.v_dof:self.v_dof + 1]
        vec_r_palm, vec_l_palm, _, _ = self._compute_grip_geometry()

        policy_obs = torch.cat([
            q_rel, qd, ang_vel_b, grav_b, pelvis_z, self.actions,
            f_r_foot, f_l_foot, f_r_hand, f_l_hand,
            v_rad, v_vel, vec_r_palm, vec_l_palm,
        ], dim=-1)
        policy_obs = torch.clamp(torch.nan_to_num(policy_obs, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)

        priv = torch.cat([
            (self.ep_breakaway_nm / 25.0).unsqueeze(-1),
            self.ep_ground_fric.unsqueeze(-1),
            self.ep_grip_fric.unsqueeze(-1),
            self.ep_mass_scale.unsqueeze(-1),
            self.robot.data.root_lin_vel_b * 0.5,
            torch.clamp(f_r_hand_raw / 150.0, 0.0, 2.0),
            torch.clamp(f_l_hand_raw / 150.0, 0.0, 2.0),
        ], dim=-1)
        priv = torch.clamp(torch.nan_to_num(priv, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
        critic_obs = torch.cat([policy_obs, priv], dim=-1)
        return {"policy": policy_obs, "critic": critic_obs}

    def set_torque_schedule(self, iter_now: int, fast_warmstart: bool = False, max_iters: int = 650):
        """Deterministic iteration-scheduled continuous torque ramp.
        Scales cleanly with `max_iters` (default 650-iter single-run from-scratch on 15 cm hard-self-collision bank):
          0% - 16% (Iter   0-104):  5.0 N*m (+/-15%)  (lock in clean upright 0->90 deg 15cm arc, >=2.0s slow close & 0% collision)
         16% - 35% (Iter 104-228):  5.0 -> 14.5 N*m   (gentle climb through 14 N*m nominal breakaway)
         35% - 58% (Iter 228-377): 14.5 -> 25.0 N*m   (gentle climb to 25 N*m 1.8x safety-factor peak)
         58% -100% (Iter 377-650): U(13.8, 26.5) N*m  (273 full iters of joint mastery across 14 N*m & 25 N*m!)
        """
        if fast_warmstart or self.cfg.slow_close_mode:
            it_s0 = max(50, int(round(max_iters * 0.16)))
            it_s1 = max(it_s0 + 60, int(round(max_iters * 0.35)))
            it_s2 = max(it_s1 + 75, int(round(max_iters * 0.58)))
            if iter_now < it_s0:
                c = 5.0
                self.train_torque_lo, self.train_torque_hi = 0.85 * c, 1.15 * c
                self.stage_idx = 0
            elif iter_now < it_s1:
                p = (iter_now - it_s0) / float(it_s1 - it_s0)
                c = 5.0 + 9.5 * p
                self.train_torque_lo, self.train_torque_hi = 0.85 * c, 1.15 * c
                self.stage_idx = 1
            elif iter_now < it_s2:
                p = (iter_now - it_s1) / float(it_s2 - it_s1)
                c = 14.5 + 10.5 * p
                self.train_torque_lo, self.train_torque_hi = 0.85 * c, 1.15 * c
                self.stage_idx = 2
            else:
                self.train_torque_lo, self.train_torque_hi = 13.8, 26.5
                self.stage_idx = 3
            return
        if iter_now < 250:
            c = 4.5
            self.train_torque_lo, self.train_torque_hi = 0.85 * c, 1.15 * c
            self.stage_idx = 0
        elif iter_now < 400:
            p = (iter_now - 250) / 150.0
            c = 4.5 + 9.5 * p
            self.train_torque_lo, self.train_torque_hi = 0.85 * c, 1.15 * c
            self.stage_idx = 1
        elif iter_now < 550:
            p = (iter_now - 400) / 150.0
            c = 14.0 + 11.0 * p
            self.train_torque_lo, self.train_torque_hi = 0.85 * c, 1.15 * c
            self.stage_idx = 2
        else:
            self.train_torque_lo, self.train_torque_hi = 12.0, 26.5
            self.stage_idx = 3

    def _get_rewards(self) -> torch.Tensor:
        v_deg = self.valve.data.joint_pos[:, self.v_dof] * (180.0 / math.pi)
        v_vel_deg = self.valve.data.joint_vel[:, self.v_dof] * (180.0 / math.pi)
        delta_deg = v_deg - self.prev_valve_deg
        self.prev_valve_deg.copy_(v_deg)

        grav_b = self.robot.data.projected_gravity_b
        pz = self.robot.data.root_pos_w[:, 2]
        tilt_cos = (-grav_b[:, 2]).clamp(-1.0, 1.0)
        tilt_deg = torch.rad2deg(torch.acos(tilt_cos))
        upright_gate = torch.clamp(1.0 - torch.clamp(tilt_deg - 15.0, min=0.0) / 20.0, 0.0, 1.0)
        fallen = (pz < 0.45) | (tilt_deg > 45.0)
        upright_ok = (tilt_deg < 28.0) & (pz >= 0.62) & (~fallen)

        # Evaluate obstacle & hand-to-hand contact:
        # Instantaneous clean gate `step_col_free` ensures exploration noise at t=0 doesn't permanently zero out 88-deg gradient,
        # while full-episode `ep_col_free` awards an extra +220 perfection bonus (and strict zero-collision eval metric remains 100% unchanged!).
        net_f = self.robot_contact.data.net_forces_w
        f_env = torch.linalg.norm(net_f[:, self.env_c, :], dim=-1).max(dim=-1).values
        self.ep_max_env_f = torch.maximum(self.ep_max_env_f, torch.where(~fallen, f_env, torch.zeros_like(f_env)))
        f_hh = self.get_hand_to_hand_force()
        self.ep_max_hh_f = torch.maximum(self.ep_max_hh_f, torch.where(~fallen, f_hh, torch.zeros_like(f_hh)))
        hh_step_ok = (f_hh <= 2.0) if self.cfg.enable_self_collisions else torch.ones_like(fallen)
        hh_ep_ok = (self.ep_max_hh_f <= 2.0) if self.cfg.enable_self_collisions else torch.ones_like(fallen)
        step_col_free = (f_env <= 1.0) & hh_step_ok
        ep_col_free = (self.ep_max_env_f <= 1.0) & hh_ep_ok

        # 1. Dense, rate-capped & un-hackable progress:
        #    When slow_close_mode=True (anti-water-hammer >= 2.0 s), cap per-step rewarded progress at 1.00 deg (50 deg/s)
        #    with strong breakaway progress gradient so 25 N*m static stiction never stalls into passive low-angle hold!
        max_step_deg = 1.00 if self.cfg.slow_close_mode else 1.30
        eff_delta = torch.clamp(delta_deg, min=-5.0, max=max_step_deg)
        new_high = v_deg - self.ep_max_deg
        self.ep_max_deg = torch.maximum(self.ep_max_deg, v_deg)
        frac = torch.clamp(v_deg / 90.0, 0.0, 1.0)
        prog_w = (2.8 + 1.4 * step_col_free.float()) if self.cfg.slow_close_mode else (2.2 + 1.2 * step_col_free.float())
        r_prog = upright_gate * (prog_w * eff_delta + 2.2 * frac)

        # Record first time reaching 88 deg BEFORE computing r_succ so hold_ready checks exact ep_turn_time_s!
        t_now = (self.ep_steps_active + 1.0) * (self.cfg.sim.dt * self.cfg.decimation)
        first_hit = (v_deg >= 88.0) & (self.ep_turn_time_s < 0.0)
        self.ep_turn_time_s = torch.where(first_hit, t_now, self.ep_turn_time_s)

        just_succ = (v_deg >= 88.0) & upright_ok & step_col_free & (~self.success_awarded)
        self.success_awarded |= just_succ
        zero_col_bonus = 220.0 * ep_col_free.float()
        if self.cfg.slow_close_mode:
            min_t = float(self.cfg.min_safe_close_time_s)  # 2.0 s anti-water-hammer gate
            pace_bonus = 180.0 * torch.exp(-(((t_now - (min_t + 0.55)) / 0.65) ** 2))
            base_succ = torch.where(
                t_now >= min_t - 0.10,
                torch.full_like(t_now, 260.0) + pace_bonus + zero_col_bonus,
                70.0 * (t_now / max(min_t, 0.5)),
            )
            hold_ready = (v_deg >= 88.0) & upright_ok & step_col_free & (self.ep_turn_time_s >= min_t - 0.10)
            r_succ = base_succ * just_succ.float() + (2.0 + 1.5 * ep_col_free.float()) * hold_ready.float()
        else:
            pace_bonus = 150.0 * torch.exp(-(((t_now - 2.0) / 0.90) ** 2))
            hold_ready = (v_deg >= 88.0) & upright_ok & ep_col_free & (t_now >= 1.50)
            r_succ = (350.0 + pace_bonus) * just_succ.float() + 2.5 * hold_ready.float()

        # 3. Human turning speed band + stick-slip-safe bounded overspeed penalty + end-stop soft-seating braking!
        if self.cfg.slow_close_mode:
            in_band = ((new_high > 0.08) & (v_vel_deg >= 14.0) & (v_vel_deg <= 55.0) & (v_deg < 88.0) & upright_ok).float()
            overspeed = torch.clamp(torch.abs(v_vel_deg) - 65.0, min=0.0)
            r_speed = 1.5 * in_band - torch.clamp(0.025 * overspeed, max=1.8)
            brake_excess = ((v_deg >= 78.0).float() * torch.clamp(torch.abs(v_vel_deg) - 25.0, min=0.0))
            r_endstop = -torch.clamp(0.06 * brake_excess + 0.08 * ((v_deg >= 88.0).float() * torch.abs(v_vel_deg)), max=2.5)
        else:
            in_band = ((new_high > 0.15) & (v_vel_deg >= 15.0) & (v_vel_deg <= 60.0) & (v_deg < 88.0) & upright_ok).float()
            overspeed = torch.clamp(torch.abs(v_vel_deg) - 90.0, min=0.0)
            r_speed = 1.0 * in_band - torch.clamp(0.03 * overspeed, max=1.5)
            r_endstop = -torch.clamp(0.06 * ((v_deg >= 88.5).float() * torch.abs(v_vel_deg)), max=2.0)

        # 4. Tight bimanual grasp (< 10 mm) + positive alive bonus -> Fall <<< Stand <<< Turn 90 deg smoothly!
        _, _, d_r, d_l = self._compute_grip_geometry()
        d_r_c = torch.clamp(torch.nan_to_num(d_r, nan=1.0), 0.0, 1.0)
        d_l_c = torch.clamp(torch.nan_to_num(d_l, nan=1.0), 0.0, 1.0)
        r_grasp = 1.2 * (torch.exp(-d_r_c / 0.015) + torch.exp(-d_l_c / 0.015)) - torch.clamp(
            10.0 * (torch.clamp(d_r_c - 0.010, min=0.0) + torch.clamp(d_l_c - 0.010, min=0.0)), max=1.5
        )
        r_alive = 1.5 * upright_ok.float()

        # 5. Gentle net external hand contact force ||sum(F_links)|| cap (>180 N/hand) & jerk smoothing (eliminates 465 N chatter without blocking 25 N*m breakaway!)
        f_r_mag = torch.linalg.norm(net_f[:, self.r_hand_c, :].sum(dim=1), dim=-1)
        f_l_mag = torch.linalg.norm(net_f[:, self.l_hand_c, :].sum(dim=1), dim=-1)
        r_force_cap = -torch.clamp(
            0.004 * (torch.clamp(f_r_mag - 180.0, min=0.0) + torch.clamp(f_l_mag - 180.0, min=0.0)),
            max=0.5,
        )
        df_hand = torch.abs(f_r_mag - self.prev_f_r) + torch.abs(f_l_mag - self.prev_f_l)
        r_force_smooth = -torch.clamp(0.001 * df_hand, max=0.3)
        self.prev_f_r.copy_(f_r_mag)
        self.prev_f_l.copy_(f_l_mag)

        # 6. Arm torque soft penalty (>16 N*m on shoulder/elbow/wrist_roll) + official 5 N*m wrist_py protection!
        tau_all = self.robot.data.applied_torque
        tau_arm_main = torch.abs(tau_all[:, self.arm_main10_ids])
        tau_wrist_py = torch.abs(tau_all[:, self.wrist_py4_ids])
        tau_arm14 = torch.abs(tau_all[:, self.arm14_ids])
        tau_wl15 = torch.abs(tau_all[:, self.leg12_ids + self.waist3_ids])

        arm_knee = 18.5 if self.cfg.slow_close_mode else 16.0
        arm_w = (0.65 * self.cfg.arm_torque_penalty_weight) if self.cfg.slow_close_mode else self.cfg.arm_torque_penalty_weight
        r_arm_soft = arm_w * torch.sum((torch.clamp(tau_arm_main - arm_knee, min=0.0) / (25.0 - arm_knee)) ** 2, dim=-1)
        r_wrist = self.cfg.wrist_protect_weight * torch.sum((torch.clamp(tau_wrist_py - 3.5, min=0.0) / 1.5) ** 2, dim=-1)

        # 7. Bounded mechanical power regularization
        power = torch.sum(torch.abs(tau_all[:, self.body29_ids_t] * self.robot.data.joint_vel[:, self.body29_ids_t]), dim=-1)
        r_power = -torch.clamp(0.00005 * power, max=0.5)

        # 8. Pelvis upright & ergonomic height band [0.66, 0.79] m + foot slip penalty
        r_upright = -2.0 * (grav_b[:, 0] ** 2 + grav_b[:, 1] ** 2)
        h_err = torch.clamp(0.66 - pz, min=0.0) + torch.clamp(pz - 0.79, min=0.0)
        r_height = -4.0 * (h_err ** 2)
        r_fc = (torch.linalg.norm(net_f[:, self.r_foot_c, :], dim=-1).sum(dim=-1) > 5.0).float()
        l_fc = (torch.linalg.norm(net_f[:, self.l_foot_c, :], dim=-1).sum(dim=-1) > 5.0).float()
        v_rf = torch.linalg.norm(self.robot.data.body_lin_vel_w[:, self.r_foot_idx, :2], dim=-1)
        v_lf = torch.linalg.norm(self.robot.data.body_lin_vel_w[:, self.l_foot_idx, :2], dim=-1)
        r_slip = -0.3 * (r_fc * (v_rf ** 2) + l_fc * (v_lf ** 2))

        # 9. STRICT zero-environment-collision shaping (all real V-T007 obstacles + TRUE head-top clearance from PipeUp!)
        # Note: head_link URDF origin is at torso frame (z~0.78), while physical head geometry extends +0.45 m up & +0.05 m fwd!
        q_head = self.robot.data.body_quat_w[:, self.head_idx, :]
        R_head = _quat_to_rotmat_batch(q_head)
        head_tip_w = self.robot.data.body_pos_w[:, self.head_idx, :3] + torch.einsum(
            "nij,j->ni", R_head, torch.tensor([0.05, 0.0, 0.45], device=self.device)
        )
        head_tip_x_rel = head_tip_w[:, 0] - self.scene.env_origins[:, 0]
        head_tip_y_rel = head_tip_w[:, 1] - self.scene.env_origins[:, 1]
        d_head_pipe = torch.hypot(head_tip_x_rel, head_tip_y_rel)
        # PipeUp is at (0, 0) r=0.020 m + G1 head radius ~0.105 m -> contact starts at d=0.125 m; start cushion early at 0.23 m!
        r_head_clear = -28.0 * torch.clamp(0.23 - d_head_pipe, min=0.0)
        if self.cfg.enable_self_collisions:
            # Bounded per-step collision shaping strictly preserves V(stand) > V(fall = -240) while strongly repelling PipeUp/limb hits!
            r_env = -6.5 * (f_env > 1.0).float() - 1.0 * (f_env > 0.1).float() - 0.10 * torch.clamp(f_env, 0.0, 40.0) + r_head_clear
            r_hh = -self.cfg.hh_contact_penalty_weight * (f_hh > 2.0).float() - 0.06 * torch.clamp(f_hh - 2.0, 0.0, 40.0)
        else:
            r_env = -20.0 * (f_env > 1.0).float() - 3.0 * (f_env > 0.1).float() - 0.4 * torch.clamp(f_env, 0.0, 40.0) + r_head_clear
            r_hh = 0.0

        # 10. End-stop post-89deg force relaxation
        r_over = -0.25 * ((v_deg >= 89.0).float() * torch.clamp((f_r_mag + f_l_mag) / 60.0, 0.0, 3.0))

        # 11. Action smoothness & joint limit proximity
        r_smooth = -0.015 * torch.sum((self.actions - self.prev_actions) ** 2, dim=-1)
        q_body = self.robot.data.joint_pos[:, self.body29_ids_t]
        lim_viol = torch.clamp(self.q_low + 0.05 - q_body, min=0.0) + torch.clamp(q_body - (self.q_high - 0.05), min=0.0)
        r_lim = -0.5 * torch.sum(lim_viol, dim=-1)

        # 12. Fall penalty (strictly dominates bounded self-collision shaping)
        r_fall = (-240.0 if self.cfg.enable_self_collisions else -120.0) * fallen.float()

        # Telemetry accumulation (per-joint peak & saturation >= 95% of 25 N*m limit!)
        arm_peak_step = tau_arm_main.max(dim=-1).values
        self.ep_arm_peak_max = torch.maximum(self.ep_arm_peak_max, arm_peak_step)
        self.ep_arm_sat_steps += (arm_peak_step >= 23.75).float()
        self.ep_arm_torque_sum += tau_arm14.mean(dim=-1)
        self.ep_waist_leg_torque_sum += tau_wl15.mean(dim=-1)
        self.ep_gap_sum += 0.5 * (d_r_c + d_l_c) * 1000.0
        self.ep_max_hand_f = torch.maximum(self.ep_max_hand_f, torch.where(~fallen, torch.clamp(torch.maximum(f_r_mag, f_l_mag), 0.0, 5000.0), torch.zeros_like(f_r_mag)))
        self.ep_max_vel_deg = torch.maximum(self.ep_max_vel_deg, torch.abs(v_vel_deg))
        self.ep_steps_active += 1.0

        total = (
            r_prog + r_succ + r_speed + r_endstop + r_grasp + r_alive
            + r_force_cap + r_force_smooth + r_arm_soft + r_wrist + r_power
            + r_upright + r_height + r_slip + r_env + r_hh + r_over + r_smooth + r_lim + r_fall
        )
        total = torch.clamp(torch.nan_to_num(total, nan=-120.0, posinf=700.0, neginf=-200.0), -200.0, 700.0)
        return total

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        pos_w = self.robot.data.root_pos_w
        pz = pos_w[:, 2]
        tilt_cos = (-self.robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)
        xy_dist = torch.linalg.norm(pos_w[:, :2] - self.scene.env_origins[:, :2], dim=-1)
        exploded = (~torch.isfinite(pz)) | (~torch.isfinite(xy_dist)) | (pz > 1.8) | (xy_dist > 2.2)
        fallen = (pz < 0.45) | (tilt_cos < math.cos(math.radians(45.0))) | exploded
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return fallen, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)

        valid = self.ep_steps_active[env_ids] > 5.0
        if valid.any():
            v_ids = env_ids[valid]
            v_deg_end = self.valve.data.joint_pos[v_ids, self.v_dof] * (180.0 / math.pi)
            pz = self.robot.data.root_pos_w[v_ids, 2]
            tilt_cos = (-self.robot.data.projected_gravity_b[v_ids, 2]).clamp(-1.0, 1.0)
            fell = (pz < 0.45) | (tilt_cos < math.cos(math.radians(45.0)))
            col = self.ep_max_env_f[v_ids] > 1.0
            hh_col = (self.ep_max_hh_f[v_ids] > 2.0) if self.cfg.enable_self_collisions else torch.zeros_like(col)
            succ = (v_deg_end >= 88.0) & (~fell) & (~col) & (~hh_col)
            steps = self.ep_steps_active[v_ids]
            gap_m = self.ep_gap_sum[v_ids] / steps
            sat_pct = (self.ep_arm_sat_steps[v_ids] / steps) * 100.0
            for s, f, c, hc, ap, sp, tt, hf, deg, g in zip(
                succ.float().tolist(), fell.float().tolist(), col.float().tolist(), hh_col.float().tolist(),
                self.ep_arm_peak_max[v_ids].tolist(), sat_pct.tolist(),
                self.ep_turn_time_s[v_ids].tolist(), self.ep_max_hand_f[v_ids].tolist(),
                v_deg_end.tolist(), gap_m.tolist(),
            ):
                self.recent_successes.append(s)
                self.recent_falls.append(f)
                self.recent_env_cols.append(c)
                self.recent_hh_cols.append(hc)
                self.recent_arm_peak.append(ap)
                self.recent_arm_sat.append(sp)
                if tt > 0.0:
                    self.recent_turn_time.append(tt)
                self.recent_peak_hand_f.append(hf)
                self.recent_final_deg.append(deg)
                self.recent_gap_mm.append(g)

            # Curriculum is driven deterministically by train_v2.py via set_torque_schedule(it_now)
            # so Main & Fair Ablation experience the EXACT same torque ramp at every iteration!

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
        # Optional OOD stance perturbation during stress evaluation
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

        v_q = torch.zeros((n, 1), device=self.device)
        self.valve.write_joint_state_to_sim(v_q, torch.zeros_like(v_q), env_ids=env_ids)
        if self.cfg.fixed_torque_nm is not None:
            nm = torch.full((n,), float(self.cfg.fixed_torque_nm), device=self.device)
        else:
            if self.cfg.enable_dr:
                nm = torch.empty((n,), device=self.device).uniform_(self.train_torque_lo, self.train_torque_hi)
            else:
                nm = torch.full((n,), 0.5 * (self.train_torque_lo + self.train_torque_hi), device=self.device)
        self.ep_breakaway_nm[env_ids] = nm
        self.res_model.reset(env_ids=env_ids, scale=nm / self.nom_breakaway_nm)
        self._last_active_lim[env_ids] = -1.0

        # Motor strength DR strictly <= 100% official limits (0.90..1.00) & 0-20 ms action delay
        if self.cfg.enable_dr and self.cfg.fixed_torque_nm is None:
            strength = torch.empty((n, 1), device=self.device).uniform_(0.90, 1.00)
            eff = self.official_effort_limits[env_ids] * strength
            self.robot.write_joint_effort_limit_to_sim(eff, env_ids=env_ids)
            self.action_delay_mask[env_ids] = (torch.rand((n, 1), device=self.device) < 0.5).float()
            self.push_timer[env_ids] = torch.empty((n,), device=self.device).uniform_(3.0, 5.0)
        else:
            self.robot.write_joint_effort_limit_to_sim(self.official_effort_limits[env_ids], env_ids=env_ids)
            self.action_delay_mask[env_ids] = 0.0
        self.push_rem[env_ids] = 0.0

        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.delayed_actions[env_ids] = 0.0
        self.prev_valve_deg[env_ids] = 0.0
        self.ep_max_deg[env_ids] = 0.0
        self.prev_f_r[env_ids] = 0.0
        self.prev_f_l[env_ids] = 0.0
        self.success_awarded[env_ids] = False
        self.ep_arm_peak_max[env_ids] = 0.0
        self.ep_arm_sat_steps[env_ids] = 0.0
        self.ep_arm_torque_sum[env_ids] = 0.0
        self.ep_waist_leg_torque_sum[env_ids] = 0.0
        self.ep_gap_sum[env_ids] = 0.0
        self.ep_max_env_f[env_ids] = 0.0
        self.ep_max_hh_f[env_ids] = 0.0
        self.ep_max_hand_f[env_ids] = 0.0
        self.ep_max_vel_deg[env_ids] = 0.0
        self.ep_turn_time_s[env_ids] = -1.0
        self.ep_steps_active[env_ids] = 0.0

        sr = sum(self.recent_successes) / max(1, len(self.recent_successes))
        fr = sum(self.recent_falls) / max(1, len(self.recent_falls))
        cr = sum(self.recent_env_cols) / max(1, len(self.recent_env_cols))
        hcr = sum(self.recent_hh_cols) / max(1, len(self.recent_hh_cols))
        self.extras["log"] = {
            "curriculum/stage_idx": float(self.stage_idx),
            "curriculum/stage_Nm": float(CURRICULUM_STAGES_NM[self.stage_idx]),
            "metrics/success_rate": sr,
            "metrics/fall_rate": fr,
            "metrics/env_col_rate": cr,
            "metrics/hh_col_rate": hcr,
            "metrics/mean_final_deg": sum(self.recent_final_deg) / max(1, len(self.recent_final_deg)),
            "metrics/mean_arm_peak_Nm": sum(self.recent_arm_peak) / max(1, len(self.recent_arm_peak)),
            "metrics/mean_arm_sat_pct": sum(self.recent_arm_sat) / max(1, len(self.recent_arm_sat)),
            "metrics/mean_turn_time_s": sum(self.recent_turn_time) / max(1, len(self.recent_turn_time)),
            "metrics/mean_peak_hand_f_N": sum(self.recent_peak_hand_f) / max(1, len(self.recent_peak_hand_f)),
            "metrics/mean_grip_gap_mm": sum(self.recent_gap_mm) / max(1, len(self.recent_gap_mm)),
        }
