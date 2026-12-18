"""Task 1.1: Convert official BSD-3-Clause Unitree G1 29-DoF + Dex3-1 URDF (`g1_29dof_with_hand_rev_1_0.urdf`)
to Isaac Sim USD, inspect ALL 43 movable joints, limits, official effort/velocity limits, and hand links!
"""
import json
import os
from pathlib import Path
import argparse
from isaaclab.app import AppLauncher
from rv_heavy_skills.paths import DEFAULT_ASSETS_DIR

parser = argparse.ArgumentParser()
parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass

JOB = Path(args_cli.assets_dir).resolve()
URDF_PATH = JOB / "unitree_ros/robots/g1_description/g1_29dof_with_hand_rev_1_0.urdf"
USD_DIR = JOB / "g1_29dof_dex3_usd"
USD_PATH = USD_DIR / "g1_29dof_with_hand_rev_1_0.usd"

assert URDF_PATH.is_file(), f"Missing official URDF at {URDF_PATH}"
USD_DIR.mkdir(parents=True, exist_ok=True)

if not USD_PATH.is_file():
    print(f"[Task 1.1] Converting {URDF_PATH} -> {USD_PATH} ...", flush=True)
    cfg = UrdfConverterCfg(
        asset_path=str(URDF_PATH),
        usd_dir=str(USD_DIR),
        usd_file_name=USD_PATH.name,
        fix_base=False,
        merge_fixed_joints=False,
        force_usd_conversion=True,
        make_instanceable=False,  # Keeps hand colliders directly editable for 0.5mm contact_offset!
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
            target_type="position",
        ),
    )
    converter = UrdfConverter(cfg)
    print(f"[Task 1.1] Converted USD saved to: {converter.usd_path}", flush=True)

@configclass
class Inspect29SceneCfg(InteractiveSceneCfg):
    ground: AssetBaseCfg = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg())
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/G1_29DoF",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(USD_PATH),
            activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.80)),
        actuators={
            "all": ImplicitActuatorCfg(
                joint_names_expr=[".*"],
                stiffness=0.0,
                damping=0.0,
            ),
        },
    )

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device="cuda:0"))
scene = InteractiveScene(Inspect29SceneCfg(num_envs=1, env_spacing=4.0))
sim.reset()
robot: Articulation = scene["robot"]

pos_lims = robot.data.soft_joint_pos_limits[0].cpu().numpy()
eff_lims = robot.root_physx_view.get_dof_max_forces()[0].cpu().numpy()
vel_lims = robot.root_physx_view.get_dof_max_velocities()[0].cpu().numpy()

report = {
    "usd_path": str(USD_PATH),
    "num_joints": len(robot.joint_names),
    "num_bodies": len(robot.body_names),
    "joints": [],
    "hand_bodies": [b for b in robot.body_names if any(k in b for k in ("hand", "wrist", "palm", "thumb", "index", "middle"))],
}
print(f"\n=== OFFICIAL G1 29-DoF + Dex3-1 INSPECTION ({len(robot.joint_names)} joints, {len(robot.body_names)} bodies) ===", flush=True)
for i, jn in enumerate(robot.joint_names):
    row = {
        "idx": i, "name": jn,
        "lower": round(float(pos_lims[i, 0]), 4),
        "upper": round(float(pos_lims[i, 1]), 4),
        "effort_limit_Nm": round(float(eff_lims[i]), 3),
        "velocity_limit_rad_s": round(float(vel_lims[i]), 3),
    }
    report["joints"].append(row)
    print(f"  [{i:2d}] {jn:30s} | effort={row['effort_limit_Nm']:6.2f} Nm | vel={row['velocity_limit_rad_s']:5.2f} | [{row['lower']:+.3f}, {row['upper']:+.3f}]", flush=True)

print("\n=== HAND & WRIST BODIES ===", flush=True)
for b in report["hand_bodies"]:
    print(f"  {b}", flush=True)

# Verify Work Plan Task 1.1 acceptance criteria
waist_j = [j for j in robot.joint_names if "waist" in j]
r_arm_j = [j for j in robot.joint_names if j.startswith("right_") and any(k in j for k in ("shoulder", "elbow", "wrist"))]
l_arm_j = [j for j in robot.joint_names if j.startswith("left_") and any(k in j for k in ("shoulder", "elbow", "wrist"))]
r_hand_j = [j for j in robot.joint_names if j.startswith("right_hand_")]
l_hand_j = [j for j in robot.joint_names if j.startswith("left_hand_")]
assert len(waist_j) == 3, f"Expected 3 waist joints, got {waist_j}"
assert len(r_arm_j) == 7 and len(l_arm_j) == 7, f"Expected 7+7 arm joints, got {len(r_arm_j)}+{len(l_arm_j)}"
assert len(r_hand_j) == 7 and len(l_hand_j) == 7, f"Expected 7+7 hand joints, got {len(r_hand_j)}+{len(l_hand_j)}"
assert len(robot.joint_names) == 43, f"Expected 43 total joints, got {len(robot.joint_names)}"

(JOB / "task1_1_g1_29dof_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("\n[Task 1.1] ALL ACCEPTANCE ASSERTS PASSED (43 joints: 12 leg + 3 waist + 14 arm + 14 hand)!", flush=True)
os._exit(0)
