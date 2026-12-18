"""Shared official BSD-3-Clause Unitree G1 29-DoF + Dex3-1 hardware actuator limits & standing posture.
Verified directly against unitreerobotics/unitree_ros/robots/g1_description/g1_29dof_with_hand_rev_1_0.urdf (43 joints):
  - hip_roll, knee: 139.0 N*m
  - hip_pitch, hip_yaw, waist_yaw: 88.0 N*m
  - ankle_pitch, ankle_roll, waist_roll, waist_pitch: 35.0 N*m
  - shoulder_*, elbow, wrist_roll: 25.0 N*m
  - wrist_pitch, wrist_yaw: 5.0 N*m
  - hand_thumb_0: 2.45 N*m
  - hand_thumb_1/2, index_0/1, middle_0/1: 1.40 N*m
"""
from isaaclab.actuators import ImplicitActuatorCfg

G1_29DOF_ACTUATORS = {
    "legs": ImplicitActuatorCfg(
        joint_names_expr=[".*_hip_.*", ".*_knee_joint"],
        effort_limit_sim={
            ".*_hip_pitch_joint": 88.0, ".*_hip_yaw_joint": 88.0,
            ".*_hip_roll_joint": 139.0, ".*_knee_joint": 139.0,
        },
        velocity_limit_sim={
            ".*_hip_pitch_joint": 32.0, ".*_hip_yaw_joint": 32.0,
            ".*_hip_roll_joint": 20.0, ".*_knee_joint": 20.0,
        },
        stiffness={".*_hip_.*": 220.0, ".*_knee_joint": 220.0},
        damping={".*_hip_.*": 10.0, ".*_knee_joint": 10.0},
        armature=0.01,
    ),
    "feet": ImplicitActuatorCfg(
        joint_names_expr=[".*_ankle_.*"],
        effort_limit_sim=35.0, velocity_limit_sim=30.0,
        # 2*kp = 400 N*m/rad > m*g*h (~247 N*m/rad) so free-base standing is statically stable,
        # while STILL strictly hard-clamped at official Unitree G1 35.0 N*m ankle torque limit!
        stiffness=200.0, damping=20.0, armature=0.01,
    ),
    "waist": ImplicitActuatorCfg(
        joint_names_expr=["waist_.*_joint"],
        effort_limit_sim={"waist_yaw_joint": 88.0, "waist_roll_joint": 35.0, "waist_pitch_joint": 35.0},
        velocity_limit_sim={"waist_yaw_joint": 32.0, "waist_roll_joint": 30.0, "waist_pitch_joint": 30.0},
        stiffness={"waist_yaw_joint": 200.0, "waist_roll_joint": 150.0, "waist_pitch_joint": 150.0},
        damping={"waist_yaw_joint": 8.0, "waist_roll_joint": 6.0, "waist_pitch_joint": 6.0},
        armature=0.01,
    ),
    "arms": ImplicitActuatorCfg(
        joint_names_expr=[".*_shoulder_.*", ".*_elbow_joint", ".*_wrist_.*"],
        effort_limit_sim={
            ".*_shoulder_.*": 25.0, ".*_elbow_joint": 25.0, ".*_wrist_roll_joint": 25.0,
            ".*_wrist_pitch_joint": 5.0, ".**_wrist_yaw_joint": 5.0,
        },
        velocity_limit_sim={
            ".*_shoulder_.*": 37.0, ".*_elbow_joint": 37.0, ".*_wrist_roll_joint": 37.0,
            ".*_wrist_pitch_joint": 22.0, ".*_wrist_yaw_joint": 22.0,
        },
        stiffness={
            ".*_shoulder_.*": 80.0, ".*_elbow_joint": 80.0, ".*_wrist_roll_joint": 40.0,
            ".*_wrist_pitch_joint": 20.0, ".*_wrist_yaw_joint": 20.0,
        },
        damping={
            ".*_shoulder_.*": 4.0, ".*_elbow_joint": 4.0, ".*_wrist_roll_joint": 2.0,
            ".*_wrist_pitch_joint": 1.0, ".*_wrist_yaw_joint": 1.0,
        },
        armature=0.005,
    ),
    "hands": ImplicitActuatorCfg(
        joint_names_expr=[".*_hand_.*_joint"],
        effort_limit_sim={
            ".*_hand_thumb_0_joint": 2.45,
            ".*_hand_(thumb_1|thumb_2|index_0|index_1|middle_0|middle_1)_joint": 1.4,
        },
        velocity_limit_sim={
            ".*_hand_thumb_0_joint": 3.14,
            ".*_hand_(thumb_1|thumb_2|index_0|index_1|middle_0|middle_1)_joint": 12.0,
        },
        # Stiffness=65 ensures fingers preload cleanly to official 1.40 / 2.45 N*m rated torque upon contact!
        stiffness=65.0, damping=2.0, armature=0.001,
    ),
}

# Fix typo regex above clean
G1_29DOF_ACTUATORS["arms"].effort_limit_sim = {
    ".*_shoulder_.*": 25.0, ".*_elbow_joint": 25.0, ".*_wrist_roll_joint": 25.0,
    ".*_wrist_pitch_joint": 5.0, ".*_wrist_yaw_joint": 5.0,
}

STAND_INIT_JOINTS = {
    "left_hip_pitch_joint": -0.18, "right_hip_pitch_joint": -0.18,
    "left_knee_joint": 0.36, "right_knee_joint": 0.36,
    "left_ankle_pitch_joint": -0.18, "right_ankle_pitch_joint": -0.18,
    "left_shoulder_pitch_joint": 0.15, "right_shoulder_pitch_joint": 0.15,
    "left_shoulder_roll_joint": 0.18, "right_shoulder_roll_joint": -0.18,
    "left_elbow_joint": 0.65, "right_elbow_joint": 0.65,
}
