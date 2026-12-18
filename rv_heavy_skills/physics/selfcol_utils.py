"""Shared G1 29-DoF + Dex3-1 self-collision USD builder, hand-link registry & 3-way split utilities.

Used by both Task A (V-T007 lever valve) and Task B (V-T1 geared handwheel valve) so both tasks
enforce identical PhysX self-collision filtering, hand-to-hand sensor link lists, and strict
Train / Val / Test pose separation with zero test-set leakage.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

SPLIT_SEED = 20261211

# Exact 11+11 hand & wrist link names verified from task1_1_g1_29dof_report.json (unitree_ros rev_1_0)
RIGHT_HAND_WRIST_LINKS = (
    "right_wrist_roll_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
    "right_hand_palm_link",
    "right_hand_thumb_0_link",
    "right_hand_thumb_1_link",
    "right_hand_thumb_2_link",
    "right_hand_index_0_link",
    "right_hand_index_1_link",
    "right_hand_middle_0_link",
    "right_hand_middle_1_link",
)

LEFT_HAND_WRIST_LINKS = (
    "left_wrist_roll_link",
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
    "left_hand_palm_link",
    "left_hand_thumb_0_link",
    "left_hand_thumb_1_link",
    "left_hand_thumb_2_link",
    "left_hand_index_0_link",
    "left_hand_index_1_link",
    "left_hand_middle_0_link",
    "left_hand_middle_1_link",
)


def split_pose_indices(
    total_count: int,
    split: str,
    seed: int = SPLIT_SEED,
    val_ratio: float = 0.16,
    test_ratio: float = 0.20,
) -> "torch.Tensor":
    """Deterministic 3-way Train / Val / Test split preserving the exact 20% held-out test set.

    For Task A (213 poses): train=136 (64%), val=34 (16%), test=43 (20%).
    For Task B (265 poses): train=170 (64%), val=42 (16%), test=53 (20%).

    Supported split values:
      - "train"    : strict training split (64%)
      - "val"      : validation split (16%, checkpoint selection & showcase pose screening ONLY)
      - "test"     : strictly held-out test split (20%, evaluate ONCE on Val-selected model)
      - "trainval" : legacy 80% combined train+val split
      - "all"      : all poses
    """
    import torch

    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(total_count, generator=gen)
    n_trainval = int(round(total_count * (1.0 - test_ratio)))
    n_val = int(round(total_count * val_ratio))
    n_train = n_trainval - n_val
    assert n_train > 0 and n_val > 0 and n_trainval < total_count, (
        f"Invalid split sizes for total={total_count}: train={n_train}, val={n_val}, test={total_count - n_trainval}"
    )

    if split == "train":
        return perm[:n_train]
    if split == "val":
        return perm[n_train:n_trainval]
    if split == "test":
        return perm[n_trainval:]
    if split == "trainval":
        return perm[:n_trainval]
    if split == "all":
        return perm
    raise ValueError(f"Unknown bank_split='{split}'. Expected one of: train, val, test, trainval, all.")


def build_selfcol_filtered_g1_usd(src_usd: Path, dst_usd: Path) -> tuple[int, int]:
    """Create a self-collision-ready G1 USD with UsdPhysics.FilteredPairsAPI authored inside asset root.

    Uses true actuated-DOF graph distance (0-1 BFS where `PhysicsFixedJoint` = 0 DOF hops and movable
    joints = 1 DOF hop) so decorative/sensor child prims welded via fixed joints when `merge_fixed_joints=False`
    (`logo_link`, `pelvis_contour_link`, `d435_link`, `mid360_link`, `head_link`, `imu_*`, `hand_palm_link`)
    inherit the exact socket exclusions of their parent rigid body (`torso_link`, `pelvis`, `wrist_yaw_link`),
    eliminating internal 40,000 N fixed-shell socket explosions while keeping 100% hard collision against all
    arms, elbows, wrists, hands, and fingers!

    Filters ONLY:
      1. Pairs within <= 2 actuated-DOF hops (including 0-hop welded sub-links & 1..2-hop adjacent/gimbal links),
      2. Intra-single-hand links within the same hand (right_hand_* <-> right_hand_*, left <-> left),
      3. 3-hop concentric 3-axis spherical joint sockets (torso_group<->shoulder_yaw, pelvis_group<->hip_yaw,
         pelvis_group<->torso_group).

    Leaves ~1,100+ active inter-limb PhysX rigid-body collision pairs:
      - Left Arm/Elbow/Wrist/Hand <-> Right Arm/Elbow/Wrist/Hand (100% hard collision)
      - Both Elbows/Forearms/Wrists/Hands/Fingers <-> Torso/Logo/Head/Pelvis/Legs (100% hard collision)
      - Left Leg <-> Right Leg (100% hard collision)
    """
    from collections import deque
    from pxr import Sdf, Usd, UsdPhysics

    src_usd = Path(src_usd)
    dst_usd = Path(dst_usd)
    assert src_usd.is_file(), f"Source G1 USD not found: {src_usd}"
    dst_usd.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_usd, dst_usd)

    st = Usd.Stage.Open(str(dst_usd))
    adj: dict[str, list[tuple[str, int]]] = {}
    rigid_bodies: list[str] = []
    for prim in st.Traverse():
        ps = str(prim.GetPath())
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rigid_bodies.append(ps)
            adj.setdefault(ps, [])
        if prim.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(prim)
            b0 = j.GetBody0Rel().GetTargets()
            b1 = j.GetBody1Rel().GetTargets()
            if b0 and b1:
                p0, p1 = str(b0[0]), str(b1[0])
                w = 0 if prim.IsA(UsdPhysics.FixedJoint) else 1
                adj.setdefault(p0, []).append((p1, w))
                adj.setdefault(p1, []).append((p0, w))

    def _dof_distances(start: str) -> dict[str, int]:
        dist = {start: 0}
        dq = deque([start])
        while dq:
            u = dq.popleft()
            du = dist[u]
            for v, w in adj.get(u, ()):
                nd = du + w
                if nd < dist.get(v, 999):
                    dist[v] = nd
                    if w == 0:
                        dq.appendleft(v)
                    else:
                        dq.append(v)
        return dist

    all_dists = {b: _dof_distances(b) for b in rigid_bodies}
    torso_root = next((b for b in rigid_bodies if b.endswith("/torso_link")), "")
    pelvis_root = next((b for b in rigid_bodies if b.endswith("/pelvis")), "")
    torso_group = {b for b in rigid_bodies if torso_root and all_dists[torso_root].get(b, 999) == 0}
    pelvis_group = {b for b in rigid_bodies if pelvis_root and all_dists[pelvis_root].get(b, 999) == 0}
    waist_gimbal_group = {b for b in rigid_bodies if b.endswith(("waist_yaw_link", "waist_roll_link"))}
    sh_yaw_group = {b for b in rigid_bodies if b.endswith("shoulder_yaw_link")}
    hip_yaw_group = {b for b in rigid_bodies if b.endswith("hip_yaw_link")}
    hip_socket_group = {
        b for b in rigid_bodies
        if b.endswith(("hip_pitch_link", "hip_roll_link", "hip_yaw_link"))
    }

    r_hand_set = {
        b for b in rigid_bodies
        if "right_hand_" in b or "right_wrist_" in b
    }
    l_hand_set = {
        b for b in rigid_bodies
        if "left_hand_" in b or "left_wrist_" in b
    }
    r_wrist_socket_3hop = {b for b in rigid_bodies if b.endswith(("right_wrist_yaw_link", "right_hand_palm_link"))}
    l_wrist_socket_3hop = {b for b in rigid_bodies if b.endswith(("left_wrist_yaw_link", "left_hand_palm_link"))}

    filtered_pairs = 0
    rb_set = set(rigid_bodies)
    for b in rigid_bodies:
        excl = {v for v, d in all_dists[b].items() if d <= 2}
        if b in r_hand_set:
            excl.update(r_hand_set)
        elif b in l_hand_set:
            excl.update(l_hand_set)
        if b.endswith("/right_elbow_link"):
            excl.update(r_wrist_socket_3hop)
        elif b in r_wrist_socket_3hop:
            excl.update(x for x in rigid_bodies if x.endswith("/right_elbow_link"))
        if b.endswith("/left_elbow_link"):
            excl.update(l_wrist_socket_3hop)
        elif b in l_wrist_socket_3hop:
            excl.update(x for x in rigid_bodies if x.endswith("/left_elbow_link"))
        if b in torso_group:
            excl.update(sh_yaw_group)
            excl.update(pelvis_group)
            excl.update(hip_yaw_group)
        elif b in sh_yaw_group:
            excl.update(torso_group)
        if b in pelvis_group:
            excl.update(hip_yaw_group)
            excl.update(torso_group)
        elif b in hip_yaw_group:
            excl.update(pelvis_group)
            excl.update(torso_group)
        if b in waist_gimbal_group:
            excl.update(hip_socket_group)
        elif b in hip_socket_group:
            excl.update(waist_gimbal_group)
            excl.update(hip_socket_group)
        excl.discard(b)
        targets = sorted(t for t in excl if t in rb_set and t > b)
        if targets:
            prim = st.GetPrimAtPath(b)
            fp = UsdPhysics.FilteredPairsAPI.Apply(prim)
            rel = fp.CreateFilteredPairsRel()
            rel.ClearTargets(True)
            for t in targets:
                rel.AddTarget(Sdf.Path(t))
                filtered_pairs += 1

    st.GetRootLayer().Save()
    total_possible = len(rigid_bodies) * (len(rigid_bodies) - 1) // 2
    return filtered_pairs, max(0, total_possible - filtered_pairs)


if __name__ == "__main__":
    import argparse
    import os
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="Build self-collision-filtered G1 USD asset")
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--expect-filtered", type=int, default=293)
    parser.add_argument("--expect-active", type=int, default=1085)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    app_launcher = AppLauncher(args)
    nf, na = build_selfcol_filtered_g1_usd(args.src, args.dst)
    print(f"[selfcol_utils] Built {args.dst}: filtered_pairs={nf} | active_interlimb_pairs={na}", flush=True)
    if args.expect_filtered > 0:
        assert nf == args.expect_filtered, f"Expected filtered_pairs={args.expect_filtered}, got {nf}"
    if args.expect_active > 0:
        assert na == args.expect_active, f"Expected active_interlimb_pairs={args.expect_active}, got {na}"
    os._exit(0)
