"""Exact connected-component workshop valve cleanup & realistic industrial transition/housing visuals.

Fixes BOTH visual realism / clipping defects reported on Chemscape 001 workshop renders WITHOUT
altering any RL physics colliders or requiring retraining of Task A / Task B weights:

1. Task A (`V-T007` on `PL_D00701`, world pos `(13.714, 4.200, 1.196)`):
   - Hides `PL_D00701/Mesh_lever_grip` (eliminates the frozen second blue handle sticking up to z=1.371 m!)
     and `PL_D00701/Mesh_valve_body` cleanly.
   - Removes ONLY the 3 exact connected components of the old steel lever arm, boss & stem from
     `PL_D00701/Mesh_ss` — preserving BOTH companion flanges, BOTH gaskets & ALL 24 bolts/nuts with
     ZERO ragged triangle spikes!
   - Adds two smooth lathe-revolved Class 150 Stainless-Steel Flange-to-NPT Transition Spools
     (`z in [1.1306, 1.1640]` and `[1.2280, 1.2606]`), clamped flush between the existing gaskets and
     bolt nuts and screwing directly into `bray-7000-dn025-npt-lever`'s NPT ends (ZERO floating gap!).
   - Adds realistic chamfered metallic collar/end-cap trim rings onto the 40 cm cheater bar (pure visual).

2. Task B (`V-T1` on `PL_A00101`, world pos `(5.0525, 8.150, 0.760)`):
   - Hides `PL_A00101/Mesh_lever_grip` and `PL_A00101/Mesh_valve_body`.
   - Removes ALL 7 old V-T1 valve/flange/lever connected components from `PL_A00101/Mesh_ss` (including the
     old horizontal flat steel lever arm at `z in [0.841, 0.859]` that was protruding under the gearbox!),
     ALL 24 old flange bolts/nuts from `PL_A00101/Mesh_bolt`, and BOTH old gaskets from `PL_A00101/Mesh_gasket`.
   - Replaces the stepped 3-cylinder staircase with two smooth lathe-revolved Stainless-Steel Conical
     DN50xDN25 Reducers + Weld Rings + NPT Coupling Collars mating flush between `PL_A00101` DN25 pipe
     (`|x_rel| = 0.1205 m`, `R = 0.0167 m`) and `bray-7100-dn050-npt-ftg42l` (`|x_rel| = 0.0710 m`, `R = 0.037 m`).
   - Adds non-colliding cast-iron industrial worm-gear exterior detail onto `/World/envs/env_0/Valve_DN50/Housing`:
     rounded rear worm-sector housing, cast-iron worm barrel + bolted flanged input bearing boss & tapered
     shaft gland sleeve (`y in [-0.118, -0.056]`, completely behind robot fingertip clearance envelope!),
     and a brushed-steel bezel around the rotating top position indicator dial so the handwheel visibly
     mounts into a real industrial gearbox rather than floating like a steering wheel on a thin stick.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Callable
import numpy as np


VT007_WORLD_XYZ = (13.714, 4.200, 1.196)
VT1_WORLD_XYZ = (5.0525, 8.1500, 0.760)


def filter_connected_components_arrays(
    pts: np.ndarray,
    cnts: np.ndarray,
    idxs: np.ndarray,
    origin_xyz: tuple[float, float, float],
    drop_predicate: Callable[[dict], bool],
    quant_mm: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Pure-NumPy exact connected-component triangle filter (shared by USD runtime & offline verification).

    Groups faces sharing vertices (within `quant_mm`) into whole connected mechanical sub-parts and
    drops entire sub-parts matching `drop_predicate(bbox_rel)` so zero partial/ragged triangles ever remain.

    Returns:
        (kept_cnts, kept_idxs, n_components_dropped, n_faces_dropped)
    """
    if len(pts) == 0 or len(cnts) == 0:
        return cnts, idxs, 0, 0

    scale = 1000.0 / float(quant_mm)
    qmap: dict[tuple[int, int, int], int] = {}
    v2q = np.empty((len(pts),), dtype=np.int64)
    for i, (x, y, z) in enumerate(pts):
        key = (int(round(float(x) * scale)), int(round(float(y) * scale)), int(round(float(z) * scale)))
        qid = qmap.get(key)
        if qid is None:
            qid = len(qmap)
            qmap[key] = qid
        v2q[i] = qid

    faces: list[np.ndarray] = []
    q2faces: dict[int, list[int]] = defaultdict(list)
    pos = 0
    for fi, c in enumerate(cnts):
        ci = int(c)
        f = idxs[pos : pos + ci]
        pos += ci
        faces.append(f)
        for v in f:
            q2faces[int(v2q[int(v)])].append(fi)

    n_faces = len(faces)
    visited = [False] * n_faces
    keep_mask = [True] * n_faces
    ox, oy, oz = origin_xyz
    dropped_comps = 0
    dropped_faces = 0

    for fi in range(n_faces):
        if visited[fi]:
            continue
        q = deque([fi])
        visited[fi] = True
        cfaces: list[int] = []
        vset: set[int] = set()
        while q:
            u = q.popleft()
            cfaces.append(u)
            for v in faces[u]:
                vi = int(v)
                vset.add(vi)
                for nb in q2faces[int(v2q[vi])]:
                    if not visited[nb]:
                        visited[nb] = True
                        q.append(nb)
        cpts = pts[list(vset)]
        bbox = {
            "n_faces": len(cfaces),
            "xmin": float(cpts[:, 0].min()) - ox,
            "xmax": float(cpts[:, 0].max()) - ox,
            "ymin": float(cpts[:, 1].min()) - oy,
            "ymax": float(cpts[:, 1].max()) - oy,
            "zmin": float(cpts[:, 2].min()) - oz,
            "zmax": float(cpts[:, 2].max()) - oz,
            "zmin_w": float(cpts[:, 2].min()),
            "zmax_w": float(cpts[:, 2].max()),
        }
        if drop_predicate(bbox):
            dropped_comps += 1
            dropped_faces += len(cfaces)
            for u in cfaces:
                keep_mask[u] = False

    if dropped_faces == 0:
        return cnts, idxs, 0, 0

    kept_cnts_list = [int(cnts[i]) for i in range(n_faces) if keep_mask[i]]
    kept_idxs_list = [faces[i] for i in range(n_faces) if keep_mask[i]]
    kept_cnts = np.asarray(kept_cnts_list, dtype=np.int32)
    kept_idxs = np.concatenate(kept_idxs_list).astype(np.int32) if kept_idxs_list else np.zeros((0,), dtype=np.int32)
    return kept_cnts, kept_idxs, dropped_comps, dropped_faces


def vt007_ss_drop_predicate(b: dict) -> bool:
    """Drop ONLY the 3 old V-T007 steel lever/boss/stem components from PL_D00701/Mesh_ss.

    Leaves both pipe runs, weld-neck tapers, companion flanges, gaskets & bolts 100% untouched!
    Exact verified components in plant_isaac.usd:
      - lever arm:  n=12,  X_rel=[+0.081, +0.099], Y_rel=[-0.002, +0.002], Z_w=[1.1756, 1.3606]
      - lever boss: n=36,  X_rel=[+0.074, +0.086], Y_rel=[-0.009, +0.009], Z_w=[1.1853, 1.2059]
      - valve stem: n=120, X_rel=[+0.054, +0.076], Y_rel=[-0.010, +0.010], Z_w=[1.1859, 1.2053]
    """
    return (
        b["xmin"] > 0.048
        and b["xmax"] < 0.160
        and abs(b["ymin"]) < 0.050
        and abs(b["ymax"]) < 0.050
        and b["zmin_w"] > 1.140
        and b["zmax_w"] < 1.420
    )


def vt1_ss_drop_predicate(b: dict) -> bool:
    """Drop ALL 7 old V-T1 valve/flange/lever components from PL_A00101/Mesh_ss.

    Exact verified components in plant_isaac.usd:
      - old horizontal lever arm: n=12,  X_rel=[-0.020, +0.165], Z_w=[0.841, 0.859]
      - old lever boss & stem:    n=36/120, X_rel=[-0.011, +0.011], Z_w=[0.814, 0.846]
      - old companion flanges:    n=240, X_rel=[-0.081, -0.066] & [+0.066, +0.081]
      - old weld-neck tapers:     n=56,  X_rel=[-0.121, -0.080] & [+0.080, +0.121]
    Leaves upstream pipe (X_rel=[-0.436, -0.1205]) and downstream pipe (X_rel=[+0.1205, +0.729]) 100% intact!
    """
    in_y = abs(b["ymin"]) < 0.080 and abs(b["ymax"]) < 0.080
    is_old_flange_or_neck = b["xmin"] > -0.125 and b["xmax"] < 0.125 and b["zmin_w"] > 0.680 and b["zmax_w"] < 0.870
    is_old_lever_arm = b["xmin"] > -0.040 and b["xmax"] < 0.220 and b["zmin_w"] > 0.805 and b["zmax_w"] < 0.900
    return in_y and (is_old_flange_or_neck or is_old_lever_arm)


def vt1_bolt_gasket_drop_predicate(b: dict) -> bool:
    """Drop all 24 old V-T1 flange bolts/nuts & both old gaskets from PL_A00101."""
    return (
        b["xmin"] > -0.115
        and b["xmax"] < 0.115
        and abs(b["ymin"]) < 0.080
        and abs(b["ymax"]) < 0.080
        and b["zmin_w"] > 0.680
        and b["zmax_w"] < 0.840
    )


def build_lathe_geometry(
    profile: list[tuple[float, float]],
    axis: str = "Z",
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    n_seg: int = 32,
    cap_ends: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a triangle mesh by revolving `(axial_coord, radius)` profile around `axis` ('X','Y','Z')."""
    pts: list[tuple[float, float, float]] = []
    tris: list[tuple[int, int, int]] = []
    cx, cy, cz = center
    angles = [2.0 * math.pi * k / n_seg for k in range(n_seg)]
    ca = [math.cos(a) for a in angles]
    sa = [math.sin(a) for a in angles]

    def _to_xyz(ax: float, r: float, k: int) -> tuple[float, float, float]:
        u, v = r * ca[k], r * sa[k]
        if axis == "Z":
            return (cx + u, cy + v, cz + ax)
        if axis == "X":
            return (cx + ax, cy + u, cz + v)
        if axis == "Y":
            return (cx + u, cy + ax, cz + v)
        raise ValueError(f"Unsupported axis: {axis}")

    ring_starts: list[int] = []
    for ax, r in profile:
        ring_starts.append(len(pts))
        for k in range(n_seg):
            pts.append(_to_xyz(ax, r, k))

    for ri in range(len(profile) - 1):
        r0 = ring_starts[ri]
        r1 = ring_starts[ri + 1]
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            a, b, c, d = r0 + k, r0 + kn, r1 + kn, r1 + k
            tris.append((a, b, c))
            tris.append((a, c, d))

    # End caps (only when requested and end radius > 1e-4)
    if cap_ends and profile[0][1] > 1e-4:
        c0_idx = len(pts)
        pts.append(_to_xyz(profile[0][0], 0.0, 0))
        r0 = ring_starts[0]
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            tris.append((c0_idx, r0 + kn, r0 + k))
    if cap_ends and profile[-1][1] > 1e-4:
        c1_idx = len(pts)
        pts.append(_to_xyz(profile[-1][0], 0.0, 0))
        r1 = ring_starts[-1]
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            tris.append((c1_idx, r1 + k, r1 + kn))

    pts_arr = np.asarray(pts, dtype=np.float32)
    idxs_arr = np.asarray(tris, dtype=np.int32).reshape(-1)
    cnts_arr = np.full((len(tris),), 3, dtype=np.int32)
    return pts_arr, cnts_arr, idxs_arr


def _define_pbr_mat(stage, path: str, rgb: tuple[float, float, float], metallic: float, roughness: float):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/PBR")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _define_lathe_mesh(
    stage,
    prim_path: str,
    profile: list[tuple[float, float]],
    axis: str,
    center: tuple[float, float, float],
    mat,
    n_seg: int = 32,
    cap_ends: bool = True,
):
    from pxr import UsdGeom, UsdShade

    pts, cnts, idxs = build_lathe_geometry(profile, axis=axis, center=center, n_seg=n_seg, cap_ends=cap_ends)
    m = UsdGeom.Mesh.Define(stage, prim_path)
    m.GetPointsAttr().Set([tuple(map(float, p)) for p in pts])
    m.GetFaceVertexCountsAttr().Set(cnts.tolist())
    m.GetFaceVertexIndicesAttr().Set(idxs.tolist())
    m.GetSubdivisionSchemeAttr().Set("none")
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    return m


def _prune_usd_mesh_components(
    mesh_prim,
    origin_xyz: tuple[float, float, float],
    drop_predicate: Callable[[dict], bool],
) -> tuple[int, int]:
    from pxr import UsdGeom

    m = UsdGeom.Mesh(mesh_prim)
    raw_pts = m.GetPointsAttr().Get()
    raw_cnts = m.GetFaceVertexCountsAttr().Get()
    raw_idxs = m.GetFaceVertexIndicesAttr().Get()
    if not raw_pts or not raw_cnts or not raw_idxs:
        return 0, 0
    pts = np.asarray(raw_pts, dtype=np.float64)
    cnts = np.asarray(raw_cnts, dtype=np.int32)
    idxs = np.asarray(raw_idxs, dtype=np.int32)
    kept_cnts, kept_idxs, n_comp, n_faces = filter_connected_components_arrays(
        pts, cnts, idxs, origin_xyz, drop_predicate
    )
    if n_faces > 0:
        m.GetFaceVertexCountsAttr().Set(kept_cnts.tolist())
        m.GetFaceVertexIndicesAttr().Set(kept_idxs.tolist())
    return n_comp, n_faces


def cleanup_task_a_workshop_visual(stage, workshop_root: str = "/World/WorkshopVisual") -> dict:
    """Cleanly remove V-T007's old second blue handle & steel lever and add bolted Flange-to-NPT spools!

    Assumes `workshop_root` is translated by `(-13.714, -4.200, 0.0)` so V-T007 sits at `(0, 0, 1.196)` in world.
    """
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    stats = {"hidden_prims": [], "pruned_components": 0, "pruned_faces": 0}
    for p in stage.Traverse():
        ps = str(p.GetPath())
        if not ps.startswith(workshop_root):
            continue
        if "V_T007" in ps or "Valve_V_T007" in ps:
            UsdGeom.Imageable(p).MakeInvisible()
            stats["hidden_prims"].append(ps)
        if "PL_D00701" in ps and p.IsA(UsdGeom.Mesh):
            name = p.GetName()
            if name in ("Mesh_lever_grip", "Mesh_valve_body"):
                UsdGeom.Imageable(p).MakeInvisible()
                stats["hidden_prims"].append(ps)
            elif name == "Mesh_ss":
                nc, nf = _prune_usd_mesh_components(p, VT007_WORLD_XYZ, vt007_ss_drop_predicate)
                stats["pruned_components"] += nc
                stats["pruned_faces"] += nf
        if p.HasAPI(UsdPhysics.CollisionAPI):
            p.RemoveAPI(UsdPhysics.CollisionAPI)
        if p.HasAPI(UsdPhysics.MeshCollisionAPI):
            p.RemoveAPI(UsdPhysics.MeshCollisionAPI)
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            p.RemoveAPI(UsdPhysics.RigidBodyAPI)

    # Add two machined SS304 Class 150 Flange-to-NPT Transition Spools clamping cleanly between existing
    # black gaskets (z=1.1306 / 1.2606) and hex nuts (z=1.1464 / 1.2448) and threading directly into bray-7000!
    spool_root = "/World/VT007_FlangeTransitionVisual"
    UsdGeom.Xform.Define(stage, spool_root)
    mat_ss = _define_pbr_mat(stage, f"{spool_root}/Mat_SS304_Machined", (0.72, 0.75, 0.79), 0.86, 0.27)
    mat_npt = _define_pbr_mat(stage, f"{spool_root}/Mat_NPT_DarkSteel", (0.48, 0.51, 0.55), 0.84, 0.36)

    # Lower spool: flange disc z=[1.1306, 1.1464] (R=0.054), weld hub z=[1.1464, 1.1515] (R=0.025->0.021),
    # male NPT spigot z=[1.150, 1.164] (R=0.0175) screwing 14 mm into bray-7000 bottom NPT end (z=1.150).
    lower_flange_prof = [
        (1.1304, 0.0465),
        (1.1312, 0.0540),
        (1.1456, 0.0540),
        (1.1464, 0.0532),
        (1.1464, 0.0265),
        (1.1495, 0.0235),
        (1.1512, 0.0205),
    ]
    _define_lathe_mesh(stage, f"{spool_root}/LowerFlangeHub", lower_flange_prof, "Z", (0.0, 0.0, 0.0), mat_ss, n_seg=40)
    _define_lathe_mesh(
        stage, f"{spool_root}/LowerNptSpigot", [(1.1495, 0.0178), (1.1640, 0.0172)], "Z", (0.0, 0.0, 0.0), mat_npt, n_seg=24
    )

    # Upper spool: exact mirror image z=[1.2280, 1.2606]
    upper_flange_prof = [
        (1.2408, 0.0205),
        (1.2425, 0.0235),
        (1.2456, 0.0265),
        (1.2456, 0.0532),
        (1.2464, 0.0540),
        (1.2600, 0.0540),
        (1.2608, 0.0465),
    ]
    _define_lathe_mesh(stage, f"{spool_root}/UpperFlangeHub", upper_flange_prof, "Z", (0.0, 0.0, 0.0), mat_ss, n_seg=40)
    _define_lathe_mesh(
        stage, f"{spool_root}/UpperNptSpigot", [(1.2280, 0.0172), (1.2425, 0.0178)], "Z", (0.0, 0.0, 0.0), mat_npt, n_seg=24
    )

    # Purely visual metallic trim on Task A's cheater bar (machined chamfered steel cap + reinforcing bands;
    # leaves physical CollisionAPI cylinders Collar & Grip 100% unchanged!)
    cheater_root = "/World/envs/env_0/Valve_DN25/Rotor/CheaterBar"
    if stage.GetPrimAtPath(cheater_root).IsValid():
        mat_cap = _define_pbr_mat(stage, f"{spool_root}/Mat_CheaterSteelTrim", (0.12, 0.24, 0.42), 0.72, 0.24)
        cap_prof = [(0.474, 0.0142), (0.480, 0.0148), (0.484, 0.0125)]
        _define_lathe_mesh(stage, f"{cheater_root}/EndCapVisual", cap_prof, "X", (0.0, 0.0, 0.084), mat_cap, n_seg=24)
        ring_prof = [(0.070, 0.0145), (0.0725, 0.0172), (0.0915, 0.0172), (0.094, 0.0145)]
        _define_lathe_mesh(stage, f"{cheater_root}/CollarBevelVisual", ring_prof, "X", (0.0, 0.0, 0.084), mat_cap, n_seg=24)

    return stats


def cleanup_task_b_workshop_visual(
    stage,
    workshop_root: str = "/World/WorkshopVisual",
    valve_root: str = "/World/envs/env_0/Valve_DN50",
) -> dict:
    """Cleanly remove ALL V-T1 old lever/flange/bolt/gasket leftovers, add smooth conical reducers,
    and upgrade FTG42L gearbox exterior with industrial worm-shaft bearing housing (zero physics change!).

    Assumes `workshop_root` is translated by `(-5.0525, -8.1500, 0.0)` so V-T1 sits at `(0, 0, 0.760)` in world.
    """
    from pxr import Gf, UsdGeom, UsdPhysics

    stats = {"hidden_prims": [], "pruned_components": 0, "pruned_faces": 0}
    for p in stage.Traverse():
        ps = str(p.GetPath())
        if not ps.startswith(workshop_root):
            continue
        # Hide duplicate static DN50 valve AND old stepped 3-cylinder staircase from plant_isaac_vt1_dn50.usd
        if any(k in ps for k in ("Valve_V_T1_DN50", "Valve_V_T1", "VT1_DN50_Transition")):
            UsdGeom.Imageable(p).MakeInvisible()
            stats["hidden_prims"].append(ps)
        if "PL_A00101" in ps and p.IsA(UsdGeom.Mesh):
            name = p.GetName()
            if name in ("Mesh_lever_grip", "Mesh_valve_body"):
                UsdGeom.Imageable(p).MakeInvisible()
                stats["hidden_prims"].append(ps)
            elif name == "Mesh_ss":
                nc, nf = _prune_usd_mesh_components(p, VT1_WORLD_XYZ, vt1_ss_drop_predicate)
                stats["pruned_components"] += nc
                stats["pruned_faces"] += nf
            elif name in ("Mesh_bolt", "Mesh_gasket"):
                nc, nf = _prune_usd_mesh_components(p, VT1_WORLD_XYZ, vt1_bolt_gasket_drop_predicate)
                stats["pruned_components"] += nc
                stats["pruned_faces"] += nf
        if p.HasAPI(UsdPhysics.CollisionAPI):
            p.RemoveAPI(UsdPhysics.CollisionAPI)
        if p.HasAPI(UsdPhysics.MeshCollisionAPI):
            p.RemoveAPI(UsdPhysics.MeshCollisionAPI)
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            p.RemoveAPI(UsdPhysics.RigidBodyAPI)

    # 1. Smooth SS304 Conical DN50xDN25 Reducers + Weld Rings + NPT Union Collars connecting PL_A00101
    #    DN25 pipe (|x|=0.1205, R=0.0167) cleanly into bray-7100-dn050-npt-ftg42l (|x|=0.0710, R=0.037)!
    trans_root = "/World/VT1_IndustrialTransitionVisual"
    UsdGeom.Xform.Define(stage, trans_root)
    mat_ss = _define_pbr_mat(stage, f"{trans_root}/Mat_SS304_Conical", (0.74, 0.77, 0.81), 0.86, 0.26)
    mat_npt = _define_pbr_mat(stage, f"{trans_root}/Mat_NPT_Coupling", (0.50, 0.54, 0.58), 0.84, 0.34)

    for side_name, sgn in (("UpstreamConicalReducer", -1.0), ("DownstreamConicalReducer", +1.0)):
        # Profile along +X then mirrored by sgn (always ordered monotonically for outward normals)
        pts_half = [
            (0.0650, 0.0285),  # male NPT spigot inside DN50 bore
            (0.0710, 0.0330),  # flush against DN50 NPT shoulder
            (0.0790, 0.0345),  # machined union collar
            (0.0820, 0.0320),  # bevel into concentric cone
            (0.1140, 0.0182),  # smooth conical reducer taper
            (0.1190, 0.0188),  # orbital weld ring
            (0.1225, 0.0169),  # seamless lap over DN25 pipe OD=0.0167
        ]
        prof = [(sgn * x, r) for x, r in (pts_half if sgn > 0 else reversed(pts_half))]
        _define_lathe_mesh(stage, f"{trans_root}/{side_name}", prof, "X", (0.0, 0.0, 0.760), mat_ss, n_seg=36)
        # Union hex-like dark steel collar ring right at valve end face
        c_half = [(0.0712, 0.0358), (0.0785, 0.0358)]
        c_prof = [(sgn * x, r) for x, r in (c_half if sgn > 0 else reversed(c_half))]
        _define_lathe_mesh(stage, f"{trans_root}/{side_name}_Collar", c_prof, "X", (0.0, 0.0, 0.760), mat_npt, n_seg=8)

    # 2. Industrial cast-iron worm-gear exterior detail on Valve_DN50/Housing (purely visual, ZERO CollisionAPI!)
    #    Coordinates are in Valve_DN50 local frame (origin at (0, 0, 0.760)):
    #      gearbox housing: X in [-0.0597, +0.0825], Y in [-0.0580, +0.0580], Z in [+0.1210, +0.1780]
    #      input shaft axis: X = +0.0525, Z = +0.1495, Y in [-0.1750, -0.0490] (wheel center at Y = -0.209)
    #      Safe visual bearing housing spans Y in [-0.116, -0.056] -> leaves 59 mm shaft gap to hub & 93 mm to wheel rim!
    housing_path = f"{valve_root}/Housing"
    if stage.GetPrimAtPath(housing_path).IsValid():
        vis_root = f"{housing_path}/IndustrialGearboxVisual"
        UsdGeom.Xform.Define(stage, vis_root)
        mat_cast = _define_pbr_mat(stage, f"{vis_root}/Mat_CastIronGear", (0.08, 0.11, 0.15), 0.48, 0.42)
        mat_gland = _define_pbr_mat(stage, f"{vis_root}/Mat_SteelGland", (0.64, 0.68, 0.72), 0.88, 0.25)
        mat_seal = _define_pbr_mat(stage, f"{vis_root}/Mat_SealRubber", (0.04, 0.05, 0.06), 0.05, 0.75)
        mat_bezel = _define_pbr_mat(stage, f"{vis_root}/Mat_TechBlueBezel", (0.05, 0.36, 0.76), 0.45, 0.30)

        # (a) Rounded cast-iron rear worm-sector housing dome wrapping the sharp left/rear corners of the box
        dome_prof = [
            (0.1215, 0.0585),
            (0.1240, 0.0615),
            (0.1715, 0.0615),
            (0.1745, 0.0595),
            (0.1775, 0.0575),
        ]
        _define_lathe_mesh(stage, f"{vis_root}/SectorHousingDome", dome_prof, "Z", (0.0, 0.0, 0.0), mat_cast, n_seg=36)

        # (b) Cast-iron worm shaft barrel + bolted flanged input bearing boss extending along -Y to Y=-0.116
        #     (visually connects the handwheel shaft solidly into the gearbox housing!)
        boss_prof = [
            (-0.1160, 0.0112),  # dust seal lip hugging Ø15 mm (R=0.0075) rotating shaft
            (-0.1120, 0.0138),  # machined seal collar
            (-0.0980, 0.0155),  # tapered bearing neck
            (-0.0940, 0.0205),  # cast-iron bearing barrel step
            (-0.0700, 0.0218),  # ribbed worm bearing housing
            (-0.0675, 0.0278),  # bolted mounting flange face
            (-0.0570, 0.0278),  # flush against gearbox front wall Y=-0.058
            (+0.0580, 0.0265),  # integral cast worm barrel through gearbox side
            (+0.0645, 0.0245),  # rear worm end-cap
            (+0.0665, 0.0160),  # end-cap plug
        ]
        _define_lathe_mesh(
            stage, f"{vis_root}/WormShaftBearingHousing", boss_prof, "Y", (0.0525, 0.0, 0.1495), mat_cast, n_seg=32
        )

        # (c) Machined stainless bearing gland collar + black rubber dust seal right where shaft exits
        gland_prof = [(-0.1140, 0.0148), (-0.1000, 0.0164)]
        _define_lathe_mesh(
            stage, f"{vis_root}/BearingGlandNut", gland_prof, "Y", (0.0525, 0.0, 0.1495), mat_gland, n_seg=6
        )
        seal_prof = [(-0.1185, 0.0095), (-0.1155, 0.0124), (-0.1135, 0.0124)]
        _define_lathe_mesh(
            stage, f"{vis_root}/ShaftDustSeal", seal_prof, "Y", (0.0525, 0.0, 0.1495), mat_seal, n_seg=24
        )

        # (d) 4 hex flange bolts clamping the bearing housing onto the gearbox front wall
        for b_idx, (dx, dz) in enumerate(((+0.018, +0.018), (-0.018, +0.018), (+0.018, -0.018), (-0.018, -0.018))):
            bolt = UsdGeom.Cylinder.Define(stage, f"{vis_root}/BearingBolt_{b_idx}")
            bolt.GetRadiusAttr().Set(0.0036)
            bolt.GetHeightAttr().Set(0.0075)
            bolt.GetAxisAttr().Set("Y")
            bxf = UsdGeom.Xformable(bolt)
            bxf.ClearXformOpOrder()
            bxf.AddTranslateOp().Set(Gf.Vec3d(0.0525 + dx, -0.0705, 0.1495 + dz))
            UsdGeom.Imageable(bolt.GetPrim())
            from pxr import UsdShade
            UsdShade.MaterialBindingAPI.Apply(bolt.GetPrim()).Bind(mat_gland)

        # (e) Hollow tech-blue anodized indicator dial bezel ring encircling the real rotating position disk (Z=0.1783)
        bezel_prof = [
            (0.1778, 0.0278),
            (0.1780, 0.0328),
            (0.1806, 0.0328),
            (0.1806, 0.0278),
            (0.1778, 0.0278),
        ]
        _define_lathe_mesh(
            stage, f"{vis_root}/IndicatorDialBezel", bezel_prof, "Z", (0.0, 0.0, 0.0), mat_bezel, n_seg=32, cap_ends=False
        )

    return stats
