#!/usr/bin/env bash
# Reproducible, commit-pinned external asset bootstrap for Rusty Valve Heavy-Industry Skills.
# Zero third-party URDF/USD meshes are stored in git; all upstream repositories are fetched at
# immutable 40-character commit hashes and verified against expected joint/collision counts.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ASSETS_DIR="${RV_ASSETS_DIR:-${REPO_ROOT}/assets}"

# Immutable upstream commit pins (verified 2026-12-18)
UNITREE_ROS_COMMIT="42af0795621533717003885bdcbe1c88266a1ce4"
RUSTY_VALVE_MODELS_REV="07d642a5c5cf4596b4f9a488d8eed89c4a4a7ca4"
CHEMSCAPE_REV="190dc8818f9d29f8503130ed97fe18b5e32ecced"

# Auto-locate Isaac Lab launcher if ISAACLAB_SH is not explicitly exported
if [ -z "${ISAACLAB_SH:-}" ]; then
  for cand in "${HOME}/isaaclab/isaaclab.sh" "/isaac-sim/../isaaclab/isaaclab.sh" $(find / -maxdepth 3 -name "isaaclab.sh" 2>/dev/null); do
    if [ -x "${cand}" ]; then
      ISAACLAB_SH="${cand}"
      break
    fi
  done
fi
if [ -z "${ISAACLAB_SH:-}" ] || [ ! -x "${ISAACLAB_SH}" ]; then
  echo "[ERROR] Could not locate executable isaaclab.sh. Export ISAACLAB_SH=/path/to/isaaclab.sh and retry."
  exit 1
fi

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

echo "================================================================"
echo "[bootstrap_assets] REPO_ROOT          = ${REPO_ROOT}"
echo "[bootstrap_assets] ASSETS_DIR         = ${ASSETS_DIR}"
echo "[bootstrap_assets] ISAACLAB_SH        = ${ISAACLAB_SH}"
echo "[bootstrap_assets] UNITREE_ROS_COMMIT = ${UNITREE_ROS_COMMIT}"
echo "[bootstrap_assets] VALVE_MODELS_REV   = ${RUSTY_VALVE_MODELS_REV}"
echo "================================================================"

mkdir -p "${ASSETS_DIR}"

# 1. Fetch official BSD-3-Clause Unitree G1 29-DoF + Dex3-1 URDF at exact pinned commit
URDF_REL="robots/g1_description/g1_29dof_with_hand_rev_1_0.urdf"
UROS_DIR="${ASSETS_DIR}/unitree_ros"
NEED_CLONE=1
if [ -f "${UROS_DIR}/${URDF_REL}" ] && [ -d "${UROS_DIR}/.git" ]; then
  CUR_SHA="$(git -C "${UROS_DIR}" rev-parse HEAD 2>/dev/null || true)"
  if [ "${CUR_SHA}" = "${UNITREE_ROS_COMMIT}" ]; then
    echo "[1/4] unitree_ros already at pinned commit ${UNITREE_ROS_COMMIT}."
    NEED_CLONE=0
  fi
fi
if [ "${NEED_CLONE}" -eq 1 ]; then
  echo "[1/4] Fetching unitreerobotics/unitree_ros @ ${UNITREE_ROS_COMMIT} ..."
  rm -rf "${UROS_DIR}"
  mkdir -p "${UROS_DIR}"
  git -C "${UROS_DIR}" init -q
  git -C "${UROS_DIR}" remote add origin https://github.com/unitreerobotics/unitree_ros.git
  git -C "${UROS_DIR}" fetch --depth 1 origin "${UNITREE_ROS_COMMIT}"
  git -C "${UROS_DIR}" checkout -q FETCH_HEAD
fi

# 2. Convert official URDF -> USD (43 joints verified) & build 1,085-pair self-collision USD
G1_USD="${ASSETS_DIR}/g1_29dof_dex3_usd/g1_29dof_with_hand_rev_1_0.usd"
G1_SELFCOL_USD="${ASSETS_DIR}/g1_29dof_dex3_usd/g1_29dof_with_hand_selfcol.usd"
if [ ! -f "${G1_USD}" ]; then
  echo "[2/4] Converting G1 URDF -> Isaac Sim USD (43 joints)..."
  "${ISAACLAB_SH}" -p "${REPO_ROOT}/rv_heavy_skills/physics/inspect_g1_29dof.py" --assets-dir "${ASSETS_DIR}"
else
  echo "[2/4] G1 USD already present: ${G1_USD}"
fi

echo "[2b/4] Building self-collision filtered G1 USD (filtered=293, active_interlimb_pairs=1085)..."
"${ISAACLAB_SH}" -p "${REPO_ROOT}/rv_heavy_skills/physics/selfcol_utils.py" \
  --src "${G1_USD}" --dst "${G1_SELFCOL_USD}" --expect-filtered 293 --expect-active 1085

# 3. Download pinned Rusty Valve industrial valve models (& optional Chemscape workshop USD)
echo "[3/4] Downloading pinned Rusty Valve models @ ${RUSTY_VALVE_MODELS_REV} ..."
"${ISAACLAB_SH}" -p -c "import huggingface_hub" >/dev/null 2>&1 || "${ISAACLAB_SH}" -p -m pip install -q huggingface_hub
"${ISAACLAB_SH}" -p - <<PYEOF
import os, shutil
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

assets = Path("${ASSETS_DIR}")
valve_rev = "${RUSTY_VALVE_MODELS_REV}"
chem_rev = "${CHEMSCAPE_REV}"

for valve_id in ("bray-7000-dn025-npt-lever", "bray-7100-dn050-npt-ftg42l"):
    dst = assets / valve_id
    snapshot_download(
        repo_id="rusty-valve/valve-models",
        repo_type="dataset",
        revision=valve_rev,
        allow_patterns=[f"{valve_id}/*"],
        local_dir=str(assets),
    )
    assert (dst / "valve.usd").is_file(), f"Missing {dst / 'valve.usd'}"
    assert (dst / "params.json").is_file(), f"Missing {dst / 'params.json'}"
    print(f"  [OK] {valve_id} @ {valve_rev[:12]}")

if os.environ.get("RV_SKIP_WORKSHOP_USD", "0") != "1":
    plant_dst = assets / "plant_isaac.usd"
    if not plant_dst.is_file():
        p_cached = hf_hub_download(
            repo_id="CC199398/Chemscape",
            repo_type="dataset",
            revision=chem_rev,
            filename="scenes/001_resin_purification_pilot/plant_isaac.usd",
        )
        shutil.copy2(p_cached, plant_dst)
        print(f"  [OK] plant_isaac.usd @ {chem_rev[:12]}")
PYEOF

# 4. Run 200 Hz 42:1 worm-gear passive self-lock physics unit test & verify complete manifest
echo "[4/4] Running passive Coulomb & 42:1 worm-gear self-lock unit test..."
"${ISAACLAB_SH}" -p "${REPO_ROOT}/rv_heavy_skills/physics/gear_resistance.py" --assets-dir "${ASSETS_DIR}"

for req in \
  "${REPO_ROOT}/init_banks/grasp_init_bank_A.pt" \
  "${REPO_ROOT}/init_banks/grasp_init_bank_B.pt" \
  "${REPO_ROOT}/init_banks/walk_arrival_bank.pt" \
  "${REPO_ROOT}/init_banks/task1_5_grasp_pocket_report.json" \
  "${G1_USD}" \
  "${G1_SELFCOL_USD}" \
  "${ASSETS_DIR}/bray-7000-dn025-npt-lever/valve.usd" \
  "${ASSETS_DIR}/bray-7000-dn025-npt-lever/params.json" \
  "${ASSETS_DIR}/bray-7100-dn050-npt-ftg42l/valve.usd" \
  "${ASSETS_DIR}/bray-7100-dn050-npt-ftg42l/params.json"
do
  if [ ! -f "${req}" ]; then
    echo "[ERROR] Missing required asset: ${req}"
    exit 1
  fi
done
echo "[bootstrap_assets] ALL PINNED ASSETS & PHYSICS ASSERTS VERIFIED!"
