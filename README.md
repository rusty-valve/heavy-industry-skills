# Rusty Valve — Heavy-Industry Humanoid Skills (`v1.0.0`)

<p align="center">
  <img src="docs/media/hero_banner.jpg" alt="Rusty Valve Heavy-Industry Humanoid Valve Manipulation Skills" width="100%"/>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-0A66C2.svg" alt="License: Apache-2.0"/></a>
  <a href="https://github.com/rusty-valve/heavy-industry-skills/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/Release-v1.0.0-0288D1.svg" alt="Release v1.0.0"/></a>
  <a href="https://developer.nvidia.com/isaac/sim"><img src="https://img.shields.io/badge/Isaac_Sim_4.5-Isaac_Lab_2.1.0-1E88E5.svg" alt="Isaac Lab 2.1.0"/></a>
  <a href="https://huggingface.co/datasets/rusty-valve/valve-models"><img src="https://img.shields.io/badge/Valve_Models-rusty--valve-0277BD.svg" alt="Rusty Valve Models"/></a>
</p>

Free-floating-base whole-body RL policies for **Unitree G1 (29-DoF + Dex3-1)** operating real industrial chemical-plant valves under **breakaway stiction (`14 -> 82 N·m`)**, **200 Hz 42:1 worm-gear reverse self-locking**, and **1,085 active inter-limb PhysX hard self-collision pairs**.

> **Tier**: Sim-Only Privileged Teacher Baselines (`nvcr.io/nvidia/isaac-lab:2.1.0`, `200 Hz` physics / `50 Hz` control).

---

## Visual Demos

| **`LeverClose-DN25`** (`505 mm` Cheater-Bar) | **`WheelClose-DN50`** (`42:1` Worm Gear, `10.5` Turns) | **`ReachGrip-Rim` → Emergency Shutoff** |
| :---: | :---: | :---: |
| ![LeverClose-DN25](docs/media/lever_close_dn25.gif) | ![WheelClose-DN50](docs/media/wheel_close_dn50.gif) | ![ReachGrip-Rim Emergency Shutoff](docs/media/reach_grip_emergency.gif) |
| `0° → 90°` quarter-turn (`14 & 25 N·m`) · [1080p MP4](https://github.com/rusty-valve/heavy-industry-skills/releases/download/v1.0.0/demo_lever_close_dn25_1080p.mp4)* | Alternating bimanual relay + finger release · [1080p MP4](https://github.com/rusty-valve/heavy-industry-skills/releases/download/v1.0.0/demo_wheel_close_dn50_1080p.mp4) | Post-walk rim lock (`3.0 mm`) → leak shutoff · [1080p MP4](https://github.com/rusty-valve/heavy-industry-skills/releases/download/v1.0.0/demo_reach_and_shutoff_1080p.mp4) |

*\*Note: The `LeverClose-DN25` clip is an archived `14 N·m` workshop render from `v3.1` on the same 15 cm cheater-bar setup; re-render `v3.2` locally via `scripts/render_demo.py`.*

---

## Released Skills & 3-Seed Held-Out Benchmarks

Evaluated on **unseen `Test` poses** (`SPLIT_SEED = 20261211`, 1 independent episode/pose, `1,085`-pair self-collisions ON) across **3 seeds (`101, 202, 303`)** on frozen `v1.0.0` code (raw JSONs in [`eval_reports/`](eval_reports)).

| Skill | Checkpoint (`~1.8 MB`) | Load / Task | Completion SR | Fall | Key Telemetry | Reproducibility |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **`LeverClose-DN25`** | [`lever_dn25_v3_2_deploy.pt`](checkpoints/lever_dn25_v3_2_deploy.pt) | `14 N·m` (`Test=57`)<br>`25 N·m` (`1.8×`) | **`87.72 ± 1.43%`**<br>**`39.18 ± 2.19%`** | **`0.0%`**<br>**`0.0%`** | `0.0%` hand-hand; `1.20 s` fast close (`14 N·m`) / `3.09 s` slow close (`25 N·m`, `98.5% >= 2 s`) | **Train + Eval** (`650`-iter single cmd) |
| **`WheelClose-DN50-Std`** | [`handwheel_dn50_v2_2_deploy.pt`](checkpoints/handwheel_dn50_v2_2_deploy.pt) | `1.0×` (`41 N·m` stem)<br>`2.0×` (`82 N·m` stem) | **`96.86 ± 0.89%`**<br>`44.03 ± 3.88%` | **`2.5%`**<br>`50.9%` | `60 s` horizon; `22.3 s` median; `45.9%` env col (`1.0×`); **`98.1%` inter-hand contact** | **Eval** (clean-room verified) |
| **`WheelClose-DN50-Heavy`** | [`handwheel_dn50_v2_1_deploy.pt`](checkpoints/handwheel_dn50_v2_1_deploy.pt) | `1.0×` (`41 N·m` stem)<br>`2.0×` (`82 N·m` stem) | `94.34 ± 1.54%`<br>**`63.52 ± 4.95%`** | `4.4%`<br>**`27.7%`** | `60 s` horizon; `29.3 s` median (`2.0×`); **`99.4%` inter-hand contact** (`1.0×`) | **Eval** (clean-room verified) |
| **`ReachGrip-Rim`** | [`reach_rim_v3_deploy.pt`](checkpoints/reach_rim_v3_deploy.pt) | Real post-walk (`Test=53`) | **`96.86 ± 0.89%`** | **`0.0%`** | **`94.34%`** strict zero-col/jam; **`3.00 mm`** median rim lock (`1.56 s`), `0.0%` hand-hand | **Eval** (clean-room verified) |
| **Chained Zero-Teleport**<br>`ReachGrip-Rim → Std` | `reach_rim_v3` →<br>`handwheel_dn50_v2_2` | `2.5`-turn emergency<br>`10.5`-turn full (`1.0×`) | **`81.76 ± 0.89%`**<br>**`77.99 ± 2.35%`** | `15.1%`<br>`13.2%` | Zero teleport from `walk_arrival_bank.pt`; median shutoff **`7.27 s`** / **`24.53 s`** | **Eval** (`0.00%` seed-101 diff) |

---

## Quickstart (Clean-Room Reproduction)

**Requirements**: Linux x86_64, NVIDIA RTX GPU (Driver `535–585`), [`nvcr.io/nvidia/isaac-lab:2.1.0`](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-lab).

### 1. Fetch Pinned External Assets & Run Physics Unit Tests
Zero third-party URDF/USD meshes are stored in git. `bootstrap_assets.sh` fetches commit-pinned `unitree_ros` (`42af0795`), `rusty-valve/valve-models` (`07d642a5`), and optional `Chemscape` (`190dc881`), builds the `1,085`-pair self-collision USD, and asserts `200 Hz` worm self-locking:
```bash
(cd checkpoints && sha256sum -c SHA256SUMS.txt)
export ISAACLAB_SH=/workspace/isaaclab/isaaclab.sh
RV_SKIP_WORKSHOP_USD=1 bash scripts/bootstrap_assets.sh   # omit RV_SKIP_WORKSHOP_USD=1 for RTX workshop renders
```

### 2. Reproduce All 3-Seed `Test` Benchmarks
```bash
# LeverClose-DN25 (Test=57, 14 & 25 N*m)
${ISAACLAB_SH} -p scripts/eval_benchmark.py --task lever_dn25 --mode eval \
  --ckpt checkpoints/lever_dn25_v3_2_deploy.pt --torques 14.0,25.0 --seeds 101,202,303

# WheelClose-DN50-Std & Heavy (Test=53, unified 60 s, 1.0x & 2.0x)
${ISAACLAB_SH} -p scripts/eval_benchmark.py --task handwheel_dn50 --v22-safety --mode eval \
  --ckpt checkpoints/handwheel_dn50_v2_2_deploy.pt --scales 1.0,2.0 --episode-s 60.0 --seeds 101,202,303
${ISAACLAB_SH} -p scripts/eval_benchmark.py --task handwheel_dn50 --mode eval \
  --ckpt checkpoints/handwheel_dn50_v2_1_deploy.pt --scales 1.0,2.0 --episode-s 60.0 --seeds 101,202,303

# ReachGrip-Rim & Zero-Teleport Chained Handoff (Test=53 real post-walk states)
${ISAACLAB_SH} -p scripts/eval_benchmark.py --task reach_rim --mode eval \
  --ckpt checkpoints/reach_rim_v3_deploy.pt --seeds 101,202,303
${ISAACLAB_SH} -p scripts/eval_benchmark.py --task stage2_to_handwheel --v22-safety \
  --ckpt-reach checkpoints/reach_rim_v3_deploy.pt --ckpt checkpoints/handwheel_dn50_v2_2_deploy.pt \
  --open-turns 2.5,10.5 --scales 1.0 --seeds 101,202,303
```

### 3. Train `LeverClose-DN25` From Scratch (Single Command, ~38 min on 1× RTX 4090)
```bash
${ISAACLAB_SH} -p scripts/train_lever_dn25.py --num-envs 2048 --max-iters 650 --seed 42 --out-dir runs/lever_dn25_repro
${ISAACLAB_SH} -p scripts/eval_benchmark.py --task lever_dn25 --mode select_val --ckpt runs/lever_dn25_repro/checkpoints --out runs/lever_dn25_repro
```

---

## Known Limitations

- **Privileged Simulation Observations**: Policies observe noise-free valve-frame target vectors and valve joint angles; hardware deployment requires teacher–student visual/proprioceptive distillation.
- **Handwheel Inter-Hand Contact (Open Problem)**: `WheelClose-DN50-Std` and `Heavy` are completion-oriented baselines; `98.1%–99.4%` of 10.5-turn episodes exceed `2.0 N` wrist/hand-to-hand contact (`40–45 mm` median min distance, `252–275 N` peak).
- **Load & Speed Tradeoffs**: Use `WheelClose-DN50-Heavy` (not `Std`, which falls `50.9%`) under `2.0×` heavy corrosion. `LeverClose-DN25` closes quickly at `14 N·m` (`1.20 s`, `13.5%` env col on `left_wrist_yaw_link`), achieves slow closure (`3.09 s`) at `25 N·m`, and saturates `5 N·m` `wrist_yaw` on `25%–37%` of steps.
- **Reproducibility Scope**: All 4 weights pass isolated clean-room evaluation verification ([`clean_room_verification.json`](eval_reports/clean_room_verification.json)). Only `LeverClose-DN25` is from-scratch training-reproducible on `v1.0.0`; `WheelClose-DN50-*` and `ReachGrip-Rim` were trained prior to the `v1.0.0` freeze.

---

## License & Notices

Code and checkpoints are released under **Apache-2.0** ([`LICENSE`](LICENSE)). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for upstream BSD-3-Clause (`unitree_ros`) and Apache-2.0 (`rusty-valve/valve-models`, `Chemscape`) attributions.
