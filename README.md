# Rusty Valve — Heavy-Industry Humanoid Manipulation Skills (`v1.0.0`)

**Whole-Body Free-Base Humanoid Valve Manipulation under Real Industrial Stiction, 200 Hz 42:1 Worm-Gear Self-Locking, and 1,085-Pair Hard Self-Collisions**

[![License](https://img.shields.io/badge/License-Apache_2.0-0A66C2.svg)](LICENSE)
[![Simulator](https://img.shields.io/badge/NVIDIA-Isaac_Sim_4.5_%2F_Isaac_Lab_2.1.0-1E88E5.svg)](https://developer.nvidia.com/isaac/sim)
[![Assets](https://img.shields.io/badge/HuggingFace-rusty--valve%2Fvalve--models-0288D1.svg)](https://huggingface.co/datasets/rusty-valve/valve-models)

**Rusty Valve** trains physical-AI humanoids for **real heavy-industry process plants** rather than frictionless tabletop toys. Every environment and pretrained teacher policy in this repository enforces industrial mechanical reality on a **strictly free-floating-base** 29-DoF Unitree G1 + Dex3-1 humanoid (`43` articulated joints):

1. **Non-Linear Breakaway Stiction & Corroded Safety Margins**: Real seat breakaway torque profiles (`14.0 -> 25.0 N·m` on DN25 RPTFE ball valves; `41.0 -> 82.0 N·m` stem / `3.69 -> 7.38 N·m` handwheel on DN50 gear-operated valves).
2. **200 Hz Passive 42:1 Worm-Gear Reverse Self-Locking**: True asymmetric dry-friction drive (`26.46%` cast-iron worm efficiency) that resists active motion and instantaneously locks (`60.0 N·m`) against back-driving during hand release and re-gripping.
3. **1,085 Active Inter-Limb PhysX Hard Self-Collision Pairs + 11×11 Hand-to-Hand Force Matrix**: All non-adjacent limb/hand/torso self-collisions enabled in PhysX (`filtered=293` adjacent/concentric pairs, `active=1,085` inter-limb pairs) plus dedicated Left-Hand/Wrist $\leftrightarrow$ Right-Hand/Wrist filtered `ContactSensor`s.
4. **Real Pilot-Plant Geometry & Zero-Teleport Handoff**: `15.0 cm` bimanual cheater-bar leverage, pipe-rack obstacle colliders matching `Chemscape 001_resin_purification_pilot`, and standing post-walk pre-grasp handoff into multi-turn handwheel shutoff.

> **Scope & Honest Tier Classification**: All checkpoints in `checkpoints/` are **Sim-Only Privileged Teacher Baselines** trained and evaluated in NVIDIA Isaac Sim 4.5 / Isaac Lab 2.1.0 (`nvcr.io/nvidia/isaac-lab:2.1.0`, `200 Hz` physics, `50 Hz` PD control). Actor observations include simulation-privileged valve-frame grasp target vectors and valve joint angles; deploying to physical hardware requires teacher-student visual/proprioceptive distillation and real-robot system identification.

---

## Released Pretrained Skills & Frozen-Code 3-Seed Benchmarks

All metrics below were evaluated on **strictly held-out `Test` poses** (`SPLIT_SEED = 20261211`, 1 independent episode per unseen pose, `enabled_self_collisions = True`) across **3 evaluation seeds (`101, 202, 303`)** on the frozen `v1.0.0` codebase (raw JSONs in `eval_reports/`).

### 1. Checkpoint Manifest & Reproducibility Scope (`checkpoints/`)

| Skill Name | Slim Deploy File (`~1.8 MB`) | Obs / Critic / Act | Role | Reproducibility Scope | SHA-256 (First 16 Hex) |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **`LeverClose-DN25`** | `checkpoints/lever_dn25_v3_2_deploy.pt` | `106 / 115 / 29` | DN25 cheater-bar quarter-turn ball valve closure (`14 & 25 N·m`) | **Train + Eval Reproducible** (single-command 650-iter from-scratch on `v1.0.0`) | `9d65f8863384f738` |
| **`WheelClose-DN50-Std`** | `checkpoints/handwheel_dn50_v2_2_deploy.pt` | `124 / 134 / 31` | DN50 10.5-turn handwheel **standard `1.0×` & chained completion baseline** | **Eval Reproducible** (fine-tuned from `WheelClose-DN50-Heavy`) | `e5a64ee26cd6fe47` |
| **`WheelClose-DN50-Heavy`** | `checkpoints/handwheel_dn50_v2_1_deploy.pt` | `124 / 134 / 31` | DN50 10.5-turn handwheel **heavy `2.0×` (`82 N·m` stem) completion baseline** | **Eval Reproducible** (trained prior to `v1.0.0` physics freeze) | `abb5e6110f068d4e` |
| **`ReachGrip-Rim`** | `checkpoints/reach_rim_v3_deploy.pt` | `108 / 116 / 31` | Post-walk standing pre-grasp -> Ø242 mm handwheel rim lock (`3.0 mm`) | **Eval Reproducible** (fine-tuned from internal pre-release `v2`) | `d26bbb4db22d61ee` |

> **Reproducibility Note**: All 4 checkpoints are **100% evaluation-reproducible** on frozen `v1.0.0` code (verified in an isolated clean-room environment; see `eval_reports/clean_room_verification.json`). **`LeverClose-DN25`** is additionally **from-scratch training-reproducible** via one deterministic 650-iteration command. For `WheelClose-DN50-*` and `ReachGrip-Rim`, the included training scripts train fresh baselines on the frozen `v1.0.0` physics rather than bit-reproducing their pre-freeze historical checkpoints.

### 2. `LeverClose-DN25` — DN25 Quarter-Turn Ball Valve + 505 mm Cheater-Bar (`Test = 57` Unseen Poses)

| Condition | Closure SR (`mean ± std`) | Strict Zero-Col SR | Fall Rate | Hand-to-Hand Col (`>2 N`) | Env Col (`>1 N`) | Median Close Time (`>= 2.0 s` %) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`14.0 N·m` Nominal** | **`87.72 ± 1.43%`** | **`76.02 ± 1.66%`** | **`0.00%`** | **`0.00%` (`0.0 N`)** | `13.45%` | `1.20 ± 0.07 s` (`9.3%`) — *fast close* |
| **`14.0 N·m` OOD (`±1 cm, ±1.5°`)** | **`85.96 ± 1.43%`** | **`71.93 ± 2.87%`** | **`0.00%`** | **`0.00%` (`0.0 N`)** | `16.38%` | `1.19 ± 0.06 s` (`10.9%`) |
| **`25.0 N·m` Corroded (`1.8×`)** | **`39.18 ± 2.19%`** | **`22.22 ± 2.98%`** | **`0.00%`** | **`0.00%` (`0.0 N`)** | `26.90%` | **`3.09 ± 0.08 s` (`98.5%`)** — *slow close* |
| **`25.0 N·m` OOD (`±1 cm, ±1.5°`)** | **`45.03 ± 3.60%`** | **`26.90 ± 2.98%`** | **`0.00%`** | **`0.00%` (`0.0 N`)** | `25.73%` | **`2.94 ± 0.14 s` (`91.1%`)** |

*Note on speed*: `LeverClose-DN25` achieves `>= 2.0 s` slow closure at **`25.0 N·m` heavy load** (`98.5%` of successful closures), whereas at **`14.0 N·m` nominal load** its stronger breakaway drive closes rapidly (`1.20 s` median, `91.6°/s` median speed at `88°`, `p95` peak instantaneous velocity `2,270°/s`).

### 3. `WheelClose-DN50-Std` & `WheelClose-DN50-Heavy` — 10.5-Turn Worm-Gear Handwheel (`Test = 53`, Unified `60.0 s`)

> **Important**: Both handwheel policies are **completion-oriented baselines**. Inter-hand/wrist contact during tight Ø242 mm alternating re-grips remains an **open problem** (`98.1%–99.4%` of 10.5-turn episodes exceed `2.0 N` inter-hand contact; strict zero-collision/zero-jam SR at `1.0×` is `1.89%` / `0.63%`).

| Skill Name | Load (`Wheel / Stem`) | Full 10.5-Turn SR | Strict Zero-Col/Jam SR | Fall Rate | Obstacle Col (`>1 N`) | Inter-Hand Col (`>2 N` / Peak) | Median Close Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`WheelClose-DN50-Std`** (`v2.2`) | `1.0×` (`3.69 / 41 N·m`) | **`96.86 ± 0.89%`** | `1.89 ± 1.54%` | **`2.51%`** | **`45.91%`** | `98.11%` (`251.9 N`) | `22.34 s` |
| **`WheelClose-DN50-Heavy`** (`v2.1`) | `1.0×` (`3.69 / 41 N·m`) | `94.34 ± 1.54%` | `0.63 ± 0.89%` | `4.40%` | `56.61%` | `99.37%` (`274.9 N`) | `21.40 s` |
| **`WheelClose-DN50-Heavy`** (`v2.1`) | `2.0×` (`7.38 / 82 N·m`) | **`63.52 ± 4.95%`** | `10.69 ± 2.35%` | **`27.67%`** | `66.04%` | `76.10%` (`303.8 N`) | `29.31 s` |
| **`WheelClose-DN50-Std`** (`v2.2`) | `2.0×` (`7.38 / 82 N·m`) | `44.03 ± 3.88%` | `13.21 ± 0.00%` | `50.94%` | **`38.37%`** | `67.92%` (`328.8 N`) | `28.35 s` |

### 4. `ReachGrip-Rim` & Zero-Teleport Chained Handoff (`Test = 53` Real Post-Walk Arrival States)

| Evaluation Benchmark | Grasp / Handoff SR | Task Completion SR | Fall Rate | Obstacle Col (`>1.5 N`) | Spoke / Gearbox Jam | Median Rim Error / Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standalone `ReachGrip-Rim` (`3.5 s`)** | **`96.86 ± 0.89%`** | **`94.34 ± 1.54%`** (strict zero-col/jam) | **`0.00%`** | **`3.14%`** | **`2.52%`** (`0.0%` HH) | **`3.00 mm`** lock (`1.56 s`), p95 `8.75 mm` |
| **Chained `ReachGrip-Rim -> WheelClose-DN50-Std` (`2.5` Turns, `1.0×`)** | **`84.91 ± 1.54%`** | **`81.76 ± 0.89%`** | `15.09%` | **`30.82%`** | `8.80% / 4.40%` | **`7.27 s`** total shutoff |
| **Chained `ReachGrip-Rim -> WheelClose-DN50-Std` (`10.5` Turns, `1.0×`)** | **`86.79 ± 1.54%`** | **`77.99 ± 2.35%`** | `13.21%` | **`42.14%`** | `22.01% / 9.44%` | **`24.53 s`** total shutoff |
| **Chained `ReachGrip-Rim -> WheelClose-DN50-Heavy` (`2.5` Turns, `1.0×`)** | `79.87 ± 5.41%` | `76.10 ± 4.71%` | `20.13%` | `57.86%` | `13.84% / 6.29%` | `7.37 s` total shutoff |
| **Chained `ReachGrip-Rim -> WheelClose-DN50-Heavy` (`10.5` Turns, `1.0×`)** | `75.47 ± 7.06%` | `69.81 ± 4.62%` | `24.53%` | `61.63%` | `25.16% / 15.72%` | `24.54 s` total shutoff |

*(Clean-room external reproduction test in `/tmp/clean_room_external_user` verified `0.00%` seed-101 difference on `LeverClose-DN25` `14/25 N·m`, `ReachGrip-Rim`, and `ReachGrip-Rim -> WheelClose-DN50-Std` `2.5`-turn shutoff; full report in `eval_reports/clean_room_verification.json`.)*

---

## Known Limitations & Honest Engineering Disclosures

1. **Privileged Simulation Observations**: Actor observations include noise-free valve-frame pocket/rim target vectors and valve joint angles. Real-world deployment requires distilling a vision/proprioception student policy.
2. **Inter-Hand Contact in Handwheel Relay (`WheelClose-DN50-Std` & `WheelClose-DN50-Heavy`)**: Although `WheelClose-DN50-Std` cuts environment obstacle collisions by `10.7–27.7 pp` over `Heavy`, both handwheel checkpoints exhibit `98.1%–99.4%` episodes with `>2 N` inter-hand/wrist contact (`40–45 mm` median min distance, `252–275 N` peak) during 10.5-turn hand-over-hand relays. Reducing inter-hand contact without sacrificing completion is our primary open benchmark challenge for `v1.1`.
3. **5 N·m Wrist Saturation & Fast Nominal Closing (`LeverClose-DN25`)**: Unitree G1's `wrist_yaw` actuator (`5.0 N·m` limit) saturates ($\ge 95\%$) on `25.2%` (`14 N·m`) / `36.7%` (`25 N·m`) of steps; `14 N·m` nominal closures are fast (`1.20 s` median, `p95` peak speed `2,270°/s`, `13.45%` env collision primarily on `left_wrist_yaw_link`).
4. **Heavy-Load Fall Rate (`WheelClose-DN50-Std`)**: Do **not** use `WheelClose-DN50-Std` under `2.0×` heavy corrosion (`50.94%` fall rate); use `WheelClose-DN50-Heavy` (`63.52%` SR, `27.67%` fall rate) for `2.0×` loads.
5. **Chained Handoff Stability (`ReachGrip-Rim -> WheelClose-DN50-*`)**: While standalone `ReachGrip-Rim` has `0.00%` falls (`14.6 cm` max pelvis drift), chaining it directly into handwheel turning incurs `13.2%–15.1%` falls (`Std`) / `20.1%–24.5%` falls (`Heavy`) at the phase transition.
6. **PhysX Parallel GPU Solver Non-Determinism**: Multi-environment GPU contact reduction introduces `~1–5%` episode-level variance across runs even with fixed PyTorch seeds; always report 3-seed `mean ± std` via `--seeds 101,202,303`.

---

## Zero-Redistribution Licensing & Pinned Upstream Assets

This repository distributes **zero** third-party robot URDF/USD meshes and **zero** third-party locomotion binaries. Instead, `scripts/bootstrap_assets.sh` fetches every external asset at an **immutable 40-character commit hash** and verifies joint/collision/self-lock parity automatically:

- `unitreerobotics/unitree_ros` (BSD-3-Clause) @ `42af0795621533717003885bdcbe1c88266a1ce4`
- `hf: datasets/rusty-valve/valve-models` (Apache-2.0) @ `07d642a5c5cf4596b4f9a488d8eed89c4a4a7ca4`
- `hf: datasets/CC199398/Chemscape` (Apache-2.0, optional visual workshop) @ `190dc8818f9d29f8503130ed97fe18b5e32ecced`

---

## Quickstart: Clean-Room Setup & 3-Seed Benchmark Reproduction

### Prerequisites
- Linux x86_64 with NVIDIA RTX GPU (tested on RTX 4090, Driver `535–585`; avoid Driver `R595+`)
- **NVIDIA Isaac Sim 4.5** + **Isaac Lab 2.1.0** (`nvcr.io/nvidia/isaac-lab:2.1.0` official container recommended)

### 1. Verify Checksums & Bootstrap Pinned Upstream Assets
```bash
(cd checkpoints && sha256sum -c SHA256SUMS.txt)
export ISAACLAB_SH=/workspace/isaaclab/isaaclab.sh
bash scripts/bootstrap_assets.sh
```
*(Set `RV_SKIP_WORKSHOP_USD=1` before running `bootstrap_assets.sh` if you only need headless RL training/evaluation without the full Chemscape plant visual backdrop.)*

### 2. Reproduce All Held-Out `Test` Benchmarks (`3` Seeds: `101, 202, 303`)
```bash
# 1. LeverClose-DN25 (Test=57 unseen poses, 14 & 25 N*m)
${ISAACLAB_SH} -p scripts/eval_benchmark.py --task lever_dn25 --mode eval \
  --ckpt checkpoints/lever_dn25_v3_2_deploy.pt --torques 14.0,25.0 --seeds 101,202,303 \
  --out eval_reports/lever_dn25_v3_2_test.json

# 2. WheelClose-DN50-Std (Test=53, unified 60.0 s, 1.0x & 2.0x)
${ISAACLAB_SH} -p scripts/eval_benchmark.py --task handwheel_dn50 --v22-safety --mode eval \
  --ckpt checkpoints/handwheel_dn50_v2_2_deploy.pt --scales 1.0,2.0 --episode-s 60.0 --seeds 101,202,303 \
  --out eval_reports/handwheel_dn50_v2_2_test.json

# 3. WheelClose-DN50-Heavy (Test=53, unified 60.0 s, 1.0x & 2.0x)
${ISAACLAB_SH} -p scripts/eval_benchmark.py --task handwheel_dn50 --mode eval \
  --ckpt checkpoints/handwheel_dn50_v2_1_deploy.pt --scales 1.0,2.0 --episode-s 60.0 --seeds 101,202,303 \
  --out eval_reports/handwheel_dn50_v2_1_test.json

# 4. ReachGrip-Rim (Test=53 real post-walk poses)
${ISAACLAB_SH} -p scripts/eval_benchmark.py --task reach_rim --mode eval \
  --ckpt checkpoints/reach_rim_v3_deploy.pt --seeds 101,202,303 \
  --out eval_reports/reach_rim_v3_test.json

# 5. Zero-Teleport Chained Handoff: ReachGrip-Rim -> WheelClose-DN50-Std (2.5 & 10.5 turns)
${ISAACLAB_SH} -p scripts/eval_benchmark.py --task stage2_to_handwheel --v22-safety \
  --ckpt-reach checkpoints/reach_rim_v3_deploy.pt \
  --ckpt checkpoints/handwheel_dn50_v2_2_deploy.pt \
  --open-turns 2.5,10.5 --scales 1.0 --seeds 101,202,303 \
  --out eval_reports/stage2_to_handwheel_v2_2_test.json
```

### 3. Single-Command From-Scratch Training Reproduction (`LeverClose-DN25`)
```bash
# Train 650 iterations from scratch (~38 min on 1x RTX 4090, saves deterministic fixed-iter Val candidates)
${ISAACLAB_SH} -p scripts/train_lever_dn25.py --num-envs 2048 --max-iters 650 --seed 42 \
  --out-dir runs/lever_dn25_repro

# Select best candidate strictly on Val=46 (zero test-set leakage!)
${ISAACLAB_SH} -p scripts/eval_benchmark.py --task lever_dn25 --mode select_val \
  --ckpt runs/lever_dn25_repro/checkpoints --out runs/lever_dn25_repro

# Evaluate Val-selected model once on held-out Test=57
${ISAACLAB_SH} -p scripts/eval_benchmark.py --task lever_dn25 --mode eval \
  --ckpt runs/lever_dn25_repro/model_val_selected.pt --seeds 101,202,303 \
  --out runs/lever_dn25_repro/eval_test_3seed.json
```

### 4. Render 1080p RTX PathTracing Demo Videos
```bash
${ISAACLAB_SH} -p scripts/render_demo.py --task lever_dn25 \
  --ckpt checkpoints/lever_dn25_v3_2_deploy.pt --torque 14.0 --out-dir demos/lever_dn25

${ISAACLAB_SH} -p scripts/render_demo.py --task handwheel_dn50 \
  --ckpt checkpoints/handwheel_dn50_v2_2_deploy.pt --scale 1.0 --out-dir demos/handwheel_dn50
```

---

## Repository Structure

```text
heavy_industry_skills/
├── LICENSE                         # Apache-2.0
├── THIRD_PARTY_NOTICES.md          # Upstream BSD-3-Clause & Apache-2.0 attribution
├── pyproject.toml
├── configs/                        # Self-describing skill/network/PD/physics metadata JSONs
├── init_banks/                     # Verified collision-free 6D-IK & post-walk initial pose banks
├── checkpoints/                    # Slim *_deploy.pt weights (~1.8 MB each) + SHA256SUMS.txt
├── eval_reports/                   # Frozen-code 3-seed held-out Test & clean-room verification JSONs
├── rv_heavy_skills/
│   ├── paths.py                    # Zero-hardcoded-path repository & asset resolution
│   ├── standalone_policy.py        # Strict EmpiricalNormalization inference loader
│   ├── physics/                    # G1 29-DoF actuators, 200 Hz worm self-lock, 1,085-pair self-collision USD builder
│   └── envs/                       # lever_dn25_env.py, handwheel_dn50_env.py, reach_rim_env.py
└── scripts/
    ├── bootstrap_assets.sh         # Commit-pinned upstream asset fetcher + physics unit tests
    ├── train_lever_dn25.py         # Single-command deterministic 650-iter trainer
    ├── train_handwheel_dn50.py     # 2-phase hard-self-collision handwheel trainer
    ├── train_reach_rim.py          # Free-base Reach-to-Rim trainer
    ├── eval_benchmark.py           # Unified 3-seed Val/Test & zero-teleport handoff evaluator
    ├── export_inference_weights.py # Slim *_deploy.pt exporter with embedded infos metadata
    └── render_demo.py              # 1080p RTX PathTracing wide + close-up demo renderer
```
