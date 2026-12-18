# Rusty Valve — Heavy-Industry Humanoid Manipulation Skills (`v1.0.0`)

**Whole-Body Free-Base Humanoid Valve Manipulation under Real Industrial Stiction, 200 Hz 42:1 Worm-Gear Self-Locking, and 1,085-Pair Hard Self-Collisions**

[![License](https://img.shields.io/badge/License-Apache_2.0-0A66C2.svg)](LICENSE)
[![Simulator](https://img.shields.io/badge/NVIDIA-Isaac_Sim_4.5_%2F_Isaac_Lab_2.1.0-1E88E5.svg)](https://developer.nvidia.com/isaac/sim)
[![Assets](https://img.shields.io/badge/HuggingFace-rusty--valve%2Fvalve--models-0288D1.svg)](https://huggingface.co/datasets/rusty-valve/valve-models)

**Rusty Valve** trains physical-AI humanoids for **real heavy-industry process plants** rather than frictionless tabletop toys. Every environment and pretrained teacher policy in this repository enforces industrial mechanical reality on a **strictly free-floating-base** 29-DoF Unitree G1 + Dex3-1 humanoid (`43` articulated joints):

1. **Non-Linear Breakaway Stiction & Corroded Safety Margins**: Real seat breakaway torque profiles (`14.0 -> 25.0 N·m` on DN25 RPTFE ball valves; `41.0 -> 82.0 N·m` stem / `3.69 -> 7.38 N·m` wheel on DN50 gear-operated valves).
2. **200 Hz Passive 42:1 Worm-Gear Reverse Self-Locking**: True asymmetric dry-friction drive (`26.46%` cast-iron worm efficiency) that resists active motion and instantaneously locks against back-driving during hand release and re-gripping.
3. **1,085 Active Inter-Limb PhysX Hard Self-Collision Pairs + 11×11 Hand-to-Hand Force Matrix**: All non-adjacent limb/hand/torso self-collisions enabled in PhysX (`filtered=293` adjacent/concentric pairs, `active=1,085` inter-limb pairs) plus dedicated Left-Hand/Wrist $\leftrightarrow$ Right-Hand/Wrist filtered `ContactSensor`s.
4. **Industrial Process Safety**: Anti-water-hammer slow closure ($\ge 2.0\text{ s}$, $< 58^\circ/\text{s}$) on pressurized liquid lines, cheater-bar leverage (`15.0 cm` bimanual grip spacing), and zero-penetration obstacle clearance inside a real pilot-plant pipe rack (`Chemscape 001_resin_purification_pilot`).

> **Scope & Honest Tier Classification**: All checkpoints in `checkpoints/` are **Sim-Only Privileged Teacher Baselines** trained and evaluated in NVIDIA Isaac Sim 4.5 / Isaac Lab 2.1.0 (`nvcr.io/nvidia/isaac-lab:2.1.0`, `200 Hz` physics, `50 Hz` PD control). Actor observations include simulation-privileged valve-frame grasp target vectors and valve joint angles; deploying to physical hardware requires teacher-student visual/proprioceptive distillation and real-robot system identification.

---

## Released Pretrained Checkpoints (`checkpoints/`)

Each slim `*_deploy.pt` (`~1.8 MB`) contains `model_state_dict`, `obs_norm_state_dict` (`EmpiricalNormalization`), and full self-describing environment/PD/commit metadata inside `ckpt["infos"]`:

| Skill ID | Checkpoint File | Valve & Task | Obs / Critic / Act | Held-Out Test Split (`SPLIT_SEED=20261211`) |
| :--- | :--- | :--- | :---: | :--- |
| **`lever_dn25_v3_2`** | `checkpoints/lever_dn25_v3_2_deploy.pt` | `bray-7000-dn025-npt-lever` (`505 mm` cheater bar, $0^\circ \to 90^\circ$ anti-water-hammer slow close, `14 & 25 N·m`) | `106 / 115 / 29` | `Test = 57` unseen poses (`grasp_init_bank_A.pt`) |
| **`handwheel_dn50_v2_1`** | `checkpoints/handwheel_dn50_v2_1_deploy.pt` | `bray-7100-dn050-npt-ftg42l` (`42:1` worm gear, **10.5 full turns** bimanual alternating relay, high-completion) | `124 / 134 / 31` | `Test = 53` unseen poses (`grasp_init_bank_B.pt`, `60.0 s`) |
| **`handwheel_dn50_v2_2_safety`** | `checkpoints/handwheel_dn50_v2_2_deploy.pt` | `bray-7100-dn050-npt-ftg42l` (`42:1` worm gear, **10.5 full turns**, `13 cm` inter-hand clearance safety variant) | `124 / 134 / 31` | `Test = 53` unseen poses (`grasp_init_bank_B.pt`, `60.0 s`) |
| **`reach_rim_v3`** | `checkpoints/reach_rim_v3_deploy.pt` | Free-base post-walk standing pre-grasp -> Ø242 mm handwheel rim lock + zero-teleport handoff to `handwheel_dn50` | `108 / 116 / 31` | `Test = 53` real post-walk states (`walk_arrival_bank.pt`) |

*(Exact 3-seed frozen-code held-out `Test` metrics and SHA-256 digests are recorded in `eval_reports/*.json` and `checkpoints/SHA256SUMS.txt`.)*

---

## Zero-Redistribution Licensing & Pinned Upstream Assets

This repository distributes **zero** third-party robot URDF/USD meshes and **zero** third-party locomotion binaries. Instead, `scripts/bootstrap_assets.sh` fetches every external asset at an **immutable 40-character commit hash** and verifies joint/collision/self-lock parity automatically:

- `unitreerobotics/unitree_ros` (BSD-3-Clause) @ `42af0795621533717003885bdcbe1c88266a1ce4`
- `hf: datasets/rusty-valve/valve-models` (Apache-2.0) @ `07d642a5c5cf4596b4f9a488d8eed89c4a4a7ca4`
- `hf: datasets/CC199398/Chemscape` (Apache-2.0, optional visual workshop) @ `190dc8818f9d29f8503130ed97fe18b5e32ecced`

---

## Quickstart: Clean-Room Setup & 3-Seed Benchmark Reproduction

### Prerequisites
- Linux x86_64 with NVIDIA RTX GPU (tested on RTX 4090, Driver `535–585`)
- **NVIDIA Isaac Sim 4.5** + **Isaac Lab 2.1.0** (`nvcr.io/nvidia/isaac-lab:2.1.0` official container recommended)

### 1. Bootstrap Pinned Upstream Assets & Run Physics Unit Tests
```bash
export ISAACLAB_SH=/path/to/isaaclab/isaaclab.sh
bash scripts/bootstrap_assets.sh
```
*(Set `RV_SKIP_WORKSHOP_USD=1` before running `bootstrap_assets.sh` if you only need headless RL training/evaluation without the full Chemscape plant visual backdrop.)*

### 2. Reproduce All Held-Out `Test` Benchmarks (`3` Seeds: `101, 202, 303`)
```bash
# 1. Skill 1: DN25 Cheater-Bar Lever Valve (Test=57 unseen poses, 14 & 25 N*m)
${ISAACLAB_SH} -p scripts/eval_benchmark.py --task lever_dn25 --mode eval \
  --ckpt checkpoints/lever_dn25_v3_2_deploy.pt --torques 14.0,25.0 --seeds 101,202,303 \
  --out eval_reports/lever_dn25_test.json

# 2. Skill 2a: DN50 42:1 Worm-Gear Handwheel v2.1 (Test=53 unseen poses, unified 60.0 s, 1.0x & 2.0x)
${ISAACLAB_SH} -p scripts/eval_benchmark.py --task handwheel_dn50 --mode eval \
  --ckpt checkpoints/handwheel_dn50_v2_1_deploy.pt --scales 1.0,2.0 --episode-s 60.0 --seeds 101,202,303 \
  --out eval_reports/handwheel_dn50_v2_1_test.json

# 3. Skill 2b: DN50 42:1 Worm-Gear Handwheel v2.2 Contact-Safety Variant (unified 60.0 s, 1.0x & 2.0x)
${ISAACLAB_SH} -p scripts/eval_benchmark.py --task handwheel_dn50 --v22-safety --mode eval \
  --ckpt checkpoints/handwheel_dn50_v2_2_deploy.pt --scales 1.0,2.0 --episode-s 60.0 --seeds 101,202,303 \
  --out eval_reports/handwheel_dn50_v2_2_test.json

# 4. Skill 3: Free-Base Reach-to-Rim Bridging Policy (Test=53 real post-walk poses)
${ISAACLAB_SH} -p scripts/eval_benchmark.py --task reach_rim --mode eval \
  --ckpt checkpoints/reach_rim_v3_deploy.pt --seeds 101,202,303 \
  --out eval_reports/reach_rim_v3_test.json

# 5. Zero-Teleport Chained Handoff: Reach-to-Rim -> DN50 Handwheel (2.5-turn emergency & 10.5-turn full shutoff)
${ISAACLAB_SH} -p scripts/eval_benchmark.py --task stage2_to_handwheel \
  --ckpt-reach checkpoints/reach_rim_v3_deploy.pt \
  --ckpt checkpoints/handwheel_dn50_v2_1_deploy.pt \
  --open-turns 2.5,10.5 --scales 1.0 --seeds 101,202,303 \
  --out eval_reports/stage2_to_handwheel_test.json
```

### 3. Single-Command From-Scratch Training Reproduction (Skill 1: `lever_dn25`)
```bash
# Train 650 iterations from scratch (~25 min on 1x RTX 4090, saves deterministic fixed-iter Val candidates)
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
  --ckpt checkpoints/handwheel_dn50_v2_1_deploy.pt --scale 1.0 --out-dir demos/handwheel_dn50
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
├── checkpoints/                    # Slim *_deploy.pt weights + SHA256SUMS.txt
├── eval_reports/                   # Frozen-code 3-seed held-out Test benchmark JSONs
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
