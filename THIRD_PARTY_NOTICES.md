# Third-Party Notices & Upstream Asset Pinning

This repository distributes **zero** third-party robot URDF/USD/mesh files or upstream pretrained weights.
Instead, `scripts/bootstrap_assets.sh` fetches required upstream open-source assets directly from their
official repositories at **immutable, pinned commit hashes**:

1. **Unitree G1 29-DoF + Dex3-1 Description (`unitreerobotics/unitree_ros`)**
   - Upstream URL: https://github.com/unitreerobotics/unitree_ros
   - Pinned Commit: `42af0795621533717003885bdcbe1c88266a1ce4`
   - License: BSD-3-Clause (Copyright (c) Unitree Robotics)

2. **Rusty Valve Articulated Industrial Valve Models (`rusty-valve/valve-models`)**
   - Upstream URL: https://huggingface.co/datasets/rusty-valve/valve-models
   - Pinned Revision: `07d642a5c5cf4596b4f9a488d8eed89c4a4a7ca4`
   - Assets: `bray-7000-dn025-npt-lever` (DN25 lever ball valve), `bray-7100-dn050-npt-ftg42l` (DN50 42:1 worm-gear handwheel valve)

3. **Chemscape Code-Compliant Industrial Plant USD (`CC199398/Chemscape`, optional for 1080p workshop rendering)**
   - Upstream URL: https://huggingface.co/datasets/CC199398/Chemscape
   - Pinned Revision: `190dc8818f9d29f8503130ed97fe18b5e32ecced`

4. **NVIDIA Isaac Sim 4.5 / Isaac Lab 2.1.0 & `rsl-rl`**
   - Tested Container: `nvcr.io/nvidia/isaac-lab:2.1.0` (NVIDIA Driver `535.x – 585.x`)
