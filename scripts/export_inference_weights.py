"""Export slim, self-describing deployment checkpoints (`checkpoints/*_deploy.pt`) & `SHA256SUMS.txt`.

Strips `optimizer_state_dict` (~5.5 MB -> ~1.8 MB), preserves `model_state_dict` + `obs_norm_state_dict`,
and embeds complete provenance & environment/PD/observation/action metadata from `configs/*.json`
into `ckpt["infos"]` so every released `.pt` file is 100% self-contained and verifiable.

Usage (works with standard PyTorch or `${ISAACLAB_SH} -p`):
  python3 scripts/export_inference_weights.py \
    --skill lever_dn25 \
    --src runs/lever_dn25_repro/model_val_selected.pt \
    --dst checkpoints/lever_dn25_v3_2_deploy.pt \
    --config configs/lever_dn25.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "uncommitted"


def export_one(skill: str, src_path: Path, dst_path: Path, cfg_path: Path, extra_notes: str = "") -> dict:
    import torch

    assert src_path.is_file(), f"Source checkpoint missing: {src_path}"
    assert cfg_path.is_file(), f"Config JSON missing: {cfg_path}"

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw = torch.load(str(src_path), map_location="cpu")

    assert "model_state_dict" in raw, f"{src_path} missing 'model_state_dict'! Keys: {list(raw.keys())}"
    assert "obs_norm_state_dict" in raw and raw["obs_norm_state_dict"] is not None, (
        f"{src_path} missing 'obs_norm_state_dict'! Keys: {list(raw.keys())}"
    )

    obs_dim = int(cfg["observation_space"]["actor_obs_dim"])
    critic_dim = int(cfg["observation_space"]["critic_obs_dim"])
    act_dim = int(cfg["action_space"]["act_dim"])

    # Cross-check tensor dimensions against config JSON!
    actor_in = int(raw["model_state_dict"]["actor.0.weight"].shape[1])
    critic_in = int(raw["model_state_dict"]["critic.0.weight"].shape[1])
    std_dim = int(raw["model_state_dict"]["std"].numel())
    norm_mean_dim = int(raw["obs_norm_state_dict"]["_mean"].numel())
    assert actor_in == obs_dim == norm_mean_dim, (
        f"Actor obs dim mismatch: weight={actor_in}, norm={norm_mean_dim}, config={obs_dim}"
    )
    assert critic_in == critic_dim, f"Critic dim mismatch: weight={critic_in}, config={critic_dim}"
    assert std_dim == act_dim, f"Action dim mismatch: std={std_dim}, config={act_dim}"

    src_sha = sha256_file(src_path)
    src_iter = int(raw.get("iter", -1))
    git_sha = get_git_commit(_REPO_ROOT)

    infos = {
        "organization": "Rusty Valve",
        "repository": "rusty-valve/heavy-industry-skills",
        "license": "Apache-2.0",
        "policy_tier": "Sim-Only Privileged Teacher Baseline (Isaac Sim 4.5 / Isaac Lab 2.1.0)",
        "skill_id": cfg["skill_id"],
        "skill_argument": skill,
        "git_commit": git_sha,
        "exported_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_checkpoint_name": src_path.name,
        "source_iteration": src_iter,
        "source_sha256": src_sha,
        "obs_dim": obs_dim,
        "critic_dim": critic_dim,
        "act_dim": act_dim,
        "actor_hidden_dims": cfg["network"]["actor_hidden_dims"],
        "critic_hidden_dims": cfg["network"]["critic_hidden_dims"],
        "activation": cfg["network"]["activation"],
        "empirical_normalization": True,
        "physics": cfg["physics"],
        "upstream_pins": cfg["upstream_pins"],
        "config": cfg,
    }
    if extra_notes:
        infos["notes"] = extra_notes

    slim = {
        "model_state_dict": {k: v.cpu() for k, v in raw["model_state_dict"].items()},
        "obs_norm_state_dict": {k: v.cpu() for k, v in raw["obs_norm_state_dict"].items()},
        "iter": src_iter,
        "infos": infos,
    }

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim, str(dst_path))
    dst_sha = sha256_file(dst_path)
    size_mb = round(dst_path.stat().st_size / (1024 * 1024), 3)

    # Optional rsl_rl StandalonePolicy round-trip smoke check if rsl_rl is installed in current Python
    try:
        import rsl_rl  # noqa: F401
        from rv_heavy_skills.standalone_policy import StandalonePolicy

        pol = StandalonePolicy(dst_path, obs_dim=obs_dim, critic_dim=critic_dim, act_dim=act_dim, device="cpu")
        out = pol(torch.zeros((2, obs_dim), dtype=torch.float32))
        assert tuple(out.shape) == (2, act_dim) and torch.isfinite(out).all()
        roundtrip_ok = True
    except ImportError:
        roundtrip_ok = False

    rep = {
        "skill_id": cfg["skill_id"],
        "dst": str(dst_path),
        "size_mb": size_mb,
        "sha256": dst_sha,
        "source_iter": src_iter,
        "source_sha256_12": src_sha[:12],
        "obs_dim": obs_dim,
        "critic_dim": critic_dim,
        "act_dim": act_dim,
        "standalone_roundtrip_verified": roundtrip_ok,
    }
    print("[export_inference_weights]", json.dumps(rep, indent=2), flush=True)
    return rep


def update_sha256sums(ckpt_dir: Path):
    pts = sorted(ckpt_dir.glob("*_deploy.pt"))
    if not pts:
        return
    lines = [f"{sha256_file(p)}  {p.name}" for p in pts]
    out_txt = ckpt_dir / "SHA256SUMS.txt"
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[export_inference_weights] Updated {out_txt} ({len(pts)} files).", flush=True)


def main():
    p = argparse.ArgumentParser(description="Export slim self-describing deployment weight.")
    p.add_argument("--skill", required=True, choices=("lever_dn25", "handwheel_dn50", "reach_rim"))
    p.add_argument("--src", required=True, help="Source rsl_rl checkpoint .pt")
    p.add_argument("--dst", required=True, help="Destination slim *_deploy.pt")
    p.add_argument("--config", required=True, help="Matching configs/*.json metadata file")
    p.add_argument("--notes", default="", help="Optional provenance note")
    args = p.parse_args()

    dst = Path(args.dst).resolve()
    export_one(args.skill, Path(args.src).resolve(), dst, Path(args.config).resolve(), extra_notes=args.notes)
    update_sha256sums(dst.parent)


if __name__ == "__main__":
    main()
