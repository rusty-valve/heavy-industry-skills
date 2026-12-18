"""Standalone inference loader & slim deployment checkpoint exporter for `rsl_rl` policies."""
from __future__ import annotations

from pathlib import Path
from typing import Any


class StandalonePolicy:
    """Deterministic inference policy loader using `rsl_rl` ActorCritic + EmpiricalNormalization.

    Compatible with both full `rsl_rl` training checkpoints and slim `*_deploy.pt` checkpoints
    exported by `scripts/export_inference_weights.py`. Raises explicitly if observation normalization
    statistics are missing (never silently falls back to unnormalized raw observations).
    """

    def __init__(self, ckpt_path: str | Path, obs_dim: int, critic_dim: int, act_dim: int, device: str = "cuda:0"):
        import torch
        from rsl_rl.modules import ActorCritic, EmpiricalNormalization

        self.device = torch.device(device)
        ckpt_path = Path(ckpt_path)
        assert ckpt_path.is_file(), f"Checkpoint not found: {ckpt_path}"
        data = torch.load(str(ckpt_path), map_location=self.device)

        self.infos: dict[str, Any] = data.get("infos") or {}
        if self.infos.get("obs_dim") is not None:
            assert int(self.infos["obs_dim"]) == obs_dim, f"obs_dim mismatch: ckpt={self.infos['obs_dim']} vs env={obs_dim}"
        if self.infos.get("act_dim") is not None:
            assert int(self.infos["act_dim"]) == act_dim, f"act_dim mismatch: ckpt={self.infos['act_dim']} vs env={act_dim}"

        hidden = self.infos.get("actor_hidden_dims", [512, 256, 128])
        c_hidden = self.infos.get("critic_hidden_dims", [512, 256, 128])
        activation = self.infos.get("activation", "elu")

        self.ac = ActorCritic(
            num_actor_obs=obs_dim,
            num_critic_obs=critic_dim,
            num_actions=act_dim,
            actor_hidden_dims=hidden,
            critic_hidden_dims=c_hidden,
            activation=activation,
        ).to(self.device)
        self.ac.load_state_dict(data["model_state_dict"])
        self.ac.eval()

        norm_sd = data.get("obs_norm_state_dict")
        if norm_sd is None:
            raise RuntimeError(f"Checkpoint {ckpt_path} is missing 'obs_norm_state_dict'! Keys: {list(data.keys())}")
        self.obs_norm = EmpiricalNormalization(shape=[obs_dim], until=1.0e8).to(self.device)
        self.obs_norm.load_state_dict(norm_sd)
        self.obs_norm.eval()

    def __call__(self, obs):
        return self.act(obs)

    def act(self, obs):
        import torch

        with torch.no_grad():
            return self.ac.act_inference(self.obs_norm(obs))
