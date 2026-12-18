"""Vectorized GPU-ready passive valve resistance models for Isaac Lab DirectRLEnv:
  - TensorPassiveLever: Task A (bray-7000-dn025-npt-lever, valve_hinge)
  - TensorPassiveGear:  Task B (bray-7100-dn050-npt-ftg42l, wheel_hinge + ball_hinge, ratio=42)

Implements Rusty Valve's exact directional 100%/75%/90% resistance curves with static/dynamic
rest hysteresis and strictly passive opposing torque (-limit_nm * tanh(vel / v_eps)).
Zero driving energy is ever injected by these models.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import torch


def enable_passive_coulomb_drive(stage, joint_names: tuple[str, ...], damping: float = 5000.0, init_limit_nm: float = 14.0) -> int:
    """Author a PhysX angular force DriveAPI on passive valve joints BEFORE sim.reset().

    Rusty Valve USD files intentionally omit DriveAPI on `valve_hinge` / `wheel_hinge`.
    Without an authored angular DriveAPI (`type="force"`), PhysX keeps the joint drive in `eNONE`
    and ignores ImplicitActuator damping / maxForce! Calling this helper before `sim.reset()`
    enables exact, unconditionally stable, GPU-vectorized implicit zero-velocity Coulomb dry friction:
        tau_resist = clamp(-damping * qd, -active_limit_nm, +active_limit_nm)
    Zero driving energy is ever injected because velocity target is ALWAYS 0.0.
    """
    from pxr import UsdPhysics
    count = 0
    for prim in stage.Traverse():
        if prim.GetName() in joint_names and prim.IsA(UsdPhysics.RevoluteJoint):
            drv = UsdPhysics.DriveAPI.Apply(prim, "angular")
            drv.CreateTypeAttr("force")
            drv.CreateStiffnessAttr(0.0)
            drv.CreateDampingAttr(float(damping))
            drv.CreateMaxForceAttr(float(init_limit_nm))
            drv.CreateTargetVelocityAttr(0.0)
            drv.CreateTargetPositionAttr(0.0)
            count += 1
    return count


def _piecewise_linear_torch(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
    """Vectorized 1D piecewise-linear interpolation on GPU/CPU with endpoint clamping."""
    x_clamped = torch.clamp(x, xp[0], xp[-1])
    # Segment index i such that xp[i] <= x_clamped <= xp[i+1]
    idx = torch.searchsorted(xp, x_clamped, right=True) - 1
    idx = torch.clamp(idx, 0, xp.numel() - 2)
    x0 = xp[idx]
    x1 = xp[idx + 1]
    y0 = fp[idx]
    y1 = fp[idx + 1]
    t = (x_clamped - x0) / (x1 - x0 + 1e-12)
    return y0 + t * (y1 - y0)


class TensorPassiveLever:
    """Vectorized directional passive dry-friction model for lever-operated quarter-turn valves."""

    def __init__(
        self,
        card: dict,
        num_envs: int,
        dt: float,
        device: str | torch.device = "cuda:0",
        scale: float | torch.Tensor = 1.0,
        vel_smooth: float = 0.02,
    ):
        self.num_envs = num_envs
        self.dt = float(dt)
        self.device = torch.device(device)
        self.vel_smooth = float(vel_smooth)

        self.lower_deg = float(card["motion"]["open_deg"])
        self.upper_deg = float(card["motion"]["closed_deg"])

        close_pts = card["resistance"]["close"]
        open_pts = card["resistance"]["open"]
        self.close_x = torch.tensor([p[0] for p in close_pts], dtype=torch.float32, device=self.device)
        self.close_y = torch.tensor([p[1] for p in close_pts], dtype=torch.float32, device=self.device)
        self.open_x = torch.tensor([p[0] for p in open_pts], dtype=torch.float32, device=self.device)
        self.open_y = torch.tensor([p[1] for p in open_pts], dtype=torch.float32, device=self.device)

        if isinstance(scale, torch.Tensor):
            self.scale = scale.to(dtype=torch.float32, device=self.device).clone()
        else:
            self.scale = torch.full((num_envs,), float(scale), dtype=torch.float32, device=self.device)

        self.direction = torch.ones((num_envs,), dtype=torch.int8, device=self.device)
        self.moving = torch.zeros((num_envs,), dtype=torch.bool, device=self.device)
        self.rest_seconds = torch.zeros((num_envs,), dtype=torch.float32, device=self.device)
        self.move_seconds = torch.zeros((num_envs,), dtype=torch.float32, device=self.device)

    def reset(self, env_ids: torch.Tensor | None = None, scale: torch.Tensor | float | None = None):
        if env_ids is None:
            self.direction.fill_(1)
            self.moving.zero_()
            self.rest_seconds.zero_()
            self.move_seconds.zero_()
            if scale is not None:
                if isinstance(scale, torch.Tensor):
                    self.scale.copy_(scale.to(self.device))
                else:
                    self.scale.fill_(float(scale))
        else:
            self.direction[env_ids] = 1
            self.moving[env_ids] = False
            self.rest_seconds[env_ids] = 0.0
            self.move_seconds[env_ids] = 0.0
            if scale is not None:
                if isinstance(scale, torch.Tensor):
                    self.scale[env_ids] = scale.to(self.device)
                else:
                    self.scale[env_ids] = float(scale)

    def reference_nm(self, angle_deg: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
        is_close = direction > 0
        prog_c = angle_deg - self.lower_deg
        prog_o = self.upper_deg - angle_deg
        y_c = _piecewise_linear_torch(prog_c, self.close_x, self.close_y)
        y_o = _piecewise_linear_torch(prog_o, self.open_x, self.open_y)
        return torch.where(is_close, y_c, y_o) * self.scale

    def compute_limits(self, angle_rad: torch.Tensor, vel_rad_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Update rest/moving hysteresis (with 25 ms motion debounce so 1-step contact taps don't bypass static breakaway)
        and return (active_limit_nm, moving_limit_nm).
        """
        angle_deg = angle_rad * (180.0 / math.pi)
        abs_v = torch.abs(vel_rad_s)

        fast = abs_v >= 0.04
        slow = abs_v <= 0.005

        self.direction = torch.where(fast, torch.where(vel_rad_s > 0, 1, -1).to(torch.int8), self.direction)
        self.move_seconds = torch.where(fast, self.move_seconds + self.dt, torch.zeros_like(self.move_seconds))
        self.moving = torch.where(self.move_seconds >= 0.025, torch.ones_like(self.moving), self.moving)

        self.rest_seconds = torch.where(slow, self.rest_seconds + self.dt, torch.zeros_like(self.rest_seconds))
        self.moving = torch.where(slow & (self.rest_seconds >= 0.1), torch.zeros_like(self.moving), self.moving)

        moving_nm = self.reference_nm(angle_deg, self.direction)
        start_c = self.close_y[0] * self.scale
        start_o = self.open_y[0] * self.scale
        start_nm = torch.where(self.direction > 0, start_c, start_o)
        rest_nm = torch.maximum(start_nm, moving_nm)
        active_nm = torch.where(self.moving, moving_nm, rest_nm)
        return active_nm, moving_nm

    def compute_passive_torque(self, angle_rad: torch.Tensor, vel_rad_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (opposing_torque_Nm, active_limit_Nm). Strictly passive: torque * vel <= 0 always."""
        active_nm, _ = self.compute_limits(angle_rad, vel_rad_s)
        opposing = -active_nm * torch.tanh(vel_rad_s / self.vel_smooth)
        return opposing, active_nm


class TensorPassiveGear(TensorPassiveLever):
    """Vectorized passive resistance at `wheel_hinge` for gear-operated valves (bray-7100-dn050-npt-ftg42l).

    Converts stem torque curves to handwheel torque via:
        tau_wheel = (tau_stem * stem_scale) / (gear_ratio * efficiency)
    where both `stem_scale` and `efficiency` can be randomized per environment!

    Worm-gear self-locking physics (`self_locking=True`, physical when `nom_efficiency < 0.50`):
      1. Forward closing (`vel_rad_s >= -reverse_vel_tol`): follows exact Rusty Valve closing resistance curve
         (100% parity with original forward turning physics; zero extra driving energy ever injected).
      2. Mid-stroke anti-backdrive (`vel_rad_s < -reverse_vel_tol` before seat): single-start 42:1 worm lead angle
         is smaller than friction angle (`eta < 0.50`), so stem load cannot back-drive the wheel and accidental
         light finger brush during relay faces `reverse_lock_mult * rest_nm` static holding resistance.
      3. Seated PTFE soft-seal self-lock (`ball_deg >= seat_lock_ball_deg` or peak seated): holds against reverse
         springback / hand-release brush with `seat_lock_nm`, eliminating unphysical post-release rebound while
         remaining strictly passive (`targetVelocity = 0.0`, `tau * vel <= 0` always).
    """

    def __init__(
        self,
        card: dict,
        num_envs: int,
        dt: float,
        device: str | torch.device = "cuda:0",
        stem_scale: float | torch.Tensor = 1.0,
        efficiency: float | torch.Tensor | None = None,
        vel_smooth: float = 0.02,
        self_locking: bool | None = None,
        seat_lock_ball_deg: float = 88.5,
        seat_lock_nm: float = 60.0,
        reverse_lock_mult: float = 3.5,
        reverse_vel_tol: float = 0.002,
    ):
        self.ratio = float(card["motion"]["gear_ratio"])
        self.nom_efficiency = float(card["resistance"]["efficiency"])
        self.reference_rest = card["resistance"].get("rest_model") == "current_angle_max_at_rest"
        # Single-start worm gears with forward efficiency < 50% are mechanically self-locking by lead/friction angle
        self.self_locking = (self.nom_efficiency < 0.50) if self_locking is None else bool(self_locking)
        self.seat_lock_wheel_deg = float(seat_lock_ball_deg) * self.ratio
        self.seat_lock_nm = float(seat_lock_nm)
        self.reverse_lock_mult = float(reverse_lock_mult)
        self.reverse_vel_tol = float(reverse_vel_tol)

        self.num_envs = num_envs
        self.dt = float(dt)
        self.device = torch.device(device)
        self.vel_smooth = float(vel_smooth)

        self.lower_deg = 0.0
        self.upper_deg = float(card["motion"]["ball_travel_deg"]) * self.ratio

        # Store raw stem curves mapped to wheel angle (deg); divide by (ratio * efficiency) dynamically!
        c_pts = card["resistance"]["stem_close"]
        o_pts = card["resistance"]["stem_open"]
        self.close_x = torch.tensor([a * self.ratio for a, _ in c_pts], dtype=torch.float32, device=self.device)
        self.close_y = torch.tensor([t for _, t in c_pts], dtype=torch.float32, device=self.device)
        self.open_x = torch.tensor([a * self.ratio for a, _ in o_pts], dtype=torch.float32, device=self.device)
        self.open_y = torch.tensor([t for _, t in o_pts], dtype=torch.float32, device=self.device)

        eff_val = self.nom_efficiency if efficiency is None else efficiency
        if isinstance(eff_val, torch.Tensor):
            self.efficiency = eff_val.to(dtype=torch.float32, device=self.device).clone()
        else:
            self.efficiency = torch.full((num_envs,), float(eff_val), dtype=torch.float32, device=self.device)

        if isinstance(stem_scale, torch.Tensor):
            self.stem_scale = stem_scale.to(dtype=torch.float32, device=self.device).clone()
        else:
            self.stem_scale = torch.full((num_envs,), float(stem_scale), dtype=torch.float32, device=self.device)

        self.scale = self.stem_scale / (self.ratio * self.efficiency)
        self.direction = torch.ones((num_envs,), dtype=torch.int8, device=self.device)
        self.moving = torch.zeros((num_envs,), dtype=torch.bool, device=self.device)
        self.rest_seconds = torch.zeros((num_envs,), dtype=torch.float32, device=self.device)
        self.move_seconds = torch.zeros((num_envs,), dtype=torch.float32, device=self.device)
        self.seated_latched = torch.zeros((num_envs,), dtype=torch.bool, device=self.device)

    def reset(
        self,
        env_ids: torch.Tensor | None = None,
        stem_scale: torch.Tensor | float | None = None,
        efficiency: torch.Tensor | float | None = None,
    ):
        if stem_scale is not None:
            if env_ids is None:
                if isinstance(stem_scale, torch.Tensor):
                    self.stem_scale.copy_(stem_scale.to(self.device))
                else:
                    self.stem_scale.fill_(float(stem_scale))
            else:
                self.stem_scale[env_ids] = stem_scale.to(self.device) if isinstance(stem_scale, torch.Tensor) else float(stem_scale)
        if efficiency is not None:
            if env_ids is None:
                if isinstance(efficiency, torch.Tensor):
                    self.efficiency.copy_(efficiency.to(self.device))
                else:
                    self.efficiency.fill_(float(efficiency))
            else:
                self.efficiency[env_ids] = efficiency.to(self.device) if isinstance(efficiency, torch.Tensor) else float(efficiency)
        self.scale = self.stem_scale / (self.ratio * self.efficiency)
        if env_ids is None:
            self.seated_latched.zero_()
        else:
            self.seated_latched[env_ids] = False
        super().reset(env_ids=env_ids, scale=None)

    def compute_limits(self, angle_rad: torch.Tensor, vel_rad_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        active_nm, moving_nm = super().compute_limits(angle_rad, vel_rad_s)
        if not self.self_locking:
            return active_nm, moving_nm

        angle_deg = angle_rad * (180.0 / math.pi)
        self.seated_latched = self.seated_latched | (angle_deg >= self.seat_lock_wheel_deg)
        reversing = vel_rad_s < -self.reverse_vel_tol

        # Strictly oppose REVERSE back-driving (vel_rad_s < -0.002 rad/s) so forward closing 88.5 -> 90.0 deg is 100% unhindered!
        return self.substep_limit(angle_rad, vel_rad_s, active_nm), moving_nm

    def substep_limit(self, angle_rad: torch.Tensor, vel_rad_s: torch.Tensor, base_active_nm: torch.Tensor) -> torch.Tensor:
        """200 Hz physics-substep worm self-lock check (does NOT advance 50 Hz debounce timers)."""
        if not self.self_locking:
            return base_active_nm
        angle_deg = angle_rad * (180.0 / math.pi)
        self.seated_latched = self.seated_latched | (angle_deg >= self.seat_lock_wheel_deg)
        reversing = vel_rad_s < -self.reverse_vel_tol
        mid_rev_nm = torch.maximum(base_active_nm * self.reverse_lock_mult, base_active_nm)
        seat_nm = torch.full_like(base_active_nm, self.seat_lock_nm)
        rev_hold_nm = torch.where(self.seated_latched, torch.maximum(seat_nm, mid_rev_nm), mid_rev_nm)
        return torch.where(reversing, rev_hold_nm, base_active_nm)


if __name__ == "__main__":
    # Quick local CPU parity + worm self-locking unit test!
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets-dir", type=Path, default=None)
    ap.add_argument("--params", type=Path, default=None)
    args, _ = ap.parse_known_args()
    p = args.params or ((args.assets_dir / "bray-7100-dn050-npt-ftg42l/params.json") if args.assets_dir else Path("nonexistent.json"))
    if p.is_file():
        card = json.loads(p.read_text(encoding="utf-8"))
    else:
        card = {
            "motion": {"gear_ratio": 42.0, "ball_travel_deg": 90.0},
            "resistance": {
                "efficiency": 0.25,
                "rest_model": "current_angle_max_at_rest",
                "stem_close": [[0.0, 41.0], [15.0, 30.75], [75.0, 30.75], [90.0, 36.9]],
                "stem_open": [[0.0, 41.0], [15.0, 30.75], [90.0, 30.75]],
            },
        }
    g = TensorPassiveGear(card, num_envs=4, dt=0.005, device="cpu")
    ang_rad = torch.tensor([0.0, math.radians(630.0), math.radians(1890.0), math.radians(3780.0)])
    vel_fwd = torch.tensor([0.0, 1.0, 1.0, 1.0])
    eff = card["resistance"]["efficiency"]
    # Substep 1: breakaway stiction active before start_hold_s (0.08 s) debounce elapses
    tau0, lim0 = g.compute_passive_torque(ang_rad, vel_fwd)
    assert abs(lim0[0].item() - 41.0 / (42 * eff)) < 1e-4
    assert abs(lim0[1].item() - 41.0 / (42 * eff)) < 1e-4
    # Advance 20 substeps (0.10 s > start_hold_s) so moving envs [1, 2, 3] transition to dynamic running friction!
    for _ in range(20):
        tau, lim = g.compute_passive_torque(ang_rad, vel_fwd)
    print("Forward wheel angles (deg):", (ang_rad * 180 / math.pi).tolist())
    print("Forward dynamic limits (Nm):", [round(x, 4) for x in lim.tolist()])
    assert abs(lim[0].item() - 41.0 / (42 * eff)) < 1e-4
    assert abs(lim[1].item() - 30.75 / (42 * eff)) < 1e-4
    assert abs(lim[3].item() - 36.9 / (42 * eff)) < 1e-4
    assert torch.all(tau * vel_fwd <= 1e-7), "Passive energy check failed!"

    # Reverse / springback self-lock check: env 3 reached 90 deg ball (3780 deg wheel), env 1 mid-stroke (15 deg ball)
    vel_rev = torch.tensor([-0.15, -0.15, 0.5, -0.05])
    tau_rev, lim_rev = g.compute_passive_torque(ang_rad, vel_rev)
    print("Reverse/hold limits (Nm):", [round(x, 4) for x in lim_rev.tolist()])
    assert lim_rev[3].item() >= 60.0 - 1e-4, "Seated worm self-lock failed!"
    assert lim_rev[1].item() > 3.0 * lim[1].item(), "Mid-stroke anti-backdrive failed!"
    assert abs(lim_rev[2].item() - lim[2].item()) < 1e-4, "Forward closing resistance should remain unchanged!"
    assert torch.all(tau_rev * vel_rev <= 1e-7), "Reverse passive energy check failed!"
    print("PARITY_AND_WORM_SELFLOCK_ASSERT_PASS!")
