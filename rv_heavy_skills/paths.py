"""Centralized, zero-hardcoded-path directory resolver for `rv_heavy_skills`."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
INIT_BANKS_DIR = Path(os.environ.get("RV_INIT_BANKS_DIR", str(REPO_ROOT / "init_banks"))).resolve()
DEFAULT_ASSETS_DIR = Path(os.environ.get("RV_ASSETS_DIR", str(REPO_ROOT / "assets"))).resolve()
CONFIGS_DIR = REPO_ROOT / "configs"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
EVAL_REPORTS_DIR = REPO_ROOT / "eval_reports"
DEFAULT_RUNS_DIR = REPO_ROOT / "runs"


def resolve_bank_file(filename: str, assets_dir: str | Path | None = None) -> Path:
    """Resolve an init-bank or pocket-report file from `init_banks/` first, then `assets_dir`."""
    p_init = INIT_BANKS_DIR / filename
    if p_init.is_file():
        return p_init
    if assets_dir is not None:
        p_ast = Path(assets_dir) / filename
        if p_ast.is_file():
            return p_ast
    p_def = DEFAULT_ASSETS_DIR / filename
    if p_def.is_file():
        return p_def
    return p_init
