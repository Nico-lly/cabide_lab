"""Carregamento de configurações YAML e resolução de caminhos do projeto."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"
DEFAULT_SEGMENTATION_CONFIG = CONFIGS_DIR / "segmentation.yaml"


def resolve_path(path: str | Path) -> Path:
    """Caminhos relativos são interpretados a partir da raiz do projeto."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: str | Path = DEFAULT_SEGMENTATION_CONFIG) -> dict[str, Any]:
    with open(resolve_path(path), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # YAML pode ler chaves numéricas como int; padroniza
    cfg["classes"] = {int(k): str(v) for k, v in cfg.get("classes", {}).items()}
    return cfg
