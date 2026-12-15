"""Configuration loader and spatial grid constants for VigIA-Risco."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
ABLATIONS_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "ablations_loro.yaml"

CLASS_NAMES: dict[int, str] = {
    0: "Estável / Fundo",
    1: "Nova Edificação (+Construção)",
    2: "Corte de Talude / Supressão Vegetal",
    3: "Cicatriz Geomorfológica / Alagamento",
}

CLASS_COLORS_HEX: dict[int, str] = {
    0: "#00000000",
    1: "#ef4444",  # High-alert red for new built-up inside risk sector
    2: "#f59e0b",  # Amber/orange for bare-soil slope cut / clearing
    3: "#8b5cf6",  # Violet for active landslide scar / flood encroachment
}

S2_SR_BANDS: tuple[str, ...] = (
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B11",
    "B12",
)


@dataclass(frozen=True)
class ChipGridSpec:
    """Exact 1:4 dual-resolution UTM grid aligned on 10 m pixel boundaries."""

    sector_id: str
    crs_epsg: int
    minx: float
    miny: float
    maxx: float
    maxy: float
    low_res_gsd: float = 10.0
    high_res_gsd: float = 2.5

    @property
    def extent_m(self) -> float:
        return self.maxx - self.minx

    @property
    def low_res_shape(self) -> tuple[int, int]:
        h = round((self.maxy - self.miny) / self.low_res_gsd)
        w = round((self.maxx - self.minx) / self.low_res_gsd)
        return (h, w)

    @property
    def high_res_shape(self) -> tuple[int, int]:
        h = round((self.maxy - self.miny) / self.high_res_gsd)
        w = round((self.maxx - self.minx) / self.high_res_gsd)
        return (h, w)


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load YAML configuration with optional shallow/nested dictionary overrides."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    if overrides:
        _deep_update(cfg, overrides)
    return cfg


def _deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base
