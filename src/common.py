"""Shared constants and helpers for the through-wall radar simulation dataset v1.

All lengths are in metres unless stated otherwise.
"""

from __future__ import annotations

import csv
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "sim" / "v1"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

DATASET_VERSION = "v1"
GENERATOR_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# gprMax model constants (frozen for v1)
# ---------------------------------------------------------------------------
DX = 0.008
DOMAIN_X = 3.60
DOMAIN_Y = 2.40
WALL_FRONT_Y = 1.00
SRC_X0 = 0.304          # 38 grid cells; pilot used 0.300, shifted 4 mm to align
SRC_Y = 0.600
RX_OFFSET = 0.048
TRACE_STEP = 0.048
N_TRACES = 60
F0_HZ = 0.5e9
TIME_WINDOW_S = 35e-9
C0 = 299792458.0
PML_CELLS = 10

# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------
MATERIALS = {
    "gypsum": {"epsr": 2.5, "sigma": 0.01},
    "plywood": {"epsr": 2.2, "sigma": 0.015},
    "brick": {"epsr": 4.5, "sigma": 0.03},
    "concrete": {"epsr": 6.0, "sigma": 0.01},
    "wet_concrete": {"epsr": 8.0, "sigma": 0.04},
}
WALL_MATERIALS = ["gypsum", "brick", "concrete"]
WALL_THICKNESSES = [0.10, 0.20, 0.30]
# Full-matrix design ("v1_full"): 5 materials x 4 thicknesses, wet_concrete is OOD
FULL_WALL_MATERIALS = ["gypsum", "plywood", "brick", "concrete", "wet_concrete"]
FULL_WALL_THICKNESSES = [0.10, 0.20, 0.30, 0.40]
FULL_OOD_MATERIALS = {"wet_concrete"}
OOD_CONFIGS = {("brick", 0.10), ("concrete", 0.30)}

HUMAN = {"epsr": 50.0, "sigma": 1.0}

FURNITURE_TYPES = {
    "table":   {"w": 1.00, "h": 0.75, "material": "wood",   "epsr": 3.0,  "sigma": 0.01},
    "chair":   {"w": 0.45, "h": 0.45, "material": "wood",   "epsr": 3.0,  "sigma": 0.01},
    "cabinet": {"w": 0.60, "h": 1.00, "material": "pec",    "epsr": None, "sigma": None},
    "sofa":    {"w": 1.80, "h": 0.80, "material": "fabric", "epsr": 2.5,  "sigma": 0.005},
}

# ---------------------------------------------------------------------------
# Target sampling
# ---------------------------------------------------------------------------
TARGET_X_RANGE = (0.55, 3.05)
TARGET_Y_MARGIN_BEHIND_WALL = 0.20
TARGET_Y_MAX = 2.05
TARGET_RADII = [0.14, 0.16, 0.18]
MIN_TARGET_SEPARATION = 0.50


def snap(value: float) -> float:
    """Snap a coordinate to the 8 mm grid."""
    return round(value / DX) * DX


def wall_actual_thickness(nominal: float) -> float:
    """Return the thickness actually representable on the 8 mm grid."""
    return int(nominal / DX + 0.5) * DX


def fmt(value: float) -> str:
    """Format a coordinate for a gprMax input file."""
    return f"{value:.3f}"


def scene_dir(scene_id: str, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / scene_id


def as_bool(value) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "y")


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------
def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_scene_tables(data_dir: Path = DATA_DIR):
    """Return (config rows, targets-by-scene, furniture-by-scene)."""
    config = read_csv(data_dir / "config.csv")
    targets = read_csv(data_dir / "targets.csv") if (data_dir / "targets.csv").exists() else []
    furniture = read_csv(data_dir / "furniture.csv") if (data_dir / "furniture.csv").exists() else []

    targets_by_scene: dict[str, list[dict]] = {}
    for row in targets:
        targets_by_scene.setdefault(row["scene_id"], []).append(row)

    furniture_by_scene: dict[str, list[dict]] = {}
    for row in furniture:
        furniture_by_scene.setdefault(row["scene_id"], []).append(row)

    return config, targets_by_scene, furniture_by_scene
