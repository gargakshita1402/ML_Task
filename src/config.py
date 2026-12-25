"""Shared paths, constants, random seeds, and schema helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional
import os
import random

# Project paths (relative to repo root)
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = ROOT_DIR / "outputs"
PLOTS_DIR = OUTPUT_DIR / "plots"

# Expected raw counts from the task brief
EXPECTED_TRAIN_ROWS = 26183
EXPECTED_TEST_ROWS = 5798
EXPECTED_PREDICT_ROWS = 1334

# Reproducibility
SEED = 42

# Timezone & validation date boundaries (month/day so any year works seamlessly)
PARIS_TZ = "Europe/Paris"
TRAIN_START_MD = (2, 1)    # 1 Feb
TRAIN_FIT_END_MD = (2, 17) # 17 Feb (inclusive)
VAL_START_MD = (2, 18)     # 18 Feb
VAL_END_MD = (2, 21)       # 21 Feb (inclusive)
TEST_START_MD = (2, 22)    # 22 Feb
TEST_END_MD = (3, 2)       # 2 Mar (inclusive)

# Network detection defaults
MEETING_STOP_MIN = 10.0
DEFAULT_N_SHUFFLES = 1000
TOP_LOOKALIKES = 5

# Common sentinel values representing missingness
SENTINEL_NUMERIC = {-999, -99, -1, 999, 9999, 99999, -9999}
SENTINEL_STRINGS = {
    "", "na", "n/a", "nan", "none", "null", "nil", "missing",
    "unknown", "unk", "-", "--", "?", "err", "error", "inf", "-inf",
}

# Canonical column name -> possible aliases in raw CSVs
COLUMN_ALIASES: Dict[str, List[str]] = {
    "row_id": ["row_id", "rowid", "id", "record_id"],
    "taxi_id": ["taxi_id", "taxiid", "cab_id", "vehicle_id", "driver_id", "taxi"],
    "timestamp": ["timestamp", "datetime", "date_time", "hour_ts", "ts", "time", "hour_start"],
    "zone": ["zone", "zone_name", "district", "area", "borough", "arrondissement"],
    "km_driven": ["km_driven", "km", "distance_km", "dist_km", "kilometers"],
    "next_hour_km": ["next_hour_km", "target", "target_km", "next_km", "next_hr_km"],
    "to_predict": ["to_predict", "is_predict", "predict_flag", "predict", "is_target"],
    "active_min": ["active_min", "active_minutes", "driving_min", "active_time_min"],
    "idle_min": ["idle_min", "idle_minutes", "waiting_min", "idle_time_min"],
    "n_stops": ["n_stops", "num_stops", "stops", "stop_count"],
    "longest_stop_min": ["longest_stop_min", "max_stop_min", "longest_stop", "max_stop"],
    "avg_speed": ["avg_speed", "avg_speed_kmh", "mean_speed", "mean_speed_kmh", "speed_avg"],
    "max_speed": ["max_speed", "max_speed_kmh", "peak_speed", "speed_max"],
    "gps_jitter": ["gps_jitter", "gps_jitter_m", "jitter", "jitter_m", "gps_noise"],
    "shift_total_km": ["shift_total_km", "shift_km_total", "total_shift_km", "shift_km"],
    "shift_id": ["shift_id", "shift"],
}

NUMERIC_COLS = [
    "km_driven",
    "next_hour_km",
    "active_min",
    "idle_min",
    "n_stops",
    "longest_stop_min",
    "avg_speed",
    "max_speed",
    "gps_jitter",
    "shift_total_km",
]


def set_seed(seed: int = SEED) -> None:
    """Set deterministic seeds for Python and NumPy."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass


def ensure_dirs(*paths: Path) -> None:
    """Create directories if they do not already exist."""
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)


def normalize_col_name(col: str) -> str:
    return col.strip().lower().replace(" ", "_").replace("-", "_")


def build_column_rename_map(columns: Iterable[str]) -> Dict[str, str]:
    """Map raw CSV headers to canonical column names where matched."""
    alias_lookup: Dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            alias_lookup[normalize_col_name(alias)] = canonical

    rename_map: Dict[str, str] = {}
    used_targets = set()
    for col in columns:
        norm = normalize_col_name(col)
        target = alias_lookup.get(norm)
        if target and target not in used_targets:
            rename_map[col] = target
            used_targets.add(target)
    return rename_map


def present_cols(df_cols: Iterable[str], candidates: List[str]) -> List[str]:
    """Return subset of candidates present in df_cols, preserving order."""
    s = set(df_cols)
    return [c for c in candidates if c in s]


def get_data_year(ts_series) -> int:
    """Infer dataset year dynamically from a timestamp Series."""
    import pandas as pd

    valid = pd.to_datetime(ts_series, errors="coerce").dropna()
    if valid.empty:
        return 2026
    # Use mode year (most common across dataset, ignoring any edge Dec/Jan anomalies)
    return int(valid.dt.year.mode().iloc[0])


def make_date(year: int, md: tuple[int, int]):
    """Build a pandas Timestamp for (year, month, day)."""
    import pandas as pd

    return pd.Timestamp(year=year, month=md[0], day=md[1])
