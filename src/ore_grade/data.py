from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "ore_samples.csv"

NUMERIC = ["density", "sio2_pct", "fe2o3_pct", "al2o3_pct", "depth_m"]
CATEGORICAL = ["rock_type"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "ore_grade_pct"
ROCK_TYPES = ["basalt", "granite", "limestone", "schist"]


def load(path: Path | str = DATA_FILE) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("The dataset contains empty values.")
    return df


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[FEATURES], df[TARGET]
