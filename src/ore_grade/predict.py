"""Predict the ore grade of one sample.

    python -m ore_grade.predict --rock granite --density 2.7 --sio2 61 --fe2o3 8 --al2o3 12 --depth 190
"""

from __future__ import annotations

import argparse

import joblib
import pandas as pd

from .data import ROCK_TYPES
from .train import MODEL_FILE


def predict(samples: list[dict], model_path=MODEL_FILE) -> list[float]:
    model = joblib.load(model_path)
    return [round(float(v), 2) for v in model.predict(pd.DataFrame(samples))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rock", choices=ROCK_TYPES, required=True)
    parser.add_argument("--density", type=float, required=True, help="g/cm³")
    parser.add_argument("--sio2", type=float, required=True, help="SiO₂ in %%")
    parser.add_argument("--fe2o3", type=float, required=True, help="Fe₂O₃ in %%")
    parser.add_argument("--al2o3", type=float, required=True, help="Al₂O₃ in %%")
    parser.add_argument("--depth", type=float, required=True, help="metres")
    a = parser.parse_args()
    if not MODEL_FILE.exists():
        raise SystemExit("No trained model yet: run  python -m ore_grade.train  first.")
    sample = {"rock_type": a.rock, "density": a.density, "sio2_pct": a.sio2, "fe2o3_pct": a.fe2o3, "al2o3_pct": a.al2o3, "depth_m": a.depth}
    print(f"Predicted ore grade: {predict([sample])[0]:.2f} %")


if __name__ == "__main__":
    main()
