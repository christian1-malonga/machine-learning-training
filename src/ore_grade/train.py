"""Compare models with cross-validation, keep the best, evaluate it on a held-out test set.

    python -m ore_grade.train            # writes models/ore_grade.joblib and reports/

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.model_selection import KFold, cross_validate, train_test_split  # noqa: E402

from .data import DATA_FILE, FEATURES, ROOT, load, split_xy  # noqa: E402
from .models import candidates  # noqa: E402

MODEL_FILE = ROOT / "models" / "ore_grade.joblib"
REPORTS = ROOT / "reports"


def metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def run(data_path: Path = DATA_FILE, model_path: Path = MODEL_FILE, reports: Path = REPORTS, seed: int = 42, plots: bool = True) -> dict:
    X, y = split_xy(load(data_path))
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)

    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    comparison = {}
    for name, pipeline in candidates(seed).items():
        scores = cross_validate(pipeline, X_train, y_train, cv=folds, scoring=("neg_mean_absolute_error", "r2"))
        comparison[name] = {"cv_mae": float(-scores["test_neg_mean_absolute_error"].mean()), "cv_r2": float(scores["test_r2"].mean())}
    best_name = min(comparison, key=lambda n: comparison[n]["cv_mae"])

    best = candidates(seed)[best_name].fit(X_train, y_train)
    test = metrics(y_test, best.predict(X_test))
    baseline = metrics(y_test, np.full(len(y_test), y_train.mean()))  # always predict the mean
    importance = permutation_importance(best, X_test, y_test, n_repeats=20, random_state=seed, scoring="neg_mean_absolute_error")
    ranking = dict(sorted(zip(FEATURES, importance.importances_mean.round(4).tolist()), key=lambda kv: -kv[1]))

    final = candidates(seed)[best_name].fit(X, y)  # refit on all data for use
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, model_path)

    report = {"best_model": best_name, "cross_validation": comparison, "test": test, "baseline_mean": baseline,
              "permutation_importance_mae": ranking, "n_train": len(X_train), "n_test": len(X_test)}
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "metrics.json").write_text(json.dumps(report, indent=2))
    if plots:
        _plots(best, X_test, y_test, ranking, reports / "figures")
    return report


def _plots(model, X_test, y_test, ranking, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    predicted = model.predict(X_test)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(y_test, predicted, color="#2563eb", alpha=0.75, edgecolor="white")
    low, high = float(min(y_test.min(), predicted.min())), float(max(y_test.max(), predicted.max()))
    ax.plot([low, high], [low, high], color="#64748b", linestyle="--", linewidth=1)
    ax.set(xlabel="Actual ore grade (%)", ylabel="Predicted ore grade (%)", title="Held-out test set")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(folder / "predicted_vs_actual.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    names, values = list(ranking)[::-1], list(ranking.values())[::-1]
    ax.barh(names, values, color="#0f766e")
    ax.set(xlabel="Increase in MAE when the feature is shuffled", title="What drives the prediction")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(folder / "feature_importance.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DATA_FILE)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = run(args.data, seed=args.seed)
    print(f"Best model: {report['best_model']}")
    for name, scores in report["cross_validation"].items():
        print(f"  {name:<18} CV MAE {scores['cv_mae']:.3f}   CV R² {scores['cv_r2']:.3f}")
    t, b = report["test"], report["baseline_mean"]
    print(f"Test set: MAE {t['mae']:.3f}  RMSE {t['rmse']:.3f}  R² {t['r2']:.3f}   (baseline MAE {b['mae']:.3f})")
    print(f"Model saved to {MODEL_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
