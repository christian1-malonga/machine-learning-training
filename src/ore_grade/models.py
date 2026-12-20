"""Candidate models, all wrapped in the same preprocessing pipeline."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, NUMERIC


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


def candidates(seed: int = 42) -> dict[str, Pipeline]:
    regressors = {
        "linear_regression": LinearRegression(),
        "ridge": RidgeCV(alphas=[0.01, 0.1, 1, 10, 100]),
        "random_forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=seed),
        "gradient_boosting": GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=seed),
    }
    return {name: Pipeline([("prep", preprocessor()), ("model", model)]) for name, model in regressors.items()}
