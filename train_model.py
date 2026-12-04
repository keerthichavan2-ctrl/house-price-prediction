"""Train and evaluate a leakage-safe house-price regression pipeline.

Run with: python train_model.py
The script downloads California Housing when available and otherwise uses a
deterministic synthetic fallback so the project remains runnable offline.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyRegressor

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
RANDOM_STATE = 42
FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population",
    "AveOccup", "Latitude", "Longitude", "NeighborhoodType",
]
TARGET = "MedHouseValue"


def _synthetic_housing(n: int = 3_000) -> tuple[pd.DataFrame, pd.Series]:
    """Create a realistic, deterministic fallback when downloads are unavailable."""
    rng = np.random.default_rng(RANDOM_STATE)
    frame = pd.DataFrame({
        "MedInc": rng.uniform(1.0, 15.0, n),
        "HouseAge": rng.uniform(1, 52, n),
        "AveRooms": rng.uniform(2, 12, n),
        "AveBedrms": rng.uniform(0.5, 4, n),
        "Population": rng.lognormal(6.0, 0.65, n),
        "AveOccup": rng.uniform(1.0, 7.0, n),
        "Latitude": rng.uniform(32.5, 42.0, n),
        "Longitude": rng.uniform(-124.3, -114.1, n),
        "NeighborhoodType": rng.choice(["Urban", "Suburban", "Rural"], n, p=[.4, .45, .15]),
    })
    location_bonus = (38 - frame.Latitude) * 0.12 + (frame.Longitude + 119) * 0.08
    y = (0.45 * frame.MedInc + 0.004 * frame.AveRooms - 0.002 * frame.HouseAge
         + location_bonus + rng.normal(0, 0.25, n)).clip(0.35, 5.0)
    return frame, pd.Series(y, name=TARGET)


def load_data() -> tuple[pd.DataFrame, pd.Series, str]:
    try:
        bunch = fetch_california_housing(as_frame=True, download_if_missing=True)
        frame = bunch.data.copy()
        frame["NeighborhoodType"] = pd.cut(
            frame["MedInc"], bins=[-np.inf, 3.5, 6.5, np.inf],
            labels=["Rural", "Suburban", "Urban"],
        ).astype("object")
        target = bunch.target.rename(TARGET)
        source = "California Housing dataset"
    except Exception as exc:  # offline-friendly by design
        frame, target = _synthetic_housing()
        source = f"Deterministic synthetic fallback (dataset download unavailable: {type(exc).__name__})"

    # Simulate a small amount of missingness to exercise preprocessing.
    rng = np.random.default_rng(RANDOM_STATE)
    missing_mask = rng.random(frame.shape) < 0.01
    frame = frame.mask(missing_mask)
    return frame[FEATURES], target, source


def build_preprocessor() -> ColumnTransformer:
    numeric = [f for f in FEATURES if f != "NeighborhoodType"]
    categorical = ["NeighborhoodType"]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])


def metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def save_plots(y_test, predictions, model_pipe, x_test, y_test_series) -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test, predictions, alpha=.35, color="#8b5cf6", edgecolors="none")
    low, high = min(y_test.min(), predictions.min()), max(y_test.max(), predictions.max())
    ax.plot([low, high], [low, high], "--", color="#ec4899", linewidth=2)
    ax.set(xlabel="Actual value", ylabel="Predicted value", title="Actual vs predicted prices")
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "actual_vs_predicted.png", dpi=160)
    plt.close(fig)

    result = permutation_importance(model_pipe, x_test, y_test_series, n_repeats=5,
                                    random_state=RANDOM_STATE, scoring="neg_root_mean_squared_error")
    importance = pd.Series(result.importances_mean, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    importance.plot.barh(ax=ax, color="#06b6d4")
    ax.set(title="Permutation feature importance", xlabel="Decrease in score when shuffled")
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "feature_importance.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    x, y, source = load_data()
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=.2, random_state=RANDOM_STATE
    )
    preprocessor = build_preprocessor()
    candidates = {
        "baseline": Pipeline([("model", DummyRegressor(strategy="mean"))]),
        "ridge": Pipeline([("preprocess", preprocessor), ("model", Ridge(alpha=1.0))]),
        "random_forest": Pipeline([
            ("preprocess", preprocessor),
            ("model", RandomForestRegressor(n_estimators=180, min_samples_leaf=2,
                                              random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
    }
    report = {"dataset_source": source, "n_rows": int(len(x)), "models": {}}
    best_name, best_rmse, best_pipe = None, float("inf"), None
    for name, pipe in candidates.items():
        pipe.fit(x_train, y_train)
        scores = metrics(y_test, pipe.predict(x_test))
        report["models"][name] = scores
        if name != "baseline" and scores["RMSE"] < best_rmse:
            best_name, best_rmse, best_pipe = name, scores["RMSE"], pipe

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(best_pipe, x_train, y_train, cv=cv,
                                scoring="neg_root_mean_squared_error", n_jobs=-1)
    report["selected_model"] = best_name
    report["cross_validation_rmse_mean"] = float(-cv_scores.mean())
    report["cross_validation_rmse_std"] = float(cv_scores.std())
    joblib.dump(best_pipe, ARTIFACTS / "house_price_model.joblib")
    save_plots(y_test.to_numpy(), best_pipe.predict(x_test), best_pipe, x_test, y_test)
    (ARTIFACTS / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

