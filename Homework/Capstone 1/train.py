"""
ResolveIQ training pipeline.

Trains:
1. Resolution-time regression using log1p-transformed target.
2. Extended-resolution classification using a training-derived 75th-percentile threshold.

The chronological split is:
- Train: 2019–2021
- Validation: 2022

The 2023 test period is deliberately excluded from this script so it remains
reserved for final evaluation and is not used for model fitting or selection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42
SUPPORT_TYPES = ["Ticket", "Service", "HD Service"]

CATEGORICAL_FEATURES = ["issue_type", "issue_priority", "issue_proj"]
NUMERICAL_FEATURES = [
    "created_month",
    "created_day_of_week",
    "created_hour",
    "created_is_weekend",
]
FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
TARGET = "resolution_hours"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train ResolveIQ regression and classification models."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/issues.csv"),
        help="Path to the Mendeley issues.csv file (default: data/issues.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts"),
        help="Directory in which model artefacts and metadata are saved.",
    )
    return parser.parse_args()


def load_and_prepare_data(data_path: Path) -> pd.DataFrame:
    """Load source data, parse timestamps, define target and intake-time features."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}. "
            "Place issues.csv in the data/ directory or pass --data."
        )

    data = pd.read_csv(data_path, low_memory=False)

    required_columns = {
        "issue_created",
        "issue_resolution_date",
        "issue_type",
        "issue_priority",
        "issue_proj",
    }
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing_columns)}"
        )

    # Parse mixed timestamp formats consistently as UTC.
    for column in ["issue_created", "issue_resolution_date"]:
        data[column] = pd.to_datetime(
            data[column],
            format="mixed",
            errors="coerce",
            utc=True,
        )

    # Regression target: elapsed wall-clock hours from creation to resolution.
    data[TARGET] = (
        data["issue_resolution_date"] - data["issue_created"]
    ).dt.total_seconds() / 3600

    data = data.loc[
        data["issue_created"].notna()
        & data[TARGET].notna()
        & (data[TARGET] > 0)
        & data["issue_type"].isin(SUPPORT_TYPES)
    ].copy()

    data["created_year"] = data["issue_created"].dt.year
    data["created_month"] = data["issue_created"].dt.month
    data["created_day_of_week"] = data["issue_created"].dt.day_of_week
    data["created_hour"] = data["issue_created"].dt.hour
    data["created_is_weekend"] = (
        data["created_day_of_week"] >= 5
    ).astype(int)

    # Keep only the contemporary modelling window used in the notebook.
    data = data.loc[data["created_year"].between(2019, 2023)].copy()

    # Make categorical inputs explicit strings, including missing categories.
    for column in CATEGORICAL_FEATURES:
        data[column] = data[column].fillna("unknown").astype(str)

    return data


def make_preprocessor() -> ColumnTransformer:
    """Create preprocessing that is fitted only on training data."""
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("numerical", StandardScaler(), NUMERICAL_FEATURES),
        ]
    )


def evaluate_regression(y_true: pd.Series, predictions: np.ndarray) -> dict:
    return {
        "mae_hours": float(mean_absolute_error(y_true, predictions)),
        "rmse_hours": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "r2": float(r2_score(y_true, predictions)),
    }


def evaluate_classification(
    y_true: pd.Series,
    predictions: np.ndarray,
    probabilities: np.ndarray,
) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
    }


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    data = load_and_prepare_data(args.data)

    # Chronological split. 2023 is intentionally not used below.
    train = data.loc[data["created_year"].between(2019, 2021)].copy()
    validation = data.loc[data["created_year"] == 2022].copy()
    test_holdout = data.loc[data["created_year"] == 2023].copy()

    if train.empty or validation.empty or test_holdout.empty:
        raise ValueError(
            "Expected non-empty 2019–2021 train, 2022 validation, "
            "and 2023 holdout periods. Check dataset coverage."
        )

    X_train = train[FEATURES]
    X_validation = validation[FEATURES]
    y_train_reg = train[TARGET]
    y_validation_reg = validation[TARGET]

    # The threshold is learned from training data only, then reused unchanged.
    resolution_threshold = float(y_train_reg.quantile(0.75))
    y_train_clf = (y_train_reg > resolution_threshold).astype(int)
    y_validation_clf = (
        y_validation_reg > resolution_threshold
    ).astype(int)

    preprocessor = make_preprocessor()

    # Regression candidate selected from validation experiments.
    regression_model = TransformedTargetRegressor(
        regressor=Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", LinearRegression()),
            ]
        ),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    regression_model.fit(X_train, y_train_reg)
    regression_validation_predictions = regression_model.predict(X_validation)

    # Classification candidate selected from validation experiments.
    classification_model = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    classification_model.fit(X_train, y_train_clf)

    classification_validation_probabilities = (
        classification_model.predict_proba(X_validation)[:, 1]
    )
    selected_threshold = 0.40
    classification_validation_predictions = (
        classification_validation_probabilities >= selected_threshold
    ).astype(int)

    # Save complete pipelines so inference performs the same preprocessing.
    joblib.dump(
        regression_model,
        args.output / "regression_model.joblib",
    )
    joblib.dump(
        classification_model,
        args.output / "classification_model.joblib",
    )

    metadata = {
        "project": "ResolveIQ",
        "target": TARGET,
        "classification_target": (
            "resolution_hours greater than the training 75th percentile"
        ),
        "resolution_threshold_hours": resolution_threshold,
        "classification_probability_threshold": selected_threshold,
        "features": FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "numerical_features": NUMERICAL_FEATURES,
        "support_types": SUPPORT_TYPES,
        "split": {
            "train_years": [2019, 2021],
            "validation_year": 2022,
            "reserved_test_year": 2023,
            "train_records": int(len(train)),
            "validation_records": int(len(validation)),
            "reserved_test_records": int(len(test_holdout)),
        },
        "validation_metrics": {
            "regression": evaluate_regression(
                y_validation_reg,
                regression_validation_predictions,
            ),
            "classification": evaluate_classification(
                y_validation_clf,
                classification_validation_predictions,
                classification_validation_probabilities,
            ),
        },
        "models": {
            "regression": "LinearRegression with log1p target transformation",
            "classification": (
                "LogisticRegression with class_weight='balanced'"
            ),
        },
        "random_state": RANDOM_STATE,
        "notes": [
            "The 2023 holdout is not used for fitting or model selection.",
            "The extended-resolution threshold is data-derived, not an official SLA.",
            "Project identity may not generalise to projects unseen during training.",
        ],
    }

    with (args.output / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("ResolveIQ training completed.")
    print(f"Training records: {len(train):,}")
    print(f"Validation records: {len(validation):,}")
    print(f"Reserved 2023 test records: {len(test_holdout):,}")
    print(f"Training-derived resolution threshold: {resolution_threshold:.2f} hours")
    print("\nValidation regression metrics:")
    print(json.dumps(metadata["validation_metrics"]["regression"], indent=2))
    print("\nValidation classification metrics at threshold 0.40:")
    print(json.dumps(metadata["validation_metrics"]["classification"], indent=2))
    print(f"\nSaved artefacts to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
