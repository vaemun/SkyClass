"""Reproducible stratified data splitting, model selection, and calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from skyclass.config import SEED
from skyclass.features import FEATURE_NAMES, compute_features


@dataclass(frozen=True)
class DataSplits:
    """Feature/label partitions plus identifiers retained outside model inputs."""

    X_train: pd.DataFrame
    X_validation: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series
    y_test: pd.Series
    ids_train: pd.Series
    ids_validation: pd.Series
    ids_test: pd.Series


def make_splits(frame: pd.DataFrame) -> DataSplits:
    """Create stratified 70/15/15 partitions without putting identifiers in X."""
    features = compute_features(frame)
    labels = frame["class"].reset_index(drop=True).astype(str)
    ids = frame["objID"].reset_index(drop=True)
    indices = np.arange(len(frame))
    train_validation, test_indices = train_test_split(
        indices,
        test_size=0.15,
        random_state=SEED,
        stratify=labels,
    )
    train_indices, validation_indices = train_test_split(
        train_validation,
        test_size=0.15 / 0.85,
        random_state=SEED,
        stratify=labels.iloc[train_validation],
    )
    splits = DataSplits(
        X_train=features.iloc[train_indices].reset_index(drop=True),
        X_validation=features.iloc[validation_indices].reset_index(drop=True),
        X_test=features.iloc[test_indices].reset_index(drop=True),
        y_train=labels.iloc[train_indices].reset_index(drop=True),
        y_validation=labels.iloc[validation_indices].reset_index(drop=True),
        y_test=labels.iloc[test_indices].reset_index(drop=True),
        ids_train=ids.iloc[train_indices].reset_index(drop=True),
        ids_validation=ids.iloc[validation_indices].reset_index(drop=True),
        ids_test=ids.iloc[test_indices].reset_index(drop=True),
    )
    if set(FEATURE_NAMES) != set(splits.X_train.columns):
        raise AssertionError("Training feature set differs from the declared feature list")
    partitions = [set(splits.ids_train), set(splits.ids_validation), set(splits.ids_test)]
    if any(partitions[i].intersection(partitions[j]) for i in range(3) for j in range(i + 1, 3)):
        raise AssertionError("Object identifiers overlap between data partitions")
    return splits


def _pipeline(classifier: Any, *, scale: bool = False) -> Pipeline:
    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True))
    ]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", classifier))
    return Pipeline(steps)


def _model_candidates() -> dict[str, list[dict[str, Any]]]:
    return {
        "random_forest": [
            {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1},
            {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 2},
        ],
        "hist_gradient_boosting": [
            {"max_iter": 100, "max_leaf_nodes": 15},
            {"max_iter": 150, "max_leaf_nodes": 31},
        ],
    }


def _estimator(name: str, params: dict[str, Any] | None = None) -> Pipeline:
    params = params or {}
    if name == "majority_baseline":
        return _pipeline(DummyClassifier(strategy="most_frequent"))
    if name == "logistic_baseline":
        return _pipeline(
            LogisticRegression(
                C=1.0,
                class_weight="balanced",
                max_iter=5000,
                random_state=SEED,
                solver="saga",
            ),
            scale=True,
        )
    if name == "random_forest":
        return _pipeline(
            RandomForestClassifier(
                class_weight="balanced_subsample",
                n_jobs=1,
                random_state=SEED,
                **params,
            )
        )
    if name == "hist_gradient_boosting":
        return _pipeline(
            HistGradientBoostingClassifier(
                class_weight="balanced",
                early_stopping=False,
                random_state=SEED,
                **params,
            )
        )
    raise ValueError(f"Unknown model: {name}")


def fit_models(splits: DataSplits) -> dict[str, Any]:
    """Tune on validation only, refit on train+validation, then calibrate winner."""
    majority_validation = _estimator("majority_baseline").fit(
        splits.X_train, splits.y_train
    )
    validation_scores: dict[str, float] = {
        "majority_baseline": float(
            f1_score(
                splits.y_validation,
                majority_validation.predict(splits.X_validation),
                labels=sorted(splits.y_train.unique()),
                average="macro",
                zero_division=0,
            )
        )
    }
    selected_params: dict[str, dict[str, Any]] = {"majority_baseline": {}}
    validation_estimators: dict[str, Pipeline] = {}
    validation_estimators["logistic_baseline"] = _estimator("logistic_baseline").fit(
        splits.X_train, splits.y_train
    )
    validation_scores["logistic_baseline"] = float(
        f1_score(
            splits.y_validation,
            validation_estimators["logistic_baseline"].predict(splits.X_validation),
            labels=sorted(splits.y_train.unique()),
            average="macro",
            zero_division=0,
        )
    )
    selected_params["logistic_baseline"] = {"C": 1.0}

    for model_name, candidates in _model_candidates().items():
        best_score = -1.0
        for params in candidates:
            candidate = _estimator(model_name, params).fit(splits.X_train, splits.y_train)
            score = float(
                f1_score(
                    splits.y_validation,
                    candidate.predict(splits.X_validation),
                    labels=sorted(splits.y_train.unique()),
                    average="macro",
                    zero_division=0,
                )
            )
            if score > best_score:
                best_score = score
                validation_estimators[model_name] = candidate
                selected_params[model_name] = dict(params)
        validation_scores[model_name] = best_score

    winner = max(
        (name for name in validation_scores if name != "majority_baseline"),
        key=validation_scores.get,
    )
    development_X = pd.concat(
        [splits.X_train, splits.X_validation], ignore_index=True
    )
    development_y = pd.concat(
        [splits.y_train, splits.y_validation], ignore_index=True
    )
    fitted_models: dict[str, Any] = {}
    for model_name in ("majority_baseline", "logistic_baseline", *tuple(_model_candidates())):
        params = selected_params.get(model_name, {})
        fitted_models[model_name] = _estimator(model_name, params).fit(
            development_X, development_y
        )

    selected_base = _estimator(winner, selected_params[winner])
    calibrated_model = CalibratedClassifierCV(
        estimator=selected_base,
        method="sigmoid",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
    )
    calibrated_model.fit(development_X, development_y)
    fitted_models[winner] = calibrated_model

    return {
        "models": fitted_models,
        "best_model_name": winner,
        "best_model": calibrated_model,
        "best_params": selected_params[winner],
        "validation_macro_f1": validation_scores,
        "selected_params": selected_params,
        "validation_estimators": validation_estimators,
        "development_X": development_X,
        "development_y": development_y,
    }
