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
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

from skyclass.config import FORBIDDEN_FEATURE_COLUMNS, SEED
from skyclass.features import FEATURE_NAMES, compute_features

COLOR_FEATURES = ("u_g", "g_r", "r_i", "i_z", "u_r", "g_i")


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


def make_splits(frame: pd.DataFrame, *, seed: int = SEED) -> DataSplits:
    """Create stratified 70/15/15 partitions without putting identifiers in X."""
    features = compute_features(frame)
    forbidden = set(features.columns).intersection(FORBIDDEN_FEATURE_COLUMNS)
    if forbidden:
        raise AssertionError(f"Forbidden columns entered model features: {sorted(forbidden)}")
    labels = frame["class"].reset_index(drop=True).astype(str)
    ids = frame["objID"].reset_index(drop=True)
    indices = np.arange(len(frame))
    train_validation, test_indices = train_test_split(
        indices,
        test_size=0.15,
        random_state=seed,
        stratify=labels,
    )
    train_indices, validation_indices = train_test_split(
        train_validation,
        test_size=0.15 / 0.85,
        random_state=seed,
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
            {"n_estimators": 40, "max_depth": None, "min_samples_leaf": 1},
            {"n_estimators": 40, "max_depth": 16, "min_samples_leaf": 2},
        ],
        "hist_gradient_boosting": [
            {"max_iter": 100, "max_leaf_nodes": 15},
            {"max_iter": 150, "max_leaf_nodes": 31},
        ],
    }


def _estimator(
    name: str,
    params: dict[str, Any] | None = None,
    *,
    seed: int = SEED,
) -> Pipeline:
    params = params or {}
    if name == "majority_baseline":
        return _pipeline(DummyClassifier(strategy="most_frequent"))
    if name == "logistic_baseline":
        return Pipeline(
            [
                (
                    "colors_only",
                    ColumnTransformer(
                        [("colors", "passthrough", list(COLOR_FEATURES))],
                        remainder="drop",
                        verbose_feature_names_out=False,
                    ),
                ),
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=seed,
                        solver="lbfgs",
                    ),
                ),
            ]
        )
    if name in {"random_forest", "random_forest_unweighted", "random_forest_oversampled"}:
        return _pipeline(
            RandomForestClassifier(
                class_weight=(
                    "balanced_subsample"
                    if name == "random_forest"
                    else None
                ),
                n_jobs=1,
                random_state=seed,
                **params,
            )
        )
    if name in {"hist_gradient_boosting", "hist_gradient_boosting_unweighted"}:
        return _pipeline(
            HistGradientBoostingClassifier(
                class_weight="balanced" if name == "hist_gradient_boosting" else None,
                early_stopping=False,
                random_state=seed,
                **params,
            )
        )
    raise ValueError(f"Unknown model: {name}")


def _oversample(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.Series]:
    """Randomly oversample minority classes using training rows only."""
    rng = np.random.default_rng(seed)
    class_indices = [np.flatnonzero(y.to_numpy() == label) for label in sorted(y.unique())]
    target_size = max(len(indices) for indices in class_indices)
    sampled = np.concatenate(
        [
            rng.choice(indices, size=target_size, replace=len(indices) < target_size)
            for indices in class_indices
        ]
    )
    rng.shuffle(sampled)
    return X.iloc[sampled].reset_index(drop=True), y.iloc[sampled].reset_index(drop=True)


def _fit_candidate(
    name: str,
    params: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    *,
    seed: int = SEED,
) -> Pipeline:
    if name == "random_forest_oversampled":
        X_fit, y_fit = _oversample(X, y, seed=seed)
    else:
        X_fit, y_fit = X, y
    return _estimator(name, params, seed=seed).fit(X_fit, y_fit)


def fit_models(splits: DataSplits, *, seed: int = SEED) -> dict[str, Any]:
    """Tune on validation only, refit on train+validation, then calibrate winner."""
    majority_validation = _estimator("majority_baseline", seed=seed).fit(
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
    validation_estimators["logistic_baseline"] = _estimator(
        "logistic_baseline", seed=seed
    ).fit(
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

    selection_names = tuple(_model_candidates())
    for model_name, candidates in _model_candidates().items():
        best_score = -1.0
        for params in candidates:
            candidate = _fit_candidate(
                model_name, params, splits.X_train, splits.y_train, seed=seed
            )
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

    for model_name, base_name in (
        ("random_forest_unweighted", "random_forest"),
        ("hist_gradient_boosting_unweighted", "hist_gradient_boosting"),
        ("random_forest_oversampled", "random_forest"),
    ):
        params = dict(selected_params[base_name])
        estimator = _fit_candidate(
            model_name, params, splits.X_train, splits.y_train, seed=seed
        )
        validation_estimators[model_name] = estimator
        selected_params[model_name] = params
        validation_scores[model_name] = float(
            f1_score(
                splits.y_validation,
                estimator.predict(splits.X_validation),
                labels=sorted(splits.y_train.unique()),
                average="macro",
                zero_division=0,
            )
        )

    winner = max(
        (
            name
            for name in ("logistic_baseline", "random_forest", "hist_gradient_boosting")
        ),
        key=validation_scores.get,
    )
    development_X = pd.concat(
        [splits.X_train, splits.X_validation], ignore_index=True
    )
    development_y = pd.concat(
        [splits.y_train, splits.y_validation], ignore_index=True
    )
    fitted_models: dict[str, Any] = {}
    all_names = (
        "majority_baseline",
        "logistic_baseline",
        "random_forest",
        "hist_gradient_boosting",
        "random_forest_unweighted",
        "hist_gradient_boosting_unweighted",
        "random_forest_oversampled",
    )
    for model_name in all_names:
        params = selected_params.get(model_name)
        if params is None:
            base_name = model_name.removesuffix("_unweighted").removesuffix("_oversampled")
            params = selected_params.get(base_name, {})
        fitted_models[model_name] = _fit_candidate(
            model_name, params, development_X, development_y, seed=seed
        )

    selected_base = _estimator(winner, selected_params[winner], seed=seed)
    calibrated_model = CalibratedClassifierCV(
        estimator=selected_base,
        method="sigmoid",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=seed),
    )
    calibrated_model.fit(development_X, development_y)
    fitted_models[winner] = calibrated_model

    return {
        "seed": seed,
        "models": fitted_models,
        "best_model_name": winner,
        "best_model": calibrated_model,
        "best_params": selected_params[winner],
        "validation_macro_f1": validation_scores,
        "selected_params": selected_params,
        "validation_estimators": validation_estimators,
        "development_X": development_X,
        "development_y": development_y,
        "selection_names": selection_names,
    }
