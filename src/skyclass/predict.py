"""Prediction helpers shared by the demo and offline tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from joblib import load

from skyclass.config import (
    FORBIDDEN_FEATURE_COLUMNS,
    MAGNITUDE_INPUT_COLUMNS,
    MAGNITUDE_MAX,
    MAGNITUDE_MIN,
    MODEL_PATH,
    PHOTOMETRY_COLUMNS,
    SAMPLE_DATA_PATH,
)
from skyclass.features import compute_features


def validate_photometry_input(frame: pd.DataFrame, *, max_rows: int | None = None) -> None:
    forbidden = sorted(set(frame.columns).intersection(FORBIDDEN_FEATURE_COLUMNS))
    if forbidden:
        raise ValueError(f"Input includes forbidden ID, analysis, or spectroscopic columns: {forbidden}")
    missing = sorted(set(PHOTOMETRY_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Input is missing required photometry columns: {missing}")
    non_numeric = [
        name
        for name in PHOTOMETRY_COLUMNS
        if not pd.api.types.is_numeric_dtype(frame[name])
    ]
    if non_numeric:
        raise ValueError(f"Photometry columns must be numeric: {non_numeric}")
    unexpected = sorted(set(frame.columns) - set(PHOTOMETRY_COLUMNS))
    if unexpected:
        raise ValueError(f"Unexpected columns are not accepted: {unexpected}")
    if max_rows is not None and len(frame) > max_rows:
        raise ValueError(f"Upload has {len(frame)} rows; maximum allowed is {max_rows}")


def predict_frame(model_bundle: dict[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    """Return class labels and calibrated probabilities for photometry rows."""
    validate_photometry_input(frame)
    features = compute_features(frame)
    model = model_bundle["model"]
    probabilities = model.predict_proba(features)
    predictions = model.predict(features)
    classes = list(model.classes_)
    result = pd.DataFrame({"predicted_class": predictions})
    result["confidence"] = probabilities.max(axis=1)
    for index, label in enumerate(classes):
        result[f"probability_{label}"] = probabilities[:, index]
    return result


def prediction_reliability_warnings(
    observation: Mapping[str, float] | pd.DataFrame,
    model_bundle: dict[str, Any],
) -> list[str]:
    """Describe inputs outside the magnitude or training-colour domain."""
    training_ranges = model_bundle.get("metadata", {}).get("training_color_ranges")
    if not training_ranges:
        raise ValueError("Saved model metadata is missing its training colour ranges")

    frame = (
        pd.DataFrame([observation])
        if isinstance(observation, Mapping)
        else observation
    )
    warnings = []
    out_of_range_magnitudes = []
    for column in MAGNITUDE_INPUT_COLUMNS:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        out_of_range = (
            ~np.isfinite(values)
            | (values < MAGNITUDE_MIN)
            | (values > MAGNITUDE_MAX)
        )
        if out_of_range.any():
            if len(frame) == 1:
                details = f"{column}={values[0]:g}"
            else:
                row_numbers = (np.flatnonzero(out_of_range)[:5] + 1).tolist()
                details = (
                    f"{column} outside range on {int(out_of_range.sum())} row(s); "
                    f"first rows {row_numbers}"
                )
            out_of_range_magnitudes.append(details)
    if out_of_range_magnitudes:
        warnings.append(
            "Prediction is unreliable: input magnitudes outside "
            f"{MAGNITUDE_MIN:g} to {MAGNITUDE_MAX:g} are "
            + ", ".join(out_of_range_magnitudes)
            + "."
        )

    features = compute_features(frame)
    out_of_range_colours = []
    for name, bounds in training_ranges.items():
        if name not in features or not {"min", "max"}.issubset(bounds):
            raise ValueError(f"Saved model has invalid training colour range for {name!r}")
        values = pd.to_numeric(features[name], errors="coerce").to_numpy(dtype=float)
        out_of_range = (
            ~np.isfinite(values)
            | (values < float(bounds["min"]))
            | (values > float(bounds["max"]))
        )
        if out_of_range.any():
            if len(frame) == 1:
                details = f"{name}={values[0]:g}"
            else:
                row_numbers = (np.flatnonzero(out_of_range)[:5] + 1).tolist()
                details = (
                    f"{name} outside training range on {int(out_of_range.sum())} "
                    f"row(s); first rows {row_numbers}"
                )
            out_of_range_colours.append(details)
    if out_of_range_colours:
        warnings.append(
            "Prediction is unreliable: colours outside the training ranges are "
            + ", ".join(out_of_range_colours)
            + "."
        )
    return warnings


def predict_observation(model_bundle: dict[str, Any], observation: dict[str, float]) -> dict[str, Any]:
    """Predict one object from the numeric raw-photometry form values."""
    frame = pd.DataFrame([observation])
    result = predict_frame(model_bundle, frame).iloc[0].to_dict()
    return result


def load_example_observation(path: Path = SAMPLE_DATA_PATH) -> dict[str, float]:
    """Load one real photometry example for the UI and offline test."""
    if not path.exists():
        raise FileNotFoundError(f"Real example rows are unavailable: {path}")
    sample = pd.read_csv(path)
    if sample.empty:
        raise ValueError(f"Real example sample is empty: {path}")
    row = sample.loc[:, list(PHOTOMETRY_COLUMNS)].iloc[0]
    return {name: float(value) for name, value in row.items()}


def load_model(path: Path = MODEL_PATH) -> dict[str, Any]:
    """Load a previously trained model bundle; this never retrains."""
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run `python scripts/run_all.py` first."
        )
    return load(path)
