"""Real SDSS DR17 data loading and transparent quality-cut accounting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from skyclass.config import (
    ACQUIRED_DATA_PATH,
    ACQUISITION_METADATA_PATH,
    ANALYSIS_COLUMNS,
    CLASS_ORDER,
    ERROR_COLUMNS,
    EXTINCTION_COLUMNS,
    MAGNITUDE_COLUMNS,
    MODEL_MAG_COLUMNS,
    PHOTOMETRY_COLUMNS,
    QUALITY_CUT_ORDER,
    SAMPLE_DATA_PATH,
)

LABEL_COLUMN = "class"
REQUIRED_COLUMNS = (
    *ANALYSIS_COLUMNS,
    LABEL_COLUMN,
    *PHOTOMETRY_COLUMNS,
    *MODEL_MAG_COLUMNS,
    "zWarning",
    "sciencePrimary",
    "clean_photometry",
)


def clean_photometry_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply ordered label, quality, duplicate, and magnitude cuts.

    Quality counts are mutually exclusive in the order recorded, so their sum
    with the final row count equals the number of input rows.
    """
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Input data is missing required SDSS columns: {missing}")

    cleaned = frame.copy()
    initial_rows = len(cleaned)
    cut_counts: dict[str, int] = {}

    cleaned["class"] = cleaned["class"].astype(str).str.strip().str.upper()
    keep = cleaned["class"].isin(CLASS_ORDER)
    cut_counts["non_target_class"] = int((~keep).sum())
    cleaned = cleaned.loc[keep].copy()

    before = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset="objID", keep="first")
    cut_counts["duplicate_objID"] = int(before - len(cleaned))

    for column in (*ANALYSIS_COLUMNS, *PHOTOMETRY_COLUMNS, *MODEL_MAG_COLUMNS):
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    for name, column, expected in (
        ("not_science_primary", "sciencePrimary", 1),
        ("nonzero_zWarning", "zWarning", 0),
        ("not_clean_photometry", "clean_photometry", 1),
    ):
        condition = cleaned[column].eq(expected)
        keep = condition.fillna(False)
        cut_counts[name] = int((~keep).sum())
        cleaned = cleaned.loc[keep].copy()

    magnitude_frame = cleaned.loc[:, MAGNITUDE_COLUMNS]
    valid_magnitudes = magnitude_frame.apply(
        lambda column: (
            np.isfinite(column)
            & column.ne(-9999)
            & column.between(10.0, 25.0, inclusive="both")
        )
    ).all(axis=1)
    cut_counts["invalid_or_out_of_range_magnitude"] = int((~valid_magnitudes).sum())
    cleaned = cleaned.loc[valid_magnitudes].copy()

    for column in (*PHOTOMETRY_COLUMNS, *MODEL_MAG_COLUMNS, *ERROR_COLUMNS, *EXTINCTION_COLUMNS):
        cleaned[column] = cleaned[column].replace([np.inf, -np.inf, -9999], np.nan)
    cleaned.loc[:, list(ERROR_COLUMNS)] = cleaned.loc[:, list(ERROR_COLUMNS)].where(
        cleaned.loc[:, list(ERROR_COLUMNS)] > 0
    )

    cut_counts["input_rows"] = int(initial_rows)
    cut_counts["final_rows"] = int(len(cleaned))
    if sum(value for key, value in cut_counts.items() if key not in {"input_rows", "final_rows"}) + len(cleaned) != initial_rows:
        raise AssertionError("Quality-cut counts are not mutually exclusive and exhaustive")
    return cleaned.reset_index(drop=True), cut_counts


def load_real_data(
    *,
    data_path: Path = ACQUIRED_DATA_PATH,
    metadata_path: Path = ACQUISITION_METADATA_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and validate real acquired rows; synthetic fallback is forbidden."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Real SDSS DR17 data not found at {data_path}. "
            "Run `python scripts/pull_sdss.py` to acquire and cache it."
        )
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"SDSS acquisition metadata not found at {metadata_path}; "
            "refusing to report data provenance without it."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("source") != "SDSS DR17 SkyServer SpecPhoto":
        raise ValueError(f"Unexpected data source in metadata: {metadata.get('source')!r}")
    raw = pd.read_csv(data_path)
    cleaned, cut_counts = clean_photometry_frame(raw)
    recorded_counts = metadata.get("cut_counts")
    if not isinstance(recorded_counts, dict) or any(
        name not in recorded_counts for name in QUALITY_CUT_ORDER
    ):
        raise ValueError("SDSS acquisition metadata is missing required quality-cut counts")
    ordered_counts = {
        name: int(recorded_counts[name])
        for name in QUALITY_CUT_ORDER
    }
    ordered_counts["input_rows"] = int(recorded_counts.get("input_rows", len(raw)))
    ordered_counts["final_rows"] = int(recorded_counts.get("final_rows", len(cleaned)))
    if metadata.get("clean_rows") is not None and int(metadata["clean_rows"]) != len(cleaned):
        raise ValueError(
            "Acquisition metadata row count does not match the cleaned raw-data cache"
        )
    metadata = {**metadata, "cut_counts": ordered_counts, "clean_rows": int(len(cleaned))}
    return cleaned, metadata


def load_sample_data(path: Path = SAMPLE_DATA_PATH) -> pd.DataFrame:
    """Load an optional small real-row sample for offline tests only."""
    if not path.exists():
        raise FileNotFoundError(f"Real offline test sample not found: {path}")
    sample = pd.read_csv(path)
    cleaned, _ = clean_photometry_frame(sample)
    return cleaned
