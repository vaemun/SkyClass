"""Photometry-only feature construction and leakage guards."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from skyclass.config import (
    ERROR_COLUMNS,
    EXTINCTION_COLUMNS,
    FEATURE_LIST_PATH,
    FORBIDDEN_FEATURE_COLUMNS,
    PHOTOMETRY_COLUMNS,
)

FEATURE_NAMES = (
    "u_g",
    "g_r",
    "r_i",
    "i_z",
    "u_r",
    "g_i",
    "r_mag",
    "psf_minus_model_r",
    "magerr_u",
    "magerr_g",
    "magerr_r",
    "magerr_i",
    "magerr_z",
)


def compute_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create extinction-corrected colors, morphology, and error features."""
    missing = sorted(set(PHOTOMETRY_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Photometry input is missing required columns: {missing}")
    corrected = pd.DataFrame(
        {
            band: frame[f"psfMag_{band}"] - frame[f"extinction_{band}"]
            for band in "ugriz"
        },
        index=frame.index,
    )
    corrected_model_r = frame["modelMag_r"] - frame["extinction_r"]
    features = pd.DataFrame(
        {
            "u_g": corrected["u"] - corrected["g"],
            "g_r": corrected["g"] - corrected["r"],
            "r_i": corrected["r"] - corrected["i"],
            "i_z": corrected["i"] - corrected["z"],
            "u_r": corrected["u"] - corrected["r"],
            "g_i": corrected["g"] - corrected["i"],
            "r_mag": corrected["r"],
            "psf_minus_model_r": corrected["r"] - corrected_model_r,
            "magerr_u": frame[ERROR_COLUMNS[0]],
            "magerr_g": frame[ERROR_COLUMNS[1]],
            "magerr_r": frame[ERROR_COLUMNS[2]],
            "magerr_i": frame[ERROR_COLUMNS[3]],
            "magerr_z": frame[ERROR_COLUMNS[4]],
        },
        index=frame.index,
    ).replace([np.inf, -np.inf], np.nan)
    if set(features.columns).intersection(FORBIDDEN_FEATURE_COLUMNS):
        raise AssertionError("A forbidden analysis or spectroscopic column entered features")
    return features.loc[:, FEATURE_NAMES]


def save_feature_list(path: Path = FEATURE_LIST_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(list(FEATURE_NAMES), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
