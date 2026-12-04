"""Photometry-only feature construction and leakage guards."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from skyclass.config import (
    ERROR_COLUMNS,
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
    "psf_minus_model_r",
    "magerr_u",
    "magerr_g",
    "magerr_r",
    "magerr_i",
    "magerr_z",
)


def compute_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create colors, morphology, and magnitude-error features only."""
    missing = sorted(set(PHOTOMETRY_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Photometry input is missing required columns: {missing}")
    mags = frame[["psfMag_u", "psfMag_g", "psfMag_r", "psfMag_i", "psfMag_z"]]
    features = pd.DataFrame(
        {
            "u_g": mags["psfMag_u"] - mags["psfMag_g"],
            "g_r": mags["psfMag_g"] - mags["psfMag_r"],
            "r_i": mags["psfMag_r"] - mags["psfMag_i"],
            "i_z": mags["psfMag_i"] - mags["psfMag_z"],
            "u_r": mags["psfMag_u"] - mags["psfMag_r"],
            "g_i": mags["psfMag_g"] - mags["psfMag_i"],
            "psf_minus_model_r": frame["psfMag_r"] - frame["modelMag_r"],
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
