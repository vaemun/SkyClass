from __future__ import annotations

from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from joblib import dump, load

from skyclass.config import CLASS_ORDER, PHOTOMETRY_COLUMNS, SEED
from skyclass.features import FEATURE_NAMES, compute_features
from skyclass.predict import predict_frame, predict_observation, validate_photometry_input
from skyclass.train import make_splits


def test_feature_values_use_photometry_only(sample_frame: pd.DataFrame) -> None:
    row = sample_frame.iloc[[0]].copy()
    values = compute_features(row).iloc[0]
    assert values["u_g"] == pytest.approx(row["psfMag_u"].iloc[0] - row["psfMag_g"].iloc[0])
    assert values["g_r"] == pytest.approx(row["psfMag_g"].iloc[0] - row["psfMag_r"].iloc[0])
    assert values["r_i"] == pytest.approx(row["psfMag_r"].iloc[0] - row["psfMag_i"].iloc[0])
    assert values["i_z"] == pytest.approx(row["psfMag_i"].iloc[0] - row["psfMag_z"].iloc[0])
    assert values["u_r"] == pytest.approx(row["psfMag_u"].iloc[0] - row["psfMag_r"].iloc[0])
    assert values["g_i"] == pytest.approx(row["psfMag_g"].iloc[0] - row["psfMag_i"].iloc[0])
    assert values["psf_minus_model_r"] == pytest.approx(
        row["psfMag_r"].iloc[0] - row["modelMag_r"].iloc[0]
    )
    assert list(compute_features(row).columns) == list(FEATURE_NAMES)
    assert not set(("objID", "ra", "dec", "z", "class", "zErr")).intersection(
        compute_features(row).columns
    )


def test_stratified_split_is_disjoint_and_70_15_15(sample_frame: pd.DataFrame) -> None:
    splits = make_splits(sample_frame)
    ids = [set(splits.ids_train), set(splits.ids_validation), set(splits.ids_test)]
    assert not ids[0] & ids[1]
    assert not ids[0] & ids[2]
    assert not ids[1] & ids[2]
    assert (len(splits.X_train), len(splits.X_validation), len(splits.X_test)) == (210, 45, 45)
    assert all(len(set(values)) == len(values) for values in ids)
    assert SEED == 42


def test_photometry_pipeline_roundtrip_and_probability_sum(trained_sample) -> None:
    splits, trained = trained_sample
    winner = trained["best_model"]
    before = winner.predict_proba(splits.X_test.iloc[:4])
    stream = BytesIO()
    dump(
        {
            "model": winner,
            "feature_names": list(FEATURE_NAMES),
            "classes": list(winner.classes_),
        },
        stream,
    )
    stream.seek(0)
    restored = load(stream)
    after = restored["model"].predict_proba(splits.X_test.iloc[:4])
    np.testing.assert_allclose(before, after)
    assert np.allclose(after.sum(axis=1), 1.0)
    assert tuple(restored["classes"]) == tuple(winner.classes_)
    missing_value_row = splits.X_test.iloc[[0]].copy()
    missing_value_row.iloc[0, 0] = np.nan
    assert np.isfinite(restored["model"].predict_proba(missing_value_row)).all()


def test_app_prediction_helper_accepts_numeric_photometry(trained_sample) -> None:
    _, trained = trained_sample
    model_bundle = {
        "model": trained["best_model"],
        "feature_names": list(FEATURE_NAMES),
    }
    example = {
        "psfMag_u": 18.2,
        "psfMag_g": 17.1,
        "psfMag_r": 16.7,
        "psfMag_i": 16.55,
        "psfMag_z": 16.49,
        "psfMagErr_u": 0.025,
        "psfMagErr_g": 0.015,
        "psfMagErr_r": 0.012,
        "psfMagErr_i": 0.012,
        "psfMagErr_z": 0.018,
        "modelMag_r": 16.694,
    }
    result = predict_observation(model_bundle, example)
    assert result["predicted_class"] in CLASS_ORDER
    assert sum(result[f"probability_{label}"] for label in CLASS_ORDER) == pytest.approx(1.0)
    batch = predict_frame(model_bundle, pd.DataFrame([example]))
    assert len(batch) == 1


def test_upload_rejects_forbidden_columns_and_oversized_input() -> None:
    valid = pd.DataFrame(
        {name: pd.Series([18.0, 19.0], dtype="float64") for name in PHOTOMETRY_COLUMNS}
    )
    with pytest.raises(ValueError, match="forbidden"):
        validate_photometry_input(valid.assign(z=[0.1, 0.2]))
    with pytest.raises(ValueError, match="maximum"):
        validate_photometry_input(valid, max_rows=1)


def test_cleaning_deduplicates_and_applies_quality_cuts(sample_frame: pd.DataFrame) -> None:
    duplicated = pd.concat(
        [sample_frame.iloc[:2], sample_frame.iloc[:1].assign(clean=0)],
        ignore_index=True,
    )
    from skyclass.data import load_and_clean

    cleaned = load_and_clean(duplicated)
    assert len(cleaned) == 2
    assert cleaned["objID"].is_unique
