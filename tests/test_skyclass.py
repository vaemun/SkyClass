from __future__ import annotations

import re
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from joblib import dump, load

from skyclass.config import (
    CLASS_ORDER,
    PHOTOMETRY_COLUMNS,
    SEED,
    SEED_SENSITIVITY_SEEDS,
)
from skyclass.evaluate import bootstrap_intervals, evaluate_seed_runs
from skyclass.features import FEATURE_NAMES, compute_features
from skyclass.predict import (
    load_example_observation,
    predict_frame,
    predict_observation,
    prediction_reliability_warnings,
    validate_photometry_input,
)
from skyclass.train import make_splits
from scripts.pull_sdss import (
    parse_skyserver_csv,
    pull as pull_sdss,
)


class _CachedSeedTestModel:
    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.full(len(frame), "STAR")


def test_feature_values_use_photometry_only(sample_frame: pd.DataFrame) -> None:
    row = sample_frame.iloc[[0]].copy()
    values = compute_features(row).iloc[0]
    dered = {
        band: row[f"psfMag_{band}"].iloc[0] - row[f"extinction_{band}"].iloc[0]
        for band in "ugriz"
    }
    assert values["u_g"] == pytest.approx(dered["u"] - dered["g"])
    assert values["g_r"] == pytest.approx(dered["g"] - dered["r"])
    assert values["r_i"] == pytest.approx(dered["r"] - dered["i"])
    assert values["i_z"] == pytest.approx(dered["i"] - dered["z"])
    assert values["u_r"] == pytest.approx(dered["u"] - dered["r"])
    assert values["g_i"] == pytest.approx(dered["g"] - dered["i"])
    assert values["r_mag"] == pytest.approx(dered["r"])
    assert values["psf_minus_model_r"] == pytest.approx(
        dered["r"] - (row["modelMag_r"].iloc[0] - row["extinction_r"].iloc[0])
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


def test_stratified_bootstrap_is_reproducible(trained_sample) -> None:
    splits, trained = trained_sample
    model = trained["best_model"]
    predicted = model.predict(splits.X_test)
    probabilities = model.predict_proba(splits.X_test)
    first = bootstrap_intervals(
        splits.y_test,
        predicted,
        probabilities,
        resamples=20,
        seed=SEED,
        classes=list(model.classes_),
    )
    second = bootstrap_intervals(
        splits.y_test,
        predicted,
        probabilities,
        resamples=20,
        seed=SEED,
        classes=list(model.classes_),
    )
    pd.testing.assert_frame_equal(first, second)
    assert set(("macro_f1", "star_recall", "qso_roc_auc", "galaxy_pr_auc")).issubset(
        set(first["metric"])
    )


def test_seed_loop_returns_five_results(sample_frame: pd.DataFrame) -> None:
    summary, primary_splits, primary_trained = evaluate_seed_runs(sample_frame)

    assert summary["seeds"] == list(SEED_SENSITIVITY_SEEDS)
    assert summary["run_count"] == 5
    assert len(summary["runs"]) == 5
    assert primary_trained["seed"] == SEED
    assert len(primary_splits.y_test) == 45
    assert all("macro_f1" in run and "qso_recall" in run for run in summary["runs"])


def test_seed_cache_reuses_matching_entries_and_invalidates_changed_config(
    sample_frame: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    import skyclass.evaluate as evaluation

    fit_seeds = []
    split_seeds = []
    original_make_splits = evaluation.make_splits

    def counted_make_splits(frame: pd.DataFrame, *, seed: int):
        split_seeds.append(seed)
        return original_make_splits(frame, seed=seed)

    def fake_fit_models(_splits, *, seed: int):
        fit_seeds.append(seed)
        return {
            "best_model_name": "cached-test-model",
            "best_model": _CachedSeedTestModel(),
            "seed": seed,
        }

    monkeypatch.setattr(evaluation, "make_splits", counted_make_splits)
    monkeypatch.setattr(evaluation, "fit_models", fake_fit_models)
    cache_dir = tmp_path / "seeds"
    identity = {
        "data_hash": "data-v1",
        "config_hash": "config-v1",
        "code_version": "code-v1",
    }

    first, _, _ = evaluation.evaluate_seed_runs(
        sample_frame,
        cache_dir=cache_dir,
        cache_identity=identity,
    )
    assert first["run_count"] == 5
    assert fit_seeds == list(SEED_SENSITIVITY_SEEDS)

    fit_seeds.clear()
    split_seeds.clear()
    second, _, _ = evaluation.evaluate_seed_runs(
        sample_frame,
        cache_dir=cache_dir,
        cache_identity=identity,
    )
    assert second == first
    assert fit_seeds == []
    assert split_seeds == []

    changed_identity = {**identity, "config_hash": "config-v2"}
    evaluation.evaluate_seed_runs(
        sample_frame,
        cache_dir=cache_dir,
        cache_identity=changed_identity,
    )
    assert fit_seeds == list(SEED_SENSITIVITY_SEEDS)
    assert split_seeds == list(SEED_SENSITIVITY_SEEDS)


def test_app_prediction_helper_accepts_numeric_photometry(trained_sample) -> None:
    _, trained = trained_sample
    model_bundle = {
        "model": trained["best_model"],
        "feature_names": list(FEATURE_NAMES),
    }
    example = load_example_observation()
    result = predict_observation(model_bundle, example)
    assert result["predicted_class"] in CLASS_ORDER
    assert sum(result[f"probability_{label}"] for label in CLASS_ORDER) == pytest.approx(1.0)
    batch = predict_frame(model_bundle, pd.DataFrame([example]))
    assert len(batch) == 1


def test_prediction_reliability_warnings_cover_magnitudes_and_colours(
    sample_frame: pd.DataFrame,
) -> None:
    from skyclass.config import PHOTOMETRY_COLUMNS

    sample_features = compute_features(sample_frame)
    ranges = {
        name: {
            "min": float(sample_features[name].min()),
            "max": float(sample_features[name].max()),
        }
        for name in ("u_g", "g_r", "r_i", "i_z", "u_r", "g_i")
    }
    bundle = {"metadata": {"training_color_ranges": ranges}}
    observation = {
        name: float(value)
        for name, value in sample_frame.loc[:, list(PHOTOMETRY_COLUMNS)].iloc[0].items()
    }

    assert prediction_reliability_warnings(observation, bundle) == []

    out_of_range_magnitude = {**observation, "psfMag_u": 9.0}
    magnitude_warnings = prediction_reliability_warnings(out_of_range_magnitude, bundle)
    assert any("magnitudes outside 10 to 25" in warning for warning in magnitude_warnings)
    assert all("unreliable" in warning for warning in magnitude_warnings)

    color_value = float(compute_features(pd.DataFrame([observation])).iloc[0]["u_g"])
    color_bundle = {
        "metadata": {
            "training_color_ranges": {
                **ranges,
                "u_g": {"min": color_value + 0.1, "max": color_value + 1.0},
            }
        }
    }
    color_warnings = prediction_reliability_warnings(observation, color_bundle)
    assert any("colours outside the training ranges" in warning for warning in color_warnings)
    assert all("unreliable" in warning for warning in color_warnings)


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
        [
            sample_frame.iloc[:2],
            sample_frame.iloc[[0]],
            sample_frame.iloc[[2]].assign(clean_photometry=0),
        ],
        ignore_index=True,
    )
    from skyclass.data import clean_photometry_frame

    cleaned, counts = clean_photometry_frame(duplicated)
    assert len(cleaned) == 2
    assert counts["duplicate_objID"] == 1
    assert counts["not_clean_photometry"] == 1
    assert [
        name for name in counts if name not in {"input_rows", "final_rows"}
    ] == [
        "non_target_class",
        "duplicate_objID",
        "not_science_primary",
        "nonzero_zWarning",
        "not_clean_photometry",
        "invalid_or_out_of_range_magnitude",
    ]


def test_every_app_figure_is_produced_by_the_pipeline() -> None:
    from skyclass.config import FIGURES_DIR, PIPELINE_FIGURES, ROOT

    app_source = (ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    referenced = set(re.findall(r'_show_saved_figure\(\s*"([^"]+)"', app_source))
    assert referenced, "the Streamlit app should display saved figures"
    assert referenced <= set(PIPELINE_FIGURES), sorted(referenced - set(PIPELINE_FIGURES))
    missing = sorted(name for name in referenced if not (FIGURES_DIR / name).exists())
    assert not missing, f"app-referenced figures missing from artifacts: {missing}"


def test_skyserver_csv_marker_is_parsed() -> None:
    parsed = parse_skyserver_csv("#Table1\nobjID,class\n1,STAR\n")
    assert parsed.to_dict(orient="records") == [{"objID": 1, "class": "STAR"}]


def test_pull_resumes_chunks_and_deduplicates(
    sample_frame: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    import scripts.pull_sdss as pull_module

    raw_rows = pd.concat(
        [sample_frame.iloc[[0]], sample_frame.iloc[[0]]],
        ignore_index=True,
    )
    raw_rows["clean_photometry"] = 1
    monkeypatch.setattr(pull_module, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(pull_module, "ROOT", tmp_path)
    monkeypatch.setattr(pull_module, "ACQUIRED_DATA_PATH", tmp_path / "raw" / "raw.csv")
    monkeypatch.setattr(
        pull_module, "ACQUISITION_METADATA_PATH", tmp_path / "raw" / "metadata.json"
    )
    monkeypatch.setattr(pull_module, "SAMPLE_DATA_PATH", tmp_path / "raw" / "sample.csv")

    class FixedOrder:
        def permutation(self, _size: int) -> np.ndarray:
            return np.asarray([17] + [value for value in range(251) if value != 17])

    monkeypatch.setattr(
        pull_module.np.random, "default_rng", lambda _seed: FixedOrder()
    )
    calls = {"chunks": 0}

    def fake_schema(**_kwargs):
        return {"view": "SpecPhoto"}

    def fake_request(query: str, **_kwargs):
        if "SELECT TOP 1 *" in query:
            return sample_frame.iloc[[0]], {"attempts": 1, "http_status": 200}
        calls["chunks"] += 1
        return raw_rows.copy(), {"attempts": 1, "http_status": 200}

    monkeypatch.setattr(pull_module, "verify_schema", fake_schema)
    monkeypatch.setattr(pull_module, "request_csv", fake_request)
    first, first_meta = pull_sdss(target_rows=1)
    assert len(first) == 1
    assert first["objID"].is_unique
    assert first_meta["clean_rows"] == 1
    assert calls["chunks"] == 1

    from skyclass.data import clean_photometry_frame

    assert first_meta["rows_before_deduplication"] == 2
    assert first_meta["cut_rows_before_deduplication"] == 1
    _, recomputed_counts = clean_photometry_frame(first)
    assert first_meta["cut_counts"]["duplicate_objID"] == 0
    assert {
        name: first_meta["cut_counts"][name] for name in recomputed_counts
    } == recomputed_counts

    def unexpected_request(*_args, **_kwargs):
        raise AssertionError("A completed chunk should be resumed from disk")

    monkeypatch.setattr(pull_module, "request_csv", unexpected_request)
    second, second_meta = pull_sdss(target_rows=1)
    assert len(second) == 1
    assert second_meta["clean_rows"] == 1
    assert second_meta["cut_counts"] == first_meta["cut_counts"]
    assert second_meta["chunks"]["17"]["status"] == "resumed"
    assert "specObjID % 251 = 17" in second_meta["chunks"]["17"]["query"]
    assert calls["chunks"] == 1


def test_redshift_locus_check_reports_risk_difference_and_fisher_test(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    import skyclass.error_analysis as analysis

    monkeypatch.setattr(analysis, "TABLES_DIR", tmp_path)
    monkeypatch.setattr(analysis, "FIG_DIR", tmp_path)
    data = pd.DataFrame(
        {
            "true_label": ["QSO"] * 4,
            "predicted_label": ["GALAXY", "QSO", "QSO", "QSO"],
            "z": [2.5, 3.5, 0.5, 4.0],
        }
    )

    result = analysis.analyze_redshift_errors(data)
    locus = pd.read_csv(tmp_path / "qso_stellar_locus_check.csv").iloc[0]

    assert set(result["true_class"]) == {"QSO"}
    assert locus["risk_difference_vs_outside"] == pytest.approx(0.5)
    assert -1 <= locus["risk_difference_ci_low"] <= locus["risk_difference_ci_high"] <= 1
    assert 0 <= locus["fisher_exact_two_sided_pvalue"] <= 1


def test_run_metrics_json_converts_non_finite_values_to_null() -> None:
    from scripts.run_all import _json_safe

    cleaned = _json_safe({"analysis": [{"empty_rate": float("nan")}]})

    assert cleaned == {"analysis": [{"empty_rate": None}]}
    import json

    assert json.dumps(cleaned, allow_nan=False) == '{"analysis": [{"empty_rate": null}]}'


def test_failed_staged_run_preserves_published_outputs(tmp_path) -> None:
    from scripts.run_all import _run_transaction

    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    existing_metrics = artifacts_dir / "metrics.json"
    existing_metrics.write_text('{"last_good": true}\n', encoding="utf-8")
    readme_path = tmp_path / "README.md"
    readme_path.write_text("last good README\n", encoding="utf-8")
    report_path = tmp_path / "REPORT.md"
    report_path.write_text("last good report\n", encoding="utf-8")
    staging_root = tmp_path / "artifacts_tmp"

    def failing_build(staged_artifacts, staging_dir):
        staged_artifacts.mkdir()
        (staged_artifacts / "metrics.json").write_text('{"partial": true}\n', encoding="utf-8")
        (staging_dir / "README.md").write_text("partial README\n", encoding="utf-8")
        (staging_dir / "REPORT.md").write_text("partial report\n", encoding="utf-8")
        raise RuntimeError("simulated failure before publication")

    with pytest.raises(RuntimeError, match="simulated failure"):
        _run_transaction(
            failing_build,
            artifacts_dir=artifacts_dir,
            staging_root=staging_root,
            readme_path=readme_path,
            report_path=report_path,
        )

    assert existing_metrics.read_text(encoding="utf-8") == '{"last_good": true}\n'
    assert readme_path.read_text(encoding="utf-8") == "last good README\n"
    assert report_path.read_text(encoding="utf-8") == "last good report\n"
    assert not staging_root.exists()
