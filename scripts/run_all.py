"""Train, evaluate, and analyze cached real SDSS DR17 data."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skyclass.config import (  # noqa: E402
    ARTIFACTS_DIR,
    FEATURE_LIST_PATH,
    METRICS_PATH,
    TABLES_DIR,
)
from skyclass.data import load_real_data  # noqa: E402
from skyclass.error_analysis import (  # noqa: E402
    run_error_analyses,
    save_analysis_metadata,
    save_data_profiles,
)
from skyclass.evaluate import evaluate_models, write_readme, write_report  # noqa: E402
from skyclass.features import save_feature_list  # noqa: E402
from skyclass.train import fit_models, make_splits  # noqa: E402


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_cut_counts(source: dict) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    cuts = source.get("cut_counts", {})
    pd.DataFrame(
        [{"cut": name, "rows_removed_or_remaining": int(value)} for name, value in cuts.items()]
    ).to_csv(TABLES_DIR / "quality_cut_counts.csv", index=False)
    pd.DataFrame(
        [
            {
                "source": source.get("source"),
                "date_utc": source.get("date_utc"),
                "raw_rows": source.get("raw_rows"),
                "clean_rows": source.get("clean_rows"),
                "partition_rule": source.get("partition_rule"),
                "target_reached": source.get("target_reached"),
                "schema_view": source.get("schema_verification", {}).get("view"),
            }
        ]
    ).to_csv(TABLES_DIR / "data_source.csv", index=False)


def _clear_generated_artifacts() -> None:
    """Remove only known generated outputs so stale demo files cannot survive."""
    for path in (
        ARTIFACTS_DIR / "metrics.json",
        ARTIFACTS_DIR / "features.json",
        ARTIFACTS_DIR / "feature_list.json",
        ARTIFACTS_DIR / "skyclass_model.joblib",
    ):
        if path.exists():
            path.unlink()
    for directory, suffix in ((TABLES_DIR, ".csv"), (ARTIFACTS_DIR / "figures", ".png")):
        if directory.exists():
            for path in directory.glob(f"*{suffix}"):
                if path.is_file():
                    path.unlink()


def run() -> dict:
    """Train, evaluate once on the held-out test set, analyze, and report."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    _clear_generated_artifacts()
    frame, source = load_real_data()
    if source.get("acquisition_success") is not True:
        raise ValueError("Refusing to train: acquisition metadata does not confirm real SDSS data")

    splits = make_splits(frame)
    trained = fit_models(splits)
    save_feature_list(FEATURE_LIST_PATH)
    _write_cut_counts(source)
    profile_files = save_data_profiles(frame)
    payload = evaluate_models(
        frame=frame,
        splits=splits,
        trained=trained,
        data_source=source,
        model_path=ARTIFACTS_DIR / "skyclass_model.joblib",
    )

    analysis_metadata = save_analysis_metadata(frame, splits)
    predictions = pd.read_csv(TABLES_DIR / "test_predictions.csv")
    predictions = predictions.merge(
        analysis_metadata.loc[
            analysis_metadata["split"] == "test", ["objID", "class"]
        ].rename(columns={"class": "_source_label"}),
        on="objID",
        how="left",
        validate="one_to_one",
    )
    if not predictions["true_label"].equals(predictions["_source_label"]):
        raise AssertionError("Saved test predictions do not match test labels")
    predictions = predictions.drop(columns="_source_label")
    analysis_summary = run_error_analyses(frame, splits, trained, predictions)
    payload["analysis"] = analysis_summary
    payload["analysis"]["analysis_metadata_table"] = "artifacts/tables/analysis_metadata.csv"
    payload["analysis"]["sample_profile_artifacts"] = profile_files
    payload["data_source"]["cut_counts"] = source.get("cut_counts", {})
    payload["data_source"]["acquisition_date_utc"] = source.get("date_utc")
    payload["tables"] = sorted(path.name for path in TABLES_DIR.glob("*.csv"))
    from skyclass.config import FIGURES_DIR

    payload["figures"] = sorted(path.name for path in FIGURES_DIR.glob("*.png"))
    METRICS_PATH.write_text(
        json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_report()
    write_readme()
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    result = run()
    print(
        json.dumps(
            {
                "source": result["data_source"]["source"],
                "acquisition_success": result["data_source"].get("acquisition_success", False),
                "rows": result["dataset"]["rows_after_quality_cuts"],
                "selected_model": result["selected_model"],
                "test_metrics": result["test_metrics"],
                "metrics_path": str(METRICS_PATH.relative_to(ROOT)),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
