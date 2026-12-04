"""Run the complete deterministic SkyClass training and analysis pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skyclass.config import (  # noqa: E402
    ARTIFACTS_DIR,
    FEATURE_LIST_PATH,
    METRICS_PATH,
    SAMPLE_DATA_PATH,
    TABLES_DIR,
)
from skyclass.data import load_source  # noqa: E402
from skyclass.error_analysis import (  # noqa: E402
    analyze_redshift_errors,
    confusion_pairs,
    save_analysis_metadata,
)
from skyclass.evaluate import evaluate_models, write_report  # noqa: E402
from skyclass.features import save_feature_list  # noqa: E402
from skyclass.train import fit_models, make_splits  # noqa: E402


def _write_source_status(source: dict) -> None:
    probe = source.get("endpoint_probe") or {}
    table = pd.DataFrame(
        [
            {
                "source": source.get("source"),
                "acquisition_success": source.get("acquisition_success", False),
                "endpoint_available": probe.get("available"),
                "endpoint_http_status": probe.get("http_status"),
                "endpoint_message": probe.get("message"),
                "limitation": source.get("limitation"),
            }
        ]
    )
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES_DIR / "data_source.csv", index=False)


def run(*, acquire: bool = False) -> dict:
    """Train, evaluate once on the held-out test set, analyze, and report."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    frame, source = load_source(acquire=acquire)
    if not SAMPLE_DATA_PATH.exists() and not source.get("acquisition_success"):
        raise FileNotFoundError(f"Offline sample missing: {SAMPLE_DATA_PATH}")

    splits = make_splits(frame)
    trained = fit_models(splits)
    save_feature_list(FEATURE_LIST_PATH)
    _write_source_status(source)
    payload = evaluate_models(
        frame=frame,
        splits=splits,
        trained=trained,
        data_source=source,
        model_path=ARTIFACTS_DIR / "skyclass_model.joblib",
    )

    analysis_metadata = save_analysis_metadata(frame, splits)
    predictions = pd.read_csv(TABLES_DIR / "test_predictions.csv")
    analyze_redshift_errors(analysis_metadata, predictions)
    confusion_pairs(predictions)

    payload["analysis"] = {
        "analysis_metadata_table": "artifacts/tables/analysis_metadata.csv",
        "redshift_error_table": "artifacts/tables/error_by_redshift.csv",
        "confusion_pairs_table": "artifacts/tables/confusion_pairs.csv",
        "redshift_role": "analysis only, keyed by objID",
    }
    payload["tables"] = sorted(path.name for path in TABLES_DIR.glob("*.csv"))
    from skyclass.config import FIGURES_DIR

    payload["figures"] = sorted(path.name for path in FIGURES_DIR.glob("*.png"))
    METRICS_PATH.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_report()
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--acquire",
        action="store_true",
        help="Try the SDSS DR17 SkyServer; use the checked-in sample if unavailable.",
    )
    args = parser.parse_args()
    result = run(acquire=args.acquire)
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
