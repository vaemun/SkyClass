"""Train, evaluate, and analyze real SDSS DR17 data with resumable seed caches."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Callable, Iterator

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import skyclass.config as config  # noqa: E402
import skyclass.error_analysis as error_analysis  # noqa: E402
import skyclass.evaluate as evaluation  # noqa: E402
import skyclass.features as features  # noqa: E402
from skyclass.config import (  # noqa: E402
    ARTIFACTS_DIR,
    FEATURE_LIST_PATH,
    FIGURES_DIR,
    METRICS_PATH,
    TABLES_DIR,
)
from skyclass.data import load_real_data  # noqa: E402
from skyclass.error_analysis import (  # noqa: E402
    run_error_analyses,
    save_analysis_metadata,
    save_data_profiles,
)
from skyclass.evaluate import (  # noqa: E402
    evaluate_models,
    evaluate_seed_runs,
    write_readme,
    write_report,
)
from skyclass.features import save_feature_list  # noqa: E402


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _seed_cache_identity(frame: pd.DataFrame) -> dict[str, str]:
    """Fingerprint the cleaned data, evaluation configuration, and source code."""
    data_digest = hashlib.sha256()
    data_digest.update(
        json.dumps(
            {"columns": list(frame.columns), "dtypes": [str(dtype) for dtype in frame.dtypes]},
            separators=(",", ":"),
        ).encode("utf-8")
    )
    data_digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())

    configuration = {
        "cache_schema": evaluation.SEED_CACHE_SCHEMA,
        "seeds": list(config.SEED_SENSITIVITY_SEEDS),
        "seed": config.SEED,
        "class_order": list(config.CLASS_ORDER),
        "feature_names": list(features.FEATURE_NAMES),
        "quality_cut_order": list(config.QUALITY_CUT_ORDER),
        "magnitude_min": config.MAGNITUDE_MIN,
        "magnitude_max": config.MAGNITUDE_MAX,
        "bootstrap_resamples": evaluation.BOOTSTRAP_RESAMPLES,
        "packages": {
            package: importlib.metadata.version(package)
            for package in ("numpy", "pandas", "scikit-learn", "scipy")
        },
    }
    config_digest = hashlib.sha256(
        json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    code_digest = hashlib.sha256()
    code_paths = sorted((ROOT / "src" / "skyclass").rglob("*.py"))
    code_paths.append(Path(__file__).resolve())
    for path in sorted(set(code_paths)):
        code_digest.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
        code_digest.update(path.read_bytes())

    return {
        "data_hash": data_digest.hexdigest(),
        "config_hash": config_digest,
        "code_version": code_digest.hexdigest(),
    }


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


@contextmanager
def _redirect_artifact_paths(artifact_dir: Path) -> Iterator[None]:
    """Direct every artifact writer to an isolated build directory."""
    tables_dir = artifact_dir / "tables"
    figures_dir = artifact_dir / "figures"
    updates = (
        (config, "ARTIFACTS_DIR", artifact_dir),
        (config, "TABLES_DIR", tables_dir),
        (config, "FIGURES_DIR", figures_dir),
        (config, "MODEL_PATH", artifact_dir / "skyclass_model.joblib"),
        (config, "METRICS_PATH", artifact_dir / "metrics.json"),
        (config, "FEATURE_LIST_PATH", artifact_dir / "features.json"),
        (evaluation, "ARTIFACTS_DIR", artifact_dir),
        (evaluation, "TABLES_DIR", tables_dir),
        (evaluation, "FIGURES_DIR", figures_dir),
        (evaluation, "METRICS_PATH", artifact_dir / "metrics.json"),
        (error_analysis, "TABLES_DIR", tables_dir),
        (error_analysis, "FIG_DIR", figures_dir),
        (features, "FEATURE_LIST_PATH", artifact_dir / "features.json"),
    )
    run_all_updates = (
        ("ARTIFACTS_DIR", artifact_dir),
        ("TABLES_DIR", tables_dir),
        ("FIGURES_DIR", figures_dir),
        ("METRICS_PATH", artifact_dir / "metrics.json"),
        ("FEATURE_LIST_PATH", artifact_dir / "features.json"),
    )
    previous = [(module, name, getattr(module, name)) for module, name, _ in updates]
    previous.extend((sys.modules[__name__], name, globals()[name]) for name, _ in run_all_updates)
    try:
        for module, name, value in updates:
            setattr(module, name, value)
        for name, value in run_all_updates:
            globals()[name] = value
        yield
    finally:
        for module, name, value in previous:
            setattr(module, name, value)


def _publish_staged_outputs(
    staging_root: Path,
    artifacts_dir: Path,
    readme_path: Path,
    report_path: Path,
) -> None:
    """Replace published outputs only after the staging build has completed."""
    staged_artifacts = staging_root / "artifacts"
    staged_readme = staging_root / "README.md"
    staged_report = staging_root / "REPORT.md"
    previous_artifacts = staging_root / "artifacts.previous"
    previous_readme = staging_root / "README.previous.md"
    previous_report = staging_root / "REPORT.previous.md"
    moved_artifacts = moved_readme = moved_report = False
    installed_artifacts = installed_readme = installed_report = False

    try:
        if artifacts_dir.exists():
            artifacts_dir.replace(previous_artifacts)
            moved_artifacts = True
        if readme_path.exists():
            readme_path.replace(previous_readme)
            moved_readme = True
        if report_path.exists():
            report_path.replace(previous_report)
            moved_report = True

        staged_artifacts.replace(artifacts_dir)
        installed_artifacts = True
        staged_readme.replace(readme_path)
        installed_readme = True
        staged_report.replace(report_path)
        installed_report = True
    except BaseException:
        if installed_report and report_path.exists():
            report_path.unlink()
        if installed_readme and readme_path.exists():
            readme_path.unlink()
        if installed_artifacts and artifacts_dir.exists():
            shutil.rmtree(artifacts_dir)
        if moved_artifacts and previous_artifacts.exists():
            previous_artifacts.replace(artifacts_dir)
        if moved_readme and previous_readme.exists():
            previous_readme.replace(readme_path)
        if moved_report and previous_report.exists():
            previous_report.replace(report_path)
        raise


def _recover_interrupted_publish(
    staging_root: Path,
    artifacts_dir: Path,
    readme_path: Path,
    report_path: Path,
) -> None:
    """Restore backups if a process stopped during the final publish step."""
    previous_artifacts = staging_root / "artifacts.previous"
    previous_readme = staging_root / "README.previous.md"
    previous_report = staging_root / "REPORT.previous.md"
    if previous_artifacts.exists():
        if artifacts_dir.exists():
            shutil.rmtree(artifacts_dir)
        previous_artifacts.replace(artifacts_dir)
    if previous_readme.exists():
        if readme_path.exists():
            readme_path.unlink()
        previous_readme.replace(readme_path)
    if previous_report.exists():
        if report_path.exists():
            report_path.unlink()
        previous_report.replace(report_path)


def _build_outputs(artifact_dir: Path, staging_root: Path) -> dict:
    """Create all artifacts and documents without touching published outputs."""
    with _redirect_artifact_paths(artifact_dir):
        artifact_dir.mkdir(parents=True, exist_ok=True)
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        frame, source = load_real_data()
        if source.get("acquisition_success") is not True:
            raise ValueError("Refusing to train: acquisition metadata does not confirm real SDSS data")

        def report_seed_progress(
            seed: int,
            completed: int,
            total: int,
            result: dict,
        ) -> None:
            action = "reused cached seed" if result["cached"] else "completed seed"
            print(
                f"Seed {seed} {action} ({completed}/{total}): "
                f"macro-F1={result['macro_f1']:.4f}",
                flush=True,
            )

        seed_sensitivity, splits, trained = evaluate_seed_runs(
            frame,
            progress_callback=report_seed_progress,
            cache_dir=staging_root.parent / "seeds",
            cache_identity=_seed_cache_identity(frame),
        )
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
        payload["seed_sensitivity"] = seed_sensitivity
        payload["analysis"]["analysis_metadata_table"] = "artifacts/tables/analysis_metadata.csv"
        payload["analysis"]["sample_profile_artifacts"] = profile_files
        payload["data_source"]["cut_counts"] = source.get("cut_counts", {})
        payload["data_source"]["acquisition_date_utc"] = source.get("date_utc")
        payload["tables"] = sorted(path.name for path in TABLES_DIR.glob("*.csv"))
        payload["figures"] = sorted(path.name for path in FIGURES_DIR.glob("*.png"))
        METRICS_PATH.write_text(
            json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        write_report(
            metrics_path=METRICS_PATH,
            output_path=staging_root / "REPORT.md",
        )
        write_readme(
            metrics_path=METRICS_PATH,
            output_path=staging_root / "README.md",
        )
        return payload


def _run_transaction(
    build: Callable[[Path, Path], dict],
    *,
    artifacts_dir: Path = ARTIFACTS_DIR,
    staging_root: Path | None = None,
    readme_path: Path | None = None,
    report_path: Path | None = None,
) -> dict:
    """Build in artifacts_tmp and publish only a complete successful result."""
    staging_root = staging_root or ROOT / "artifacts_tmp"
    readme_path = readme_path or ROOT / "README.md"
    report_path = report_path or ROOT / "REPORT.md"
    resolved_staging = staging_root.resolve()
    resolved_artifacts = artifacts_dir.resolve()
    if (
        resolved_staging in (ROOT.resolve(), resolved_artifacts)
        or resolved_staging in resolved_artifacts.parents
        or resolved_artifacts in resolved_staging.parents
    ):
        raise ValueError("The staging directory must be separate from the published artifacts")
    staging_root.mkdir(parents=True)
    build_root = staging_root / "build"
    legacy_artifacts = staging_root / "artifacts"
    if build_root.exists():
        _recover_interrupted_publish(build_root, artifacts_dir, readme_path, report_path)
        shutil.rmtree(build_root)
    if legacy_artifacts.exists():
        shutil.rmtree(legacy_artifacts)
    build_root.mkdir()
    staged_artifacts = build_root / "artifacts"
    try:
        result = build(staged_artifacts, build_root)
        if not staged_artifacts.is_dir():
            raise RuntimeError("The staged build did not create its artifacts directory")
        if not (build_root / "README.md").is_file():
            raise RuntimeError("The staged build did not create README.md")
        if not (build_root / "REPORT.md").is_file():
            raise RuntimeError("The staged build did not create REPORT.md")
        _publish_staged_outputs(build_root, artifacts_dir, readme_path, report_path)
    except BaseException:
        recovery_files = (
            build_root / "artifacts.previous",
            build_root / "README.previous.md",
            build_root / "REPORT.previous.md",
        )
        if build_root.exists() and not any(path.exists() for path in recovery_files):
            shutil.rmtree(build_root)
            if not any(staging_root.iterdir()):
                staging_root.rmdir()
        raise
    if build_root.exists():
        shutil.rmtree(build_root, ignore_errors=True)
    return result


def run() -> dict:
    """Train, evaluate, analyze, and publish only a complete successful run."""
    return _run_transaction(_build_outputs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    result = run()
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    print(
        json.dumps(
            {
                "source": result["data_source"]["source"],
                "acquisition_success": result["data_source"].get("acquisition_success", False),
                "rows": result["dataset"]["rows_after_quality_cuts"],
                "selected_model": result["selected_model"],
                "test_metrics": result["test_metrics"],
                "seed_sensitivity": result["seed_sensitivity"],
                "metrics_path": str(metrics_path.relative_to(ROOT)),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
