"""Analysis tables that keep sky coordinates and redshift out of model inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from skyclass.config import ANALYSIS_COLUMNS, CLASS_ORDER, FIGURES_DIR, TABLES_DIR


def save_analysis_metadata(
    frame: pd.DataFrame,
    splits: Any,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Write keyed analysis-only quantities and explicit split membership."""
    assignments = pd.DataFrame(
        {
            "objID": pd.concat(
                [splits.ids_train, splits.ids_validation, splits.ids_test],
                ignore_index=True,
            ),
            "split": (
                ["train"] * len(splits.ids_train)
                + ["validation"] * len(splits.ids_validation)
                + ["test"] * len(splits.ids_test)
            ),
        }
    )
    metadata = frame.loc[:, [*ANALYSIS_COLUMNS, "class"]].merge(
        assignments, on="objID", how="left", validate="one_to_one"
    )
    if metadata["split"].isna().any():
        raise AssertionError("Every cleaned row must have exactly one split")
    output_path = output_path or TABLES_DIR / "analysis_metadata.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(output_path, index=False)
    return metadata


def analyze_redshift_errors(
    metadata: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize test errors by redshift bins, joined strictly by objID."""
    joined = predictions.merge(
        metadata.loc[metadata["split"] == "test", ["objID", "z"]],
        on="objID",
        how="left",
        validate="one_to_one",
    )
    joined = joined.loc[joined["z"].notna()].copy()
    if joined.empty:
        table = pd.DataFrame(columns=["redshift_bin", "objects", "errors", "error_rate"])
    else:
        bin_count = min(5, max(1, joined["z"].nunique()))
        joined["redshift_bin"] = pd.qcut(
            joined["z"], q=bin_count, duplicates="drop"
        ).astype(str)
        joined["is_error"] = joined["true_label"] != joined["predicted_label"]
        table = (
            joined.groupby("redshift_bin", observed=True)
            .agg(objects=("objID", "size"), errors=("is_error", "sum"))
            .reset_index()
        )
        table["error_rate"] = table["errors"] / table["objects"]
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES_DIR / "error_by_redshift.csv", index=False)
    if not table.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(table["redshift_bin"], table["error_rate"])
        ax.set_xlabel("Redshift bin (analysis only)")
        ax.set_ylabel("Misclassification rate (unitless)")
        ax.set_title("Held-out errors by analysis-only redshift")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURES_DIR / "error_by_redshift.png", dpi=160)
        plt.close(fig)
    return table


def confusion_pairs(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return all directed true/predicted class pairs, including zero counts."""
    grouped = (
        predictions.groupby(["true_label", "predicted_label"], observed=False)
        .size()
        .rename("count")
    )
    index = pd.MultiIndex.from_product(
        [CLASS_ORDER, CLASS_ORDER], names=["true_label", "predicted_label"]
    )
    result = grouped.reindex(index, fill_value=0).reset_index()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(TABLES_DIR / "confusion_pairs.csv", index=False)
    return result
