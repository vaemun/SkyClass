"""Held-out performance evaluation, bootstrap uncertainty, and report outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.inspection import permutation_importance

from skyclass.config import (
    ARTIFACTS_DIR,
    CLASS_ORDER,
    FIGURES_DIR,
    METRICS_PATH,
    SEED,
    TABLES_DIR,
)
from skyclass.features import FEATURE_NAMES
from skyclass.train import DataSplits

BOOTSTRAP_RESAMPLES = 1000
RELIABILITY_BINS = 10


def calculate_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray | None = None,
    classes: tuple[str, ...] | list[str] = CLASS_ORDER,
) -> dict[str, float]:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, labels=CLASS_ORDER, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, labels=CLASS_ORDER, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=CLASS_ORDER, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=CLASS_ORDER, average="weighted", zero_division=0)
        ),
    }
    if probabilities is not None:
        metrics["log_loss"] = float(
            log_loss(y_true, probabilities, labels=list(classes))
        )
        targets = pd.get_dummies(pd.Series(y_true)).reindex(columns=list(classes), fill_value=0)
        metrics["multiclass_brier_score"] = float(
            np.mean(np.sum((probabilities - targets.to_numpy()) ** 2, axis=1))
        )
    return metrics


def bootstrap_intervals(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
    classes: tuple[str, ...] | list[str] = CLASS_ORDER,
) -> pd.DataFrame:
    """Stratified bootstrap intervals preserve each test-class support."""
    y = np.asarray(y_true)
    prediction = np.asarray(y_pred)
    probability = np.asarray(probabilities)
    rng = np.random.default_rng(seed)
    groups = {label: np.flatnonzero(y == label) for label in CLASS_ORDER}
    draws: dict[str, list[float]] = {}
    for _ in range(resamples):
        indices = np.concatenate(
            [rng.choice(indices, size=len(indices), replace=True) for indices in groups.values()]
        )
        replicate = calculate_metrics(
            y[indices],
            prediction[indices],
            probability[indices],
            classes=classes,
        )
        for name, value in replicate.items():
            draws.setdefault(name, []).append(value)
    rows = []
    point = calculate_metrics(y, prediction, probability, classes=classes)
    for name, values in draws.items():
        rows.append(
            {
                "metric": name,
                "estimate": point[name],
                "ci_2_5": float(np.percentile(values, 2.5)),
                "ci_97_5": float(np.percentile(values, 97.5)),
                "resamples": resamples,
                "bootstrap_method": "class-stratified percentile bootstrap",
                "seed": seed,
            }
        )
    return pd.DataFrame(rows)


def _reliability_table(
    y_true: pd.Series,
    probabilities: np.ndarray,
    model_classes: np.ndarray,
) -> pd.DataFrame:
    edges = np.linspace(0.0, 1.0, RELIABILITY_BINS + 1)
    rows = []
    for class_index, label in enumerate(model_classes):
        is_positive = (y_true.to_numpy() == label).astype(int)
        p = probabilities[:, class_index]
        bin_index = np.clip(np.digitize(p, edges, right=True) - 1, 0, len(edges) - 2)
        for index in range(len(edges) - 1):
            mask = bin_index == index
            rows.append(
                {
                    "class": label,
                    "bin_lower": float(edges[index]),
                    "bin_upper": float(edges[index + 1]),
                    "count": int(mask.sum()),
                    "mean_predicted_probability": float(p[mask].mean()) if mask.any() else np.nan,
                    "observed_positive_rate": float(is_positive[mask].mean()) if mask.any() else np.nan,
                }
            )
    return pd.DataFrame(rows)


def _save_confusion(y_true: pd.Series, y_pred: np.ndarray) -> pd.DataFrame:
    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)
    table = pd.DataFrame(matrix, index=CLASS_ORDER, columns=CLASS_ORDER)
    table.index.name = "true_label"
    table.to_csv(TABLES_DIR / "confusion_matrix.csv")
    normalized = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER, normalize="true")
    normalized_table = pd.DataFrame(normalized, index=CLASS_ORDER, columns=CLASS_ORDER)
    normalized_table.index.name = "true_label"
    normalized_table.to_csv(TABLES_DIR / "confusion_matrix_normalized.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, values, title, fmt in (
        (axes[0], matrix, "Confusion matrix (counts)", "d"),
        (axes[1], normalized, "Confusion matrix (row-normalized)", ".2f"),
    ):
        image = ax.imshow(values, cmap="Blues")
        ax.set_title(title)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_xticks(range(len(CLASS_ORDER)), CLASS_ORDER, rotation=25)
        ax.set_yticks(range(len(CLASS_ORDER)), CLASS_ORDER)
        for row in range(len(CLASS_ORDER)):
            for col in range(len(CLASS_ORDER)):
                ax.text(col, row, format(values[row, col], fmt), ha="center", va="center")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    return table


def _save_reliability(table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="black", label="Perfect calibration")
    for label in CLASS_ORDER:
        subset = table.loc[
            (table["class"] == label) & (table["count"] > 0)
        ]
        ax.plot(
            subset["mean_predicted_probability"],
            subset["observed_positive_rate"],
            marker="o",
            label=label,
        )
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive rate")
    ax.set_title("One-vs-rest reliability on held-out data")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(title="Class")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "reliability.png", dpi=160)
    plt.close(fig)


def _save_class_performance(y_true: pd.Series, y_pred: np.ndarray) -> pd.DataFrame:
    report = classification_report(
        y_true,
        y_pred,
        labels=CLASS_ORDER,
        output_dict=True,
        zero_division=0,
    )
    rows = [
        {
            "class": label,
            "precision": report[label]["precision"],
            "recall": report[label]["recall"],
            "f1": report[label]["f1-score"],
            "support": int(report[label]["support"]),
        }
        for label in CLASS_ORDER
    ]
    table = pd.DataFrame(rows)
    table.to_csv(TABLES_DIR / "per_class_metrics.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(CLASS_ORDER))
    width = 0.25
    for offset, metric in enumerate(("precision", "recall", "f1")):
        ax.bar(x + (offset - 1) * width, table[metric], width, label=metric.title())
    ax.set_xticks(x, CLASS_ORDER)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score (unitless)")
    ax.set_title("Per-class held-out performance")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "per_class_performance.png", dpi=160)
    plt.close(fig)
    return table


def _save_feature_importance(
    trained: dict[str, Any],
    splits: DataSplits,
) -> pd.DataFrame:
    selected_name = trained["best_model_name"]
    validation_estimator = trained["validation_estimators"][selected_name]
    result = permutation_importance(
        validation_estimator,
        splits.X_validation,
        splits.y_validation,
        scoring="f1_macro",
        n_repeats=5,
        random_state=SEED,
        n_jobs=1,
    )
    table = pd.DataFrame(
        {
            "feature": FEATURE_NAMES,
            "mean_macro_f1_decrease": result.importances_mean,
            "std_macro_f1_decrease": result.importances_std,
        }
    ).sort_values("mean_macro_f1_decrease", ascending=False)
    table.to_csv(TABLES_DIR / "feature_importance.csv", index=False)
    plot_data = table.sort_values("mean_macro_f1_decrease")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(
        plot_data["feature"],
        plot_data["mean_macro_f1_decrease"],
        xerr=plot_data["std_macro_f1_decrease"],
    )
    ax.set_xlabel("Decrease in validation macro F1 (unitless)")
    ax.set_ylabel("Photometric feature")
    ax.set_title(f"Permutation importance: {selected_name}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=160)
    plt.close(fig)
    return table


def _save_bootstrap_figure(table: pd.DataFrame) -> None:
    selected = table.loc[table["metric"].isin(["accuracy", "macro_f1", "balanced_accuracy"])]
    fig, ax = plt.subplots(figsize=(8, 4))
    y = np.arange(len(selected))
    ax.errorbar(
        selected["estimate"],
        y,
        xerr=[
            selected["estimate"] - selected["ci_2_5"],
            selected["ci_97_5"] - selected["estimate"],
        ],
        fmt="o",
        capsize=4,
    )
    ax.set_yticks(y, selected["metric"])
    ax.set_xlabel("Score (unitless), class-stratified bootstrap percentile interval")
    ax.set_title("Held-out metric uncertainty")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "bootstrap_intervals.png", dpi=160)
    plt.close(fig)


def _save_class_distribution(frame: pd.DataFrame, splits: DataSplits) -> pd.DataFrame:
    counts = frame["class"].value_counts().reindex(CLASS_ORDER, fill_value=0)
    table = pd.DataFrame({"class": counts.index, "count": counts.values})
    table.to_csv(TABLES_DIR / "class_distribution.csv", index=False)
    split_counts = pd.DataFrame(
        {
            "split": ["train", "validation", "test"],
            "rows": [len(splits.y_train), len(splits.y_validation), len(splits.y_test)],
        }
    )
    split_counts.to_csv(TABLES_DIR / "split_sizes.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(table["class"], table["count"])
    ax.set_xlabel("Spectroscopic reference label")
    ax.set_ylabel("Objects (count)")
    ax.set_title("Input sample class distribution")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_distribution.png", dpi=160)
    plt.close(fig)
    return table


def evaluate_models(
    *,
    frame: pd.DataFrame,
    splits: DataSplits,
    trained: dict[str, Any],
    data_source: dict[str, Any],
    model_path: Path,
    feature_names: tuple[str, ...] = FEATURE_NAMES,
) -> dict[str, Any]:
    """Evaluate every comparison model on test exactly once and write artifacts."""
    from joblib import dump

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    model_probabilities: dict[str, np.ndarray] = {}
    model_predictions: dict[str, np.ndarray] = {}
    comparison_rows = []
    for name, estimator in trained["models"].items():
        prediction = estimator.predict(splits.X_test)
        probabilities = estimator.predict_proba(splits.X_test)
        model_predictions[name] = prediction
        model_probabilities[name] = probabilities
        row = {
            "model": name,
            **calculate_metrics(
                splits.y_test,
                prediction,
                probabilities,
                classes=list(estimator.classes_),
            ),
        }
        row["validation_macro_f1"] = trained["validation_macro_f1"].get(name, np.nan)
        comparison_rows.append(row)

    comparison = pd.DataFrame(comparison_rows).sort_values(
        "validation_macro_f1", ascending=False, na_position="last"
    )
    comparison["selected"] = comparison["model"] == trained["best_model_name"]
    comparison.to_csv(TABLES_DIR / "model_comparison.csv", index=False)

    winner_name = trained["best_model_name"]
    y_pred = model_predictions[winner_name]
    y_probability = model_probabilities[winner_name]
    model_classes = np.asarray(trained["best_model"].classes_)
    metrics = calculate_metrics(
        splits.y_test, y_pred, y_probability, classes=list(model_classes)
    )
    bootstrap = bootstrap_intervals(
        splits.y_test,
        y_pred,
        y_probability,
        classes=list(model_classes),
    )
    bootstrap.to_csv(TABLES_DIR / "bootstrap_confidence_intervals.csv", index=False)
    reliability = _reliability_table(splits.y_test, y_probability, model_classes)
    reliability.to_csv(TABLES_DIR / "reliability.csv", index=False)
    _save_confusion(splits.y_test, y_pred)
    per_class = _save_class_performance(splits.y_test, y_pred)
    importance = _save_feature_importance(trained, splits)
    _save_bootstrap_figure(bootstrap)
    class_distribution = _save_class_distribution(frame, splits)

    max_probability = y_probability.max(axis=1)
    confidence = pd.DataFrame(
        {
            "objID": splits.ids_test,
            "true_label": splits.y_test,
            "predicted_label": y_pred,
            "confidence": max_probability,
        }
    )
    confidence.to_csv(TABLES_DIR / "test_predictions.csv", index=False)
    errors = confidence.loc[confidence["true_label"] != confidence["predicted_label"]]
    errors.to_csv(TABLES_DIR / "misclassified_test.csv", index=False)
    confidence["is_error"] = confidence["true_label"] != confidence["predicted_label"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, subset in confidence.groupby("is_error"):
        ax.hist(
            subset["confidence"],
            bins=np.linspace(0, 1, 11),
            alpha=0.65,
            label="Misclassified" if label else "Correct",
        )
    ax.set_xlabel("Maximum predicted class probability")
    ax.set_ylabel("Test objects (count)")
    ax.set_title("Prediction confidence and error status")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confidence_by_error.png", dpi=160)
    plt.close(fig)

    import importlib.metadata

    metadata = {
        "seed": SEED,
        "model_name": winner_name,
        "model_params": trained["best_params"],
        "feature_names": list(feature_names),
        "label_name": "SpecObj.class",
        "input_scope": "photometry only",
        "forbidden_model_inputs": [
            "z",
            "zErr",
            "spectral line data",
            "specClass subclass",
            "ra",
            "dec",
            "objID",
            "any identifier",
        ],
        "training_rows": len(splits.y_train),
        "validation_rows": len(splits.y_validation),
        "development_rows": len(trained["development_y"]),
        "model_selection_validation_macro_f1": trained["validation_macro_f1"],
        "calibration": "sigmoid, stratified three-fold cross-validation on train+validation",
        "package_versions": {
            name: importlib.metadata.version(name)
            for name in (
                "numpy",
                "pandas",
                "scikit-learn",
                "matplotlib",
                "streamlit",
                "joblib",
                "requests",
                "scipy",
            )
        },
    }
    model_bundle = {
        "model": trained["best_model"],
        "metadata": metadata,
        "feature_names": list(feature_names),
        "classes": list(model_classes),
    }
    dump(model_bundle, model_path)

    metrics_payload: dict[str, Any] = {
        "seed": SEED,
        "dataset": {
            "rows_after_quality_cuts": int(len(frame)),
            "class_counts": {
                str(key): int(value)
                for key, value in frame["class"].value_counts().reindex(CLASS_ORDER, fill_value=0).items()
            },
            "split_rows": {
                "train": int(len(splits.y_train)),
                "validation": int(len(splits.y_validation)),
                "test": int(len(splits.y_test)),
            },
            "split_fractions": {
                "train": float(len(splits.y_train) / len(frame)),
                "validation": float(len(splits.y_validation) / len(frame)),
                "test": float(len(splits.y_test) / len(frame)),
            },
            "class_distribution_table": "artifacts/tables/class_distribution.csv",
            "split_sizes_table": "artifacts/tables/split_sizes.csv",
        },
        "data_source": data_source,
        "selected_model": winner_name,
        "selected_model_params": trained["best_params"],
        "validation_macro_f1_by_model": trained["validation_macro_f1"],
        "test_metrics": metrics,
        "bootstrap": {
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed": SEED,
            "confidence_level": 0.95,
            "method": "class-stratified percentile bootstrap",
            "intervals": {
                row["metric"]: {
                    "estimate": float(row["estimate"]),
                    "ci_2_5": float(row["ci_2_5"]),
                    "ci_97_5": float(row["ci_97_5"]),
                }
                for row in bootstrap.to_dict(orient="records")
            },
        },
        "per_class_metrics": per_class.to_dict(orient="records"),
        "model_comparison": comparison.to_dict(orient="records"),
        "feature_importance_top": importance.head(5).to_dict(orient="records"),
        "misclassified_test_rows": int(len(errors)),
        "test_error_rate": float(len(errors) / len(splits.y_test)),
        "calibration": metadata["calibration"],
        "model_file": str(model_path.relative_to(ARTIFACTS_DIR.parent)).replace("\\", "/"),
        "feature_list_file": "artifacts/feature_list.json",
        "tables": sorted(path.name for path in TABLES_DIR.glob("*.csv")),
        "figures": sorted(path.name for path in FIGURES_DIR.glob("*.png")),
        "package_versions": metadata["package_versions"],
    }
    METRICS_PATH.write_text(
        json.dumps(metrics_payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return metrics_payload


def write_report(metrics_path: Path = METRICS_PATH, output_path: Path | None = None) -> None:
    """Generate REPORT.md only from recorded pipeline metrics and CSV artifacts."""
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    output_path = output_path or metrics_path.parent.parent / "REPORT.md"
    dataset = metrics["dataset"]
    test = metrics["test_metrics"]
    report = metrics["bootstrap"]["intervals"]
    source = metrics["data_source"]
    class_rows = "\n".join(
        f"| {row['class']} | {row['precision']:.3f} | {row['recall']:.3f} | "
        f"{row['f1']:.3f} | {row['support']} |"
        for row in metrics["per_class_metrics"]
    )
    model_rows = "\n".join(
        f"| {row['model']} | {row['validation_macro_f1']:.3f} | "
        f"{row['macro_f1']:.3f} | {row['accuracy']:.3f} |"
        for row in metrics["model_comparison"]
    )
    interval_rows = "\n".join(
        f"| {name} | {values['estimate']:.3f} | "
        f"{values['ci_2_5']:.3f}–{values['ci_97_5']:.3f} |"
        for name, values in report.items()
    )
    class_counts = ", ".join(
        f"{name}: {count}" for name, count in dataset["class_counts"].items()
    )
    split_rows = ", ".join(
        f"{name}: {count} ({dataset['split_fractions'][name]:.1%})"
        for name, count in dataset["split_rows"].items()
    )
    acquisition_statement = (
        f"Real acquisition succeeded from {source.get('source', 'the source')}."
        if source.get("acquisition_success")
        else (
            "No live SDSS rows were acquired. This report describes a synthetic offline "
            "demonstration sample only; its scores do not estimate performance on real SDSS data. "
            + (
                f"Acquisition status: {source['acquisition_note']}."
                if source.get("acquisition_note")
                else str(source.get("limitation", ""))
            )
        )
    )
    body = f"""# SkyClass evaluation report

## Scope and data limitations

{acquisition_statement}

The target is the spectroscopic `SpecObj.class` label. The model receives only
photometric colors, the `psfMag_r - modelMag_r` morphology proxy, and magnitude
errors. Redshift and sky coordinates are retained only in a separate
analysis-metadata table. Identifiers, redshift, spectroscopic measurements, and
spectral subclasses are excluded from model features.

The post-quality-cut sample contains **{dataset['rows_after_quality_cuts']}**
objects ({class_counts}). Stratified partitions contain {split_rows}. The
deterministic seed is **{metrics['seed']}**.

## Model selection and test performance

The selected model was **{metrics['selected_model']}**, selected by validation
macro F1 and refit on training plus validation data. The final model uses
{metrics['calibration']}. The held-out test set was not used for model selection.

| Model | Validation macro F1 | Test macro F1 | Test accuracy |
|---|---:|---:|---:|
{model_rows}

Selected model held-out metrics: accuracy **{test['accuracy']:.3f}**,
balanced accuracy **{test['balanced_accuracy']:.3f}**, macro precision
**{test['macro_precision']:.3f}**, macro recall **{test['macro_recall']:.3f}**,
macro F1 **{test['macro_f1']:.3f}**, weighted F1 **{test['weighted_f1']:.3f}**,
log loss **{test['log_loss']:.3f}**, and multiclass Brier score
**{test['multiclass_brier_score']:.3f}**.

### Per-class held-out results

| Class | Precision | Recall | F1 | Support (objects) |
|---|---:|---:|---:|---:|
{class_rows}

### Class-stratified bootstrap uncertainty

Intervals are percentile intervals from **{metrics['bootstrap']['resamples']}**
class-stratified test resamples, using seed **{metrics['bootstrap']['seed']}**.

| Metric | Estimate | {metrics['bootstrap']['confidence_level']:.0%} interval |
|---|---:|---:|
{interval_rows}

## Error analysis

The held-out test error count is **{metrics['misclassified_test_rows']}** out of
**{dataset['split_rows']['test']}** objects (error rate
**{metrics['test_error_rate']:.3f}**). See the confusion matrices,
per-class metrics, reliability table, feature importance, prediction confidence,
and misclassified-object tables under `artifacts/`.

These are exploratory results on a small demo sample. Confidence intervals are
wide when the corresponding class has little support; calibration curves and
feature importance are descriptive, not evidence of physical causality. No
generalization claim to the SDSS catalog is supported by synthetic data.
"""
    output_path.write_text(body, encoding="utf-8")
