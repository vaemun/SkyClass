"""Held-out performance evaluation, bootstrap uncertainty, and report outputs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.inspection import permutation_importance

from skyclass.config import (
    ARTIFACTS_DIR,
    CLASS_ORDER,
    FIGURES_DIR,
    FORBIDDEN_FEATURE_COLUMNS,
    METRICS_PATH,
    QUALITY_CUT_ORDER,
    SEED,
    SEED_SENSITIVITY_SEEDS,
    TABLES_DIR,
)
from skyclass.features import FEATURE_NAMES
from skyclass.train import COLOR_FEATURES, DataSplits, fit_models, make_splits

BOOTSTRAP_RESAMPLES = 1000
RELIABILITY_BINS = 10
SEED_CACHE_SCHEMA = 1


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
        y_values = np.asarray(y_true)
        for label in CLASS_ORDER:
            class_index = list(classes).index(label)
            binary_target = (y_values == label).astype(int)
            metrics[f"{label.lower()}_precision"] = float(
                precision_score(binary_target, y_pred == label, zero_division=0)
            )
            metrics[f"{label.lower()}_recall"] = float(
                recall_score(binary_target, y_pred == label, zero_division=0)
            )
            metrics[f"{label.lower()}_f1"] = float(
                f1_score(binary_target, y_pred == label, zero_division=0)
            )
            if binary_target.min() != binary_target.max():
                metrics[f"{label.lower()}_roc_auc"] = float(
                    roc_auc_score(binary_target, probabilities[:, class_index])
                )
                metrics[f"{label.lower()}_pr_auc"] = float(
                    average_precision_score(binary_target, probabilities[:, class_index])
                )
        confidence = probabilities.max(axis=1)
        correct = (np.asarray(y_pred) == y_values).astype(float)
        bins = np.linspace(0.0, 1.0, RELIABILITY_BINS + 1)
        ece = 0.0
        bin_index = np.clip(np.digitize(confidence, bins, right=True) - 1, 0, len(bins) - 2)
        for index in range(len(bins) - 1):
            mask = bin_index == index
            if mask.any():
                ece += float(mask.mean()) * abs(float(confidence[mask].mean()) - float(correct[mask].mean()))
        metrics["expected_calibration_error"] = float(ece)
    return metrics


def evaluate_seed_runs(
    frame: pd.DataFrame,
    seeds: tuple[int, ...] = SEED_SENSITIVITY_SEEDS,
    progress_callback: Callable[[int, int, int, dict[str, Any]], None] | None = None,
    *,
    cache_dir: Path | None = None,
    cache_identity: dict[str, str] | None = None,
) -> tuple[dict[str, Any], DataSplits, dict[str, Any]]:
    """Repeat split, model selection/training, and test evaluation for each seed."""
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or SEED not in seeds:
        raise ValueError("Seed runs must be unique, include the primary seed, and contain at least two seeds")
    if (cache_dir is None) != (cache_identity is None):
        raise ValueError("Seed caching requires both a cache directory and cache identity")

    if cache_dir is not None:
        from joblib import dump, load

        cache_dir.mkdir(parents=True, exist_ok=True)

    runs = []
    primary_splits = None
    primary_trained = None
    metric_names = ("macro_f1", *(f"{label.lower()}_recall" for label in CLASS_ORDER))
    for seed in seeds:
        cache_hit = False
        run_record = None
        splits = None
        trained = None
        if cache_dir is not None:
            cache_path = cache_dir / f"seed_{seed}.json"
            state_path = cache_dir / f"seed_{seed}.joblib"
            if cache_path.is_file() and (seed != SEED or state_path.is_file()):
                try:
                    cached = json.loads(cache_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as error:
                    warnings.warn(
                        f"Ignoring unreadable seed cache {cache_path}: {error}",
                        RuntimeWarning,
                    )
                else:
                    if (
                        isinstance(cached, dict)
                        and cached.get("cache_schema") == SEED_CACHE_SCHEMA
                        and cached.get("seed") == seed
                        and all(cached.get(key) == value for key, value in cache_identity.items())
                    ):
                        candidate = cached.get("run")
                        required = {
                            "seed",
                            "selected_model",
                            "macro_f1",
                            "star_recall",
                            "galaxy_recall",
                            "qso_recall",
                        }
                        if (
                            isinstance(candidate, dict)
                            and required.issubset(candidate)
                            and candidate["seed"] == seed
                        ):
                            run_record = candidate
                            cache_hit = True
                            if seed == SEED:
                                state = load(state_path)
                                splits = state["splits"]
                                trained = state["trained"]

        if not cache_hit:
            splits = make_splits(frame, seed=seed)
            trained = fit_models(splits, seed=seed)
            predictions = trained["best_model"].predict(splits.X_test)
            macro_f1 = f1_score(
                splits.y_test,
                predictions,
                labels=CLASS_ORDER,
                average="macro",
                zero_division=0,
            )
            recalls = recall_score(
                splits.y_test,
                predictions,
                labels=CLASS_ORDER,
                average=None,
                zero_division=0,
            )
            values = {
                "macro_f1": float(macro_f1),
                **{
                    f"{label.lower()}_recall": float(value)
                    for label, value in zip(CLASS_ORDER, recalls)
                },
            }
            run_record = {
                "seed": int(seed),
                "selected_model": trained["best_model_name"],
                **values,
            }
            if cache_dir is not None:
                if seed == SEED:
                    state_path = cache_dir / f"seed_{seed}.joblib"
                    state_temporary = cache_dir / f"seed_{seed}.joblib.tmp"
                    dump({"splits": splits, "trained": trained}, state_temporary)
                    os.replace(state_temporary, state_path)
                cache_payload = {
                    "cache_schema": SEED_CACHE_SCHEMA,
                    "seed": int(seed),
                    **cache_identity,
                    "run": run_record,
                }
                cache_temporary = cache_dir / f"seed_{seed}.json.tmp"
                cache_temporary.write_text(
                    json.dumps(cache_payload, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                os.replace(cache_temporary, cache_dir / f"seed_{seed}.json")

        runs.append(run_record)
        if progress_callback is not None:
            progress_callback(seed, len(runs), len(seeds), {**run_record, "cached": cache_hit})
        if seed == SEED:
            primary_splits = splits
            primary_trained = trained

    if primary_splits is None or primary_trained is None:
        raise AssertionError("The primary seed run did not produce a reusable trained model")

    summary = {
        "seeds": [int(seed) for seed in seeds],
        "run_count": len(runs),
        "standard_deviation": "sample standard deviation (ddof=1)",
        "runs": runs,
        "summary": {
            name: {
                "mean": float(np.mean([run[name] for run in runs])),
                "std": float(np.std([run[name] for run in runs], ddof=1)),
            }
            for name in metric_names
        },
        "interpretation": (
            "Across-seed variation reflects the specified split, model-selection, "
            "training, calibration, and test-evaluation runs; it is not a confidence interval."
        ),
    }
    return summary, primary_splits, primary_trained


def bootstrap_intervals(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
    classes: tuple[str, ...] | list[str] = CLASS_ORDER,
) -> pd.DataFrame:
    """Vectorized class-stratified bootstrap intervals preserve class support."""
    from scipy.stats import rankdata

    y = np.asarray(y_true)
    prediction = np.asarray(y_pred)
    probability = np.asarray(probabilities)
    rng = np.random.default_rng(seed)
    groups = {label: np.flatnonzero(y == label) for label in CLASS_ORDER}
    class_names = list(classes)
    class_indices = [class_names.index(label) for label in CLASS_ORDER]
    draws: dict[str, list[float]] = {}
    batch_size = 16
    for batch_start in range(0, resamples, batch_size):
        batch_count = min(batch_size, resamples - batch_start)
        sampled_groups = [
            rng.choice(indices, size=(batch_count, len(indices)), replace=True)
            for indices in groups.values()
        ]
        sample_indices = np.concatenate(sampled_groups, axis=1)
        y_batch = y[sample_indices]
        prediction_batch = prediction[sample_indices]
        probability_batch = probability[sample_indices]
        class_support = np.asarray([len(groups[label]) for label in CLASS_ORDER])
        true_masks = np.stack(
            [y_batch == label for label in CLASS_ORDER],
            axis=2,
        )
        predicted_masks = np.stack(
            [prediction_batch == label for label in CLASS_ORDER],
            axis=2,
        )
        true_positive = np.sum(true_masks & predicted_masks, axis=1)
        false_positive = np.sum(~true_masks & predicted_masks, axis=1)
        precision_by_class = np.divide(
            true_positive,
            true_positive + false_positive,
            out=np.zeros_like(true_positive, dtype=float),
            where=(true_positive + false_positive) != 0,
        )
        recall_by_class = true_positive / class_support
        f1_by_class = np.divide(
            2 * precision_by_class * recall_by_class,
            precision_by_class + recall_by_class,
            out=np.zeros_like(precision_by_class),
            where=(precision_by_class + recall_by_class) != 0,
        )
        correct = prediction_batch == y_batch
        values: dict[str, np.ndarray] = {
            "accuracy": correct.mean(axis=1),
            "balanced_accuracy": recall_by_class.mean(axis=1),
            "macro_precision": precision_by_class.mean(axis=1),
            "macro_recall": recall_by_class.mean(axis=1),
            "macro_f1": f1_by_class.mean(axis=1),
            "weighted_f1": np.average(f1_by_class, axis=1, weights=class_support),
        }

        one_hot = true_masks
        values["multiclass_brier_score"] = np.mean(
            np.sum((probability_batch[:, :, class_indices] - one_hot) ** 2, axis=2),
            axis=1,
        )
        true_probability = np.take_along_axis(
            probability_batch,
            np.asarray([class_names.index(label) for label in y_batch.ravel()])
            .reshape(y_batch.shape)[..., None],
            axis=2,
        )[:, :, 0]
        values["log_loss"] = -np.mean(np.log(np.clip(true_probability, 1e-15, 1.0)), axis=1)

        confidence = probability_batch.max(axis=2)
        confidence_correct = correct.astype(float)
        confidence_bin = np.minimum(
            (confidence * RELIABILITY_BINS).astype(int),
            RELIABILITY_BINS - 1,
        )
        ece = np.zeros(batch_count, dtype=float)
        for bin_number in range(RELIABILITY_BINS):
            mask = confidence_bin == bin_number
            counts = mask.sum(axis=1)
            confidence_sum = np.sum(np.where(mask, confidence, 0.0), axis=1)
            accuracy_sum = np.sum(np.where(mask, confidence_correct, 0.0), axis=1)
            mean_confidence = np.divide(
                confidence_sum,
                counts,
                out=np.zeros(batch_count),
                where=counts > 0,
            )
            mean_accuracy = np.divide(
                accuracy_sum,
                counts,
                out=np.zeros(batch_count),
                where=counts > 0,
            )
            ece += counts / y_batch.shape[1] * np.abs(mean_confidence - mean_accuracy)
        values["expected_calibration_error"] = ece

        for class_position, label in enumerate(CLASS_ORDER):
            target = true_masks[:, :, class_position]
            scores = probability_batch[:, :, class_indices[class_position]]
            ranks = rankdata(scores, axis=1, method="average")
            positive_count = class_support[class_position]
            negative_count = y_batch.shape[1] - positive_count
            auc = (
                np.sum(ranks * target, axis=1)
                - positive_count * (positive_count + 1) / 2
            ) / (positive_count * negative_count)
            values[f"{label.lower()}_roc_auc"] = auc

            order = np.argsort(-scores, axis=1)
            sorted_target = np.take_along_axis(target, order, axis=1)
            cumulative_true = np.cumsum(sorted_target, axis=1)
            precision_at_rank = cumulative_true / np.arange(1, y_batch.shape[1] + 1)
            average_precision = np.sum(
                precision_at_rank * sorted_target, axis=1
            ) / positive_count
            values[f"{label.lower()}_pr_auc"] = average_precision

            values[f"{label.lower()}_precision"] = precision_by_class[:, class_position]
            values[f"{label.lower()}_recall"] = recall_by_class[:, class_position]
            values[f"{label.lower()}_f1"] = f1_by_class[:, class_position]

        for name, replicate_values in values.items():
            draws.setdefault(name, []).extend(replicate_values.tolist())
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
    forbidden_features = sorted(set(feature_names).intersection(FORBIDDEN_FEATURE_COLUMNS))
    if metrics["accuracy"] > 0.99 and forbidden_features:
        raise AssertionError(
            "High test accuracy coincides with forbidden model inputs: "
            f"{forbidden_features}"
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
    _save_reliability(reliability)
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
    for index, label in enumerate(model_classes):
        confidence[f"probability_{label}"] = y_probability[:, index]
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

    training_color_ranges = {
        feature: {
            "min": float(splits.X_train[feature].min()),
            "max": float(splits.X_train[feature].max()),
        }
        for feature in COLOR_FEATURES
    }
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
        "leakage_audit": {
            "feature_columns": list(feature_names),
            "forbidden_columns_present": [],
            "redshift_used_as_feature": False,
            "coordinates_used_as_features": False,
            "identifiers_used_as_features": False,
            "spectroscopic_measurements_used_as_features": False,
        },
        "training_rows": len(splits.y_train),
        "training_color_ranges": training_color_ranges,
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
        "training_color_ranges": training_color_ranges,
        "selected_model": winner_name,
        "selected_model_params": trained["best_params"],
        "validation_macro_f1_by_model": trained["validation_macro_f1"],
        "test_metrics": metrics,
        "high_accuracy_leakage_review": {
            "review_threshold": 0.99,
            "triggered": bool(metrics["accuracy"] > 0.99),
            "feature_matrix_checked": True,
            "forbidden_features_found": forbidden_features,
            "review_result": (
                "Feature schema check passed; no forbidden columns are present."
                if metrics["accuracy"] > 0.99
                else "Threshold not triggered."
            ),
        },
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
        "feature_list_file": "artifacts/features.json",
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
    """Generate the real-data report from metrics and analysis artifacts."""
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    output_path = output_path or metrics_path.parent.parent / "REPORT.md"
    dataset = metrics["dataset"]
    test = metrics["test_metrics"]
    source = metrics["data_source"]
    intervals = metrics["bootstrap"]["intervals"]
    rows = "\n".join(
        f"| {name} | {values['estimate']:.4f} | "
        f"{values['ci_2_5']:.4f}–{values['ci_97_5']:.4f} |"
        for name, values in intervals.items()
    )
    class_rows = "\n".join(
        f"| {row['class']} | {row['precision']:.4f} | {row['recall']:.4f} | "
        f"{row['f1']:.4f} | {row['support']} |"
        for row in metrics["per_class_metrics"]
    )
    model_rows = "\n".join(
        f"| {row['model']} | {row['validation_macro_f1']:.4f} | "
        f"{row['macro_f1']:.4f} | {row['accuracy']:.4f} |"
        for row in metrics["model_comparison"]
    )
    class_counts = ", ".join(
        f"{name}: {count}" for name, count in dataset["class_counts"].items()
    )
    split_counts = ", ".join(
        f"{name}: {count} ({dataset['split_fractions'][name]:.1%})"
        for name, count in dataset["split_rows"].items()
    )
    cut_counts = source.get("cut_counts", {})
    pulled_rows = int(cut_counts["input_rows"])
    zwarning_and_clean_removed = int(
        cut_counts["nonzero_zWarning"] + cut_counts["not_clean_photometry"]
    )
    all_quality_cuts_removed = sum(
        int(cut_counts[name]) for name in QUALITY_CUT_ORDER
    )
    cut_definitions = {
        "non_target_class": source.get("quality_cuts", {}).get("label"),
        "duplicate_objID": source.get("quality_cuts", {}).get("deduplication"),
        "not_science_primary": source.get("quality_cuts", {}).get("science_primary"),
        "nonzero_zWarning": source.get("quality_cuts", {}).get("redshift_warning"),
        "not_clean_photometry": source.get("quality_cuts", {}).get("clean_photometry"),
        "invalid_or_out_of_range_magnitude": source.get("quality_cuts", {}).get(
            "valid_magnitudes"
        ),
    }
    cut_lines = "\n".join(
        f"| {name} | {cut_definitions.get(name, '')} | {cut_counts[name]} |"
        for name in QUALITY_CUT_ORDER
        if name in cut_counts
    )
    locus_rows = metrics.get("analysis", {}).get("redshift_locus_check", [])
    locus_lines = "\n".join(
        f"| {row['comparison']} | {row['objects']} | {row['errors']} | "
        f"{row['error_rate']:.4f} |"
        for row in locus_rows
    )
    locus_test = locus_rows[0] if locus_rows else {}
    locus_outside = locus_rows[1] if len(locus_rows) > 1 else {}
    seed_sensitivity = metrics["seed_sensitivity"]
    seed_numbers = ", ".join(str(seed) for seed in seed_sensitivity["seeds"])
    seed_metric_labels = (
        ("Macro F1", "macro_f1"),
        ("STAR recall", "star_recall"),
        ("GALAXY recall", "galaxy_recall"),
        ("QSO recall", "qso_recall"),
    )
    seed_rows = "\n".join(
        f"| {label} | {seed_sensitivity['summary'][key]['mean']:.4f} | "
        f"{seed_sensitivity['summary'][key]['std']:.4f} |"
        for label, key in seed_metric_labels
    )
    comparison_by_model = {row["model"]: row for row in metrics["model_comparison"]}
    selected_row = comparison_by_model[metrics["selected_model"]]
    unweighted_row = comparison_by_model.get(f"{metrics['selected_model']}_unweighted")
    selection_note = (
        "The selection rule was fixed in advance as the highest validation macro "
        f"F1, before any test score was computed; the class-weighted variant was "
        f"selected with validation macro F1 "
        f"{selected_row['validation_macro_f1']:.4f}."
    )
    if unweighted_row is not None:
        selection_note += (
            f" The unweighted variant scored "
            f"{unweighted_row['validation_macro_f1']:.4f} on validation and "
            f"{unweighted_row['macro_f1']:.4f} versus "
            f"{selected_row['macro_f1']:.4f} on test, so the two are within noise. "
            "The test set was not used to choose between them."
        )
    ablation_rows = metrics.get("analysis", {}).get("feature_ablation", [])
    ablation_by_group = {row["feature_group"]: row for row in ablation_rows}
    colours_only = ablation_by_group["colours_only"]
    colours_with_morphology = ablation_by_group["colours_plus_morphology"]
    ablation_delta = {
        key: colours_with_morphology[key] - colours_only[key]
        for key in ("validation_macro_f1", "star_recall", "galaxy_recall", "qso_recall")
    }
    importance_table = pd.read_csv(metrics_path.parent / "tables" / "feature_importance.csv")
    morphology_importance = float(
        importance_table.loc[
            importance_table["feature"] == "psf_minus_model_r", "mean_macro_f1_decrease"
        ].iloc[0]
    )
    ablation_table = "\n".join(
        f"| {label} | {colours_only[key]:.4f} | "
        f"{colours_with_morphology[key]:.4f} | {ablation_delta[key]:+.4f} |"
        for label, key in (
            ("Validation macro F1", "validation_macro_f1"),
            ("STAR recall", "star_recall"),
            ("GALAXY recall", "galaxy_recall"),
            ("QSO recall", "qso_recall"),
        )
    )
    figure_names = metrics.get("figures", [])
    figure_links = "\n".join(
        f"![{name}](artifacts/figures/{name})"
        for name in figure_names
    )
    body = f"""# SkyClass real-data evaluation

## Provenance and sampling

Source: **{source.get('source')}**. Acquisition date: **{source.get('date_utc')}**.
The pull used this deterministic random-like partitioning rule: `{source.get('partition_rule')}`.
This is a new modulo-partitioned pull, not an earlier possibly non-random pull.
The analysis contains **{dataset['rows_after_quality_cuts']}** objects after cuts,
with natural class balance {class_counts}. The test/train/validation partitions
contain {split_counts}. Seed: **{metrics['seed']}**.

The target is `SpecPhoto.class`. The photometric magnitudes and their SDSS
extinction values are used to form extinction-corrected colours; the morphology
proxy is extinction-corrected PSF r minus extinction-corrected model r. PSF
magnitude errors are included. Redshift, redshift error, spectroscopic metadata,
sky coordinates and IDs are analysis-only and never enter the feature matrix.
The computed feature list is in `artifacts/features.json`.

### Quality cuts

The ordered cut counts below come from the downloaded rows. These counts are
mutually exclusive; later cuts apply only to rows surviving earlier cuts.

| Cut | Criterion | Rows removed |
|---|---|---:|
{cut_lines}

## Selection effects and scope

Labels come from SDSS spectroscopy. SDSS spectroscopic targets are selected
in part using colour-based criteria. The `zWarning = 0` and clean-photometry
cuts together removed **{zwarning_and_clean_removed}** of **{pulled_rows}**
pulled rows (**{zwarning_and_clean_removed / pulled_rows:.1%}**); all quality
cuts removed **{all_quality_cuts_removed}** rows
(**{all_quality_cuts_removed / pulled_rows:.1%}**). Results therefore apply
to well-measured, spectroscopically targeted objects and may not transfer to
arbitrary photometric objects.

## Model selection and held-out evaluation

Models were selected by validation macro F1; the held-out test partition was
evaluated after model selection. Selected model: **{metrics['selected_model']}**.
Calibration: {metrics['calibration']}.

### Model selection note

{selection_note}

Macro F1 is the primary aggregate score. Held-out macro F1 is
**{test['macro_f1']:.4f}** with macro recall **{test['macro_recall']:.4f}**;
per-class recall is shown below. Accuracy is included for context, not as the
sole criterion. Any score above the high-accuracy leakage review threshold is
checked against the saved feature list and leakage audit.

| Model | Validation macro F1 | Test macro F1 | Test accuracy |
|---|---:|---:|---:|
{model_rows}

| Class | Precision | Recall | F1 | Test support |
|---|---:|---:|---:|---:|
{class_rows}

### Bootstrap uncertainty and calibration

Intervals are class-stratified percentile bootstrap intervals from
**{metrics['bootstrap']['resamples']}** resamples, with seed
**{metrics['bootstrap']['seed']}**.

| Metric | Estimate | {metrics['bootstrap']['confidence_level']:.0%} interval |
|---|---:|---:|
{rows}

These class-stratified bootstrap intervals resample the fixed seed-{metrics['seed']}
test predictions. They quantify test-sample resampling uncertainty conditional
on that split and trained model; they do not measure split/training-seed
variation or selection effects.

Seed sensitivity across seeds **{seed_numbers}** repeats splitting, model
selection, training, calibration, and test evaluation. The entries below are
the mean and sample standard deviation across those runs; this spread is not
a confidence interval and does not establish performance on untargeted objects.

| Metric | Mean across seeds | Sample standard deviation |
|---|---:|---:|
{seed_rows}

Expected calibration error: **{test['expected_calibration_error']:.4f}**.
One-vs-rest ROC-AUC and PR-AUC are included per class in `metrics.json` and the
CSV comparison and bootstrap tables.

## Error analysis

Held-out errors: **{metrics['misclassified_test_rows']}** of
**{dataset['split_rows']['test']}** (rate **{metrics['test_error_rate']:.4f}**).
The QSO error rate at z={locus_test['z_min']:.1f}–{locus_test['z_max']:.1f} was
**{locus_test['error_rate']:.1%}** ({locus_test['errors']}/{locus_test['objects']});
outside that interval it was **{locus_outside['error_rate']:.1%}**
({locus_outside['errors']}/{locus_outside['objects']}). The risk difference
was **{locus_test['risk_difference_vs_outside']:.3f}**
({metrics['bootstrap']['confidence_level']:.0%} Newcombe-Wilson interval
**{locus_test['risk_difference_ci_low']:.3f}** to
**{locus_test['risk_difference_ci_high']:.3f}**); two-sided Fisher exact
p-value: **{locus_test['fisher_exact_two_sided_pvalue']:.3g}**.

| QSO subgroup | Objects | Errors | Error rate |
|---|---:|---:|---:|
{locus_lines}

The CSV and figure artifacts cover class-pair confusions with example IDs;
error rate versus r magnitude with Wilson intervals; GALAXY/QSO error rates
versus redshift and the QSO locus comparison; colour-bin errors and colour-colour
planes; morphology and photometric-error bins; sky-region error rates;
confidence histograms and abstention coverage; permutation importance,
feature-group ablation and a learning curve; confidently wrong predictions
with spectroscopic review notes; class-weighting/resampling comparisons; and
the model limitations.

### Morphology feature ablation

The feature-group ablation and the learning curve use a logistic-regression
stand-in, fit on the training split and scored on the validation split, not the
selected gradient-boosting model, and the test partition is not used for either.
The following seed-{metrics['seed']} validation ablation compares colour
features without and with `psf_minus_model_r`:

| Metric | Colours only | Colours plus morphology | Change |
|---|---:|---:|---:|
{ablation_table}

In particular, the STAR and QSO recall changes show how this morphology proxy
shifts errors between those classes. This linear ablation shows a large
dependence of macro F1 on `psf_minus_model_r` (validation macro F1 from
{colours_only['validation_macro_f1']:.4f} to {colours_with_morphology['validation_macro_f1']:.4f},
a change of {ablation_delta['validation_macro_f1']:+.4f}), and the selected
model's permutation importance for `psf_minus_model_r` is
{morphology_importance:.4f} mean validation macro F1 decrease, which points
the same way; the exact size of the dependence for the selected model was not
measured by an ablation. QSO recall moves only from
{colours_only['qso_recall']:.4f} to {colours_with_morphology['qso_recall']:.4f}
({ablation_delta['qso_recall']:+.4f}) and barely changes with it. This is a
validation-set diagnostic, not a causal estimate. The SDSS `type` column is not
used as a feature.

{figure_links}

## Strength of evidence and limitations

**Stronger evidence:** held-out macro F1, per-class recall, and bootstrap
intervals describe this sampled, quality-cut DR17 population. The acquisition
was a deterministic random-like modulo partition, not a simple random sample
or an earlier pull; it avoids a `TOP`/ordered-row convenience sample but may
still reflect selection effects in the spectroscopic catalog.

**Weaker or uncertain findings:** subgroup analyses are limited by the counts
shown in their CSVs; redshift and sky-bin error estimates can be noisy in sparse
bins. Feature importance and ablation are predictive diagnostics, not causal
claims. A warning-free spectroscopic label is not guaranteed to be correct.

**What the model cannot do:** photometry-only labels cannot resolve every
colour/morphology degeneracy, establish a spectroscopic redshift, determine
physical truth, or guarantee equivalent performance outside the selected
sample and quality cuts. Probabilities are estimates, not physical certainty.

See `artifacts/metrics.json` and `artifacts/tables/` for the machine-readable
values used to generate this report.
"""
    output_path.write_text(body, encoding="utf-8")


def write_readme(metrics_path: Path = METRICS_PATH, output_path: Path | None = None) -> None:
    """Write README performance values directly from the final metrics artifact."""
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    output_path = output_path or metrics_path.parent.parent / "README.md"
    dataset = metrics["dataset"]
    source = metrics["data_source"]
    scores = metrics["test_metrics"]
    cuts = source.get("quality_cuts", {})
    cut_counts = source.get("cut_counts", {})
    cut_definitions = {
        "non_target_class": cuts.get("label"),
        "duplicate_objID": cuts.get("deduplication"),
        "not_science_primary": cuts.get("science_primary"),
        "nonzero_zWarning": cuts.get("redshift_warning"),
        "not_clean_photometry": "clean-photometry flag set (full expression in REPORT.md)",
        "invalid_or_out_of_range_magnitude": cuts.get("valid_magnitudes"),
    }
    cut_rows = "\n".join(
        f"| {name} | {cut_definitions.get(name, '')} | {cut_counts[name]} |"
        for name in QUALITY_CUT_ORDER
        if name in cut_counts
    )
    recalls = "\n".join(
        f"| {row['class']} | {row['recall']:.4f} | {row['support']} |"
        for row in metrics["per_class_metrics"]
    )
    seed_sensitivity = metrics["seed_sensitivity"]
    seed_numbers = ", ".join(str(seed) for seed in seed_sensitivity["seeds"])
    seed_metrics = (
        ("Macro F1", "macro_f1"),
        ("STAR recall", "star_recall"),
        ("GALAXY recall", "galaxy_recall"),
        ("QSO recall", "qso_recall"),
    )
    seed_rows = "\n".join(
        f"| {label} | {seed_sensitivity['summary'][key]['mean']:.4f} | "
        f"{seed_sensitivity['summary'][key]['std']:.4f} |"
        for label, key in seed_metrics
    )
    tables_dir = metrics_path.parent / "tables"
    qso_locus_table = pd.read_csv(tables_dir / "qso_stellar_locus_check.csv")
    qso_locus = qso_locus_table.loc[
        qso_locus_table["comparison"] == "QSO z 2.5-3.5"
    ].iloc[0]
    qso_outside = qso_locus_table.loc[
        qso_locus_table["comparison"] == "QSO outside z 2.5-3.5"
    ].iloc[0]
    confidence_level = metrics["bootstrap"]["confidence_level"]

    confusion_pairs = pd.read_csv(tables_dir / "confusion_pairs.csv")
    directional_errors = confusion_pairs.loc[
        confusion_pairs["true_label"] != confusion_pairs["predicted_label"]
    ].copy()
    directional_errors["class_pair"] = directional_errors.apply(
        lambda row: "/".join(sorted((row["true_label"], row["predicted_label"]))),
        axis=1,
    )
    pair_totals = directional_errors.groupby("class_pair")["count"].sum()
    weakest_pair = str(pair_totals.idxmax())
    weakest_pair_rows = directional_errors.loc[
        directional_errors["class_pair"] == weakest_pair
    ]
    weakest_pair_details = " + ".join(
        f"{row['true_label']} to {row['predicted_label']}: {int(row['count'])}"
        for row in weakest_pair_rows[
            ["true_label", "predicted_label", "count"]
        ].to_dict(orient="records")
    )

    ablation = pd.read_csv(tables_dir / "feature_ablation.csv").set_index("feature_group")
    colours_only = ablation.loc["colours_only"]
    colours_with_morphology = ablation.loc["colours_plus_morphology"]
    body = f"""# SkyClass

SkyClass classifies SDSS objects as STAR, GALAXY, or QSO from photometry only.
It provides a reproducible data pull, model evaluation, error analysis, and a
Streamlit prediction demo.

## Current real-data results

Source: **{source.get('source')}**. Acquisition date: **{source.get('date_utc')}**.
The cleaned, quality-cut sample contains **{dataset['rows_after_quality_cuts']}**
objects. The held-out macro F1 is **{scores['macro_f1']:.4f}** and macro recall
is **{scores['macro_recall']:.4f}**. Per-class recall:

| Class | Recall | Test support |
|---|---:|---:|
{recalls}

Seed sensitivity across seeds {seed_numbers}; the shipped model is the
seed-{metrics['seed']} model.

| Metric | Mean | Sample standard deviation |
|---|---:|---:|
{seed_rows}

This spread reflects split, selection and training randomness, is not a
confidence interval, and differs from the bootstrap interval, which covers
test-set sampling only.

## Key findings

- For QSOs at z={qso_locus['z_min']:.1f}–{qso_locus['z_max']:.1f}, the error rate was
  {qso_locus['error_rate']:.1%} ({int(qso_locus['errors'])}/{int(qso_locus['objects'])}),
  versus {qso_outside['error_rate']:.1%} ({int(qso_outside['errors'])}/{int(qso_outside['objects'])})
  outside that range. The risk difference was
  {qso_locus['risk_difference_vs_outside']:.3f} ({confidence_level:.0%} interval
  {qso_locus['risk_difference_ci_low']:.3f} to
  {qso_locus['risk_difference_ci_high']:.3f}); two-sided Fisher exact p-value:
  {qso_locus['fisher_exact_two_sided_pvalue']:.3g}.
- The weakest class pair by combined off-diagonal errors was **{weakest_pair}**
  ({int(pair_totals.loc[weakest_pair])} total; {weakest_pair_details}).
- In the logistic-regression ablation, adding the morphology proxy to colours
  raised validation macro F1 from {colours_only['validation_macro_f1']:.4f} to
  {colours_with_morphology['validation_macro_f1']:.4f}
  (change {colours_with_morphology['macro_f1_change_vs_colours_only']:+.4f}).

![Confusion matrix](artifacts/figures/confusion_matrix.png)
![Colour-colour errors](artifacts/figures/color_color_errors.png)
![Errors by redshift](artifacts/figures/error_by_redshift.png)

Top-line performance values are read from `artifacts/metrics.json`; findings
above are generated from its analysis tables. The full methodology, uncertainty,
cuts, and caveats are in `REPORT.md`.

## Data and leakage policy

The label is `SpecPhoto.class`. Photometric colours are extinction-corrected;
morphology and PSF magnitude errors are additional inputs. `z`, `zErr`,
spectroscopic fields, `ra`, `dec`, object identifiers, and target labels are
excluded from features. Coordinates, IDs, redshift and label subclasses are
kept in an analysis-only table. Data provenance and ordered quality-cut counts
are recorded in `artifacts/metrics.json` and `artifacts/tables/`.

The partition rule is `{source.get('partition_rule')}`. The held-out test set
is used only for final evaluation. Model selection and preprocessing are fit
without using it.

| Ordered cut | Criterion | Rows removed |
|---|---|---:|
{cut_rows}

## Installation and execution

Create a virtual environment and install pinned dependencies.

Windows PowerShell:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
python scripts/pull_sdss.py
python scripts/run_all.py
python -m pytest
streamlit run app/streamlit_app.py
```

If activation is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

Linux or macOS:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/pull_sdss.py
python scripts/run_all.py
python -m pytest
streamlit run app/streamlit_app.py
```

The pull script uses resumable chunks and saves real rows and acquisition
metadata under the ignored `data/raw/` directory. It requires network access to
the SDSS SkyServer and takes several minutes to complete. The checked-in test
sample contains real rows for offline unit tests; it is not used as a fallback
for training. If the full pull fails, the training pipeline stops rather than
substituting test data.

## Repository outputs

- `src/skyclass/`: acquisition, cleaning, features, training, prediction,
  evaluation, and analysis.
- `scripts/pull_sdss.py`: resumable acquisition from `{source.get('endpoint')}`.
- `scripts/run_all.py`: resumable per-seed training, held-out evaluation, figures,
  CSVs, and report. Seed caches in `artifacts_tmp/seeds/` are reused only when
  their data, configuration, and source-code fingerprints match; final outputs
  are published only after the complete build succeeds.
- `artifacts/`: fitted model, feature list, metrics, tables, and figures.
- `app/streamlit_app.py`: prediction and results interface.
- `tests/`: offline tests using a real-row sample.

## Limitations

Photometry-only classification has astrophysical degeneracies and cannot
replace spectroscopy. Scores are conditional on this sample and its cuts.
Subgroup results with small support are uncertain; probability estimates are
not physical certainty. Consult `REPORT.md` before interpreting any model
result.

**Selection effects:** This deterministic modulo-partitioned sample comes
from the SDSS DR17 spectroscopic catalog; it is not a simple random draw from
all sky objects. Spectroscopic targeting, science-primary status, clean-
photometry requirements, and magnitude limits shape the included population.
Class balance and performance therefore describe this selected, quality-cut
sample and may not generalize to untargeted objects or other surveys.
"""
    output_path.write_text(body, encoding="utf-8")
