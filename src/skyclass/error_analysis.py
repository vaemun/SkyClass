"""Reproducible, analysis-only diagnostics for held-out SDSS predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from skyclass.config import (
    ANALYSIS_COLUMNS,
    CLASS_ORDER,
    ERROR_COLUMNS,
    FIGURES_DIR as FIG_DIR,
    SEED,
    TABLES_DIR,
)
from skyclass.features import FEATURE_NAMES, compute_features
from skyclass.train import COLOR_FEATURES, DataSplits


def _save_table(name: str, table: pd.DataFrame) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES_DIR / name, index=False)


def _wilson(errors: int, total: int, z_score: float = 1.959963984540054) -> tuple[float, float]:
    if total == 0:
        return np.nan, np.nan
    rate = errors / total
    denominator = 1 + z_score**2 / total
    center = (rate + z_score**2 / (2 * total)) / denominator
    half = z_score * np.sqrt(
        rate * (1 - rate) / total + z_score**2 / (4 * total**2)
    ) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def _bin_error(frame: pd.DataFrame, column: str, bins: int = 10) -> pd.DataFrame:
    values = pd.to_numeric(frame[column], errors="coerce")
    valid = frame.loc[values.notna()].copy()
    if valid.empty:
        return pd.DataFrame(
            columns=["bin", "bin_midpoint", "objects", "errors", "error_rate", "ci_low", "ci_high"]
        )
    valid[column] = values.loc[valid.index]
    valid["bin"] = pd.qcut(valid[column], q=min(bins, valid[column].nunique()), duplicates="drop")
    rows = []
    for interval, group in valid.groupby("bin", observed=True):
        errors = int(group["is_error"].sum())
        total = len(group)
        low, high = _wilson(errors, total)
        rows.append(
            {
                "bin": str(interval),
                "bin_midpoint": float(group[column].median()),
                "objects": total,
                "errors": errors,
                "error_rate": errors / total,
                "ci_low": low,
                "ci_high": high,
            }
        )
    return pd.DataFrame(rows)


def save_analysis_metadata(
    frame: pd.DataFrame,
    splits: DataSplits,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Write keyed analysis-only quantities and explicit split membership."""
    split_rows = []
    for name, ids in (
        ("train", splits.ids_train),
        ("validation", splits.ids_validation),
        ("test", splits.ids_test),
    ):
        split_rows.extend({"objID": value, "split": name} for value in ids)
    assignments = pd.DataFrame(split_rows)
    keep = [column for column in (*ANALYSIS_COLUMNS, "class", "subClass", "zWarning") if column in frame]
    metadata = frame.loc[:, keep].merge(
        assignments, on="objID", how="left", validate="one_to_one"
    )
    if metadata["split"].isna().any():
        raise AssertionError("Every cleaned row must have exactly one split")
    output_path = output_path or TABLES_DIR / "analysis_metadata.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(output_path, index=False)
    return metadata


def save_data_profiles(frame: pd.DataFrame) -> dict[str, str]:
    """Save class-wise magnitude distributions and sky-coverage diagnostics."""
    profile = frame.copy()
    profile["dered_psfMag_r"] = profile["psfMag_r"] - profile["extinction_r"]
    mag_rows = []
    edges = np.linspace(
        float(profile["dered_psfMag_r"].min()),
        float(profile["dered_psfMag_r"].max()),
        31,
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    for label in CLASS_ORDER:
        values = profile.loc[profile["class"] == label, "dered_psfMag_r"]
        counts, _ = np.histogram(values, bins=edges)
        for index, count in enumerate(counts):
            mag_rows.append(
                {
                    "class": label,
                    "r_mag_bin_low": edges[index],
                    "r_mag_bin_high": edges[index + 1],
                    "objects": int(count),
                }
            )
        ax.hist(values, bins=edges, histtype="step", linewidth=1.8, label=label)
    ax.set_xlabel("Extinction-corrected PSF r magnitude (mag)")
    ax.set_ylabel("Objects (count)")
    ax.set_title("SDSS sample magnitude distributions by class")
    ax.legend(title="SpecPhoto.class")
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "sdss_magnitude_by_class.png", dpi=160)
    plt.close(fig)
    _save_table("sdss_magnitude_distribution.csv", pd.DataFrame(mag_rows))

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for label in CLASS_ORDER:
        subset = profile.loc[profile["class"] == label]
        ax.scatter(subset["ra"], subset["dec"], s=2, alpha=0.35, label=label)
    ax.set_xlim(0, 360)
    ax.set_ylim(-90, 90)
    ax.set_xlabel("Right ascension (degrees; diagnostic only)")
    ax.set_ylabel("Declination (degrees; diagnostic only)")
    ax.set_title("Sky coverage of the modulo-partitioned SDSS sample")
    ax.legend(markerscale=4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "sdss_sky_coverage.png", dpi=160)
    plt.close(fig)
    sky = profile.groupby("class", observed=True).agg(
        objects=("objID", "size"),
        ra_min=("ra", "min"),
        ra_max=("ra", "max"),
        dec_min=("dec", "min"),
        dec_max=("dec", "max"),
    ).reset_index()
    _save_table("sdss_sky_coverage.csv", sky)
    return {
        "magnitude_figure": "sdss_magnitude_by_class.png",
        "magnitude_table": "sdss_magnitude_distribution.csv",
        "sky_figure": "sdss_sky_coverage.png",
        "sky_table": "sdss_sky_coverage.csv",
    }

def confusion_pairs(predictions: pd.DataFrame) -> pd.DataFrame:
    """Report directed class-pair counts, true-class error rates and examples."""
    rows = []
    for true_label in CLASS_ORDER:
        actual = predictions.loc[predictions["true_label"] == true_label]
        for predicted_label in CLASS_ORDER:
            pair = actual.loc[actual["predicted_label"] == predicted_label]
            rows.append(
                {
                    "true_label": true_label,
                    "predicted_label": predicted_label,
                    "count": int(len(pair)),
                    "true_class_objects": int(len(actual)),
                    "rate_within_true_class": float(len(pair) / len(actual)) if len(actual) else np.nan,
                    "example_objIDs": ";".join(map(str, pair["objID"].head(5))),
                }
            )
    table = pd.DataFrame(rows)
    _save_table("confusion_pairs.csv", table)
    matrix = table.pivot(index="true_label", columns="predicted_label", values="count").reindex(
        index=CLASS_ORDER, columns=CLASS_ORDER
    )
    fig, ax = plt.subplots(figsize=(7, 5))
    image = ax.imshow(matrix.to_numpy(), cmap="Oranges")
    ax.set_xticks(range(len(CLASS_ORDER)), CLASS_ORDER)
    ax.set_yticks(range(len(CLASS_ORDER)), CLASS_ORDER)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True spectroscopic class")
    ax.set_title("Held-out class-pair confusions (object count)")
    for row in range(len(CLASS_ORDER)):
        for col in range(len(CLASS_ORDER)):
            ax.text(col, row, str(int(matrix.iloc[row, col])), ha="center", va="center")
    fig.colorbar(image, ax=ax, label="Objects")
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "confusion_pairs.png", dpi=160)
    plt.close(fig)
    return table


def _test_analysis_frame(
    frame: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    features = compute_features(frame)
    enriched = pd.concat([frame.reset_index(drop=True), features.reset_index(drop=True)], axis=1)
    columns = [
        "objID",
        "ra",
        "dec",
        "z",
        "zErr",
        "subClass",
        "zWarning",
        "psfMag_r",
        "extinction_r",
        *ERROR_COLUMNS,
        *FEATURE_NAMES,
    ]
    columns = [column for column in columns if column in enriched]
    return predictions.merge(
        enriched.loc[:, columns],
        on="objID",
        how="left",
        validate="one_to_one",
    )


def _plot_binned_error(table: pd.DataFrame, x_label: str, title: str, path: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if not table.empty:
        ax.plot(table["bin_midpoint"], table["error_rate"], marker="o")
        ax.fill_between(table["bin_midpoint"], table["ci_low"], table["ci_high"], alpha=0.2)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Misclassification rate (unitless)")
    ax.set_ylim(0, 1)
    ax.set_title(title)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / path, dpi=160)
    plt.close(fig)


def analyze_redshift_errors(data: pd.DataFrame) -> pd.DataFrame:
    """Check QSO/galaxy redshift errors and the z=2.5–3.5 QSO locus."""
    relevant = data.loc[
        data["true_label"].isin(["GALAXY", "QSO"]) & data["z"].notna()
    ].copy()
    edges = [-np.inf, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.5, np.inf]
    labels = ["<0", "0–0.5", "0.5–1", "1–1.5", "1.5–2", "2–2.5", "2.5–3.5", ">3.5"]
    relevant["redshift_bin"] = pd.cut(relevant["z"], bins=edges, labels=labels, right=False)
    relevant["is_error"] = relevant["true_label"] != relevant["predicted_label"]
    rows = []
    for (class_name, bin_name), group in relevant.groupby(
        ["true_label", "redshift_bin"], observed=True
    ):
        errors = int(group["is_error"].sum())
        low, high = _wilson(errors, len(group))
        rows.append(
            {
                "true_class": class_name,
                "redshift_bin": str(bin_name),
                "objects": int(len(group)),
                "errors": errors,
                "error_rate": errors / len(group),
                "ci_low": low,
                "ci_high": high,
            }
        )
    table = pd.DataFrame(rows)
    _save_table("error_by_redshift.csv", table)
    qso = relevant.loc[relevant["true_label"] == "QSO"]
    locus = qso.loc[qso["z"].between(2.5, 3.5, inclusive="both")]
    outside = qso.loc[~qso.index.isin(locus.index)]
    locus_errors = int((locus["true_label"] != locus["predicted_label"]).sum())
    outside_errors = int((outside["true_label"] != outside["predicted_label"]).sum())
    low, high = _wilson(locus_errors, len(locus))
    outside_low, outside_high = _wilson(outside_errors, len(outside))
    locus_rate = locus_errors / len(locus) if len(locus) else np.nan
    outside_rate = outside_errors / len(outside) if len(outside) else np.nan
    if len(locus) and len(outside):
        risk_difference = locus_rate - outside_rate
        risk_difference_low = risk_difference - np.sqrt(
            (locus_rate - low) ** 2 + (outside_high - outside_rate) ** 2
        )
        risk_difference_high = risk_difference + np.sqrt(
            (high - locus_rate) ** 2 + (outside_rate - outside_low) ** 2
        )
        fisher_pvalue = float(
            fisher_exact(
                [
                    [locus_errors, len(locus) - locus_errors],
                    [outside_errors, len(outside) - outside_errors],
                ],
                alternative="two-sided",
            ).pvalue
        )
    else:
        risk_difference = risk_difference_low = risk_difference_high = fisher_pvalue = np.nan
    locus_summary = pd.DataFrame(
        [
            {
                "comparison": "QSO z 2.5-3.5",
                "z_min": 2.5,
                "z_max": 3.5,
                "objects": len(locus),
                "errors": locus_errors,
                "error_rate": locus_rate,
                "ci_low": low,
                "ci_high": high,
                "risk_difference_vs_outside": risk_difference,
                "risk_difference_ci_low": risk_difference_low,
                "risk_difference_ci_high": risk_difference_high,
                "fisher_exact_two_sided_pvalue": fisher_pvalue,
            },
            {
                "comparison": "QSO outside z 2.5-3.5",
                "z_min": np.nan,
                "z_max": np.nan,
                "objects": len(outside),
                "errors": outside_errors,
                "error_rate": outside_rate,
                "ci_low": outside_low,
                "ci_high": outside_high,
                "risk_difference_vs_outside": risk_difference,
                "risk_difference_ci_low": risk_difference_low,
                "risk_difference_ci_high": risk_difference_high,
                "fisher_exact_two_sided_pvalue": fisher_pvalue,
            },
        ]
    )
    _save_table("qso_stellar_locus_check.csv", locus_summary)
    fig, ax = plt.subplots(figsize=(9, 5))
    for label in ("GALAXY", "QSO"):
        subset = table.loc[table["true_class"] == label]
        ax.plot(subset["redshift_bin"], subset["error_rate"], marker="o", label=label)
    ax.axvspan(5.5, 6.5, color="orange", alpha=0.15, label="QSO locus interval")
    ax.set_xlabel("Spectroscopic redshift bin (analysis only)")
    ax.set_ylabel("Misclassification rate (unitless)")
    ax.set_ylim(0, 1)
    ax.set_title("Held-out errors vs redshift; QSO locus tested at z=2.5–3.5")
    ax.legend()
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "error_by_redshift.png", dpi=160)
    plt.close(fig)
    return table


def run_error_analyses(
    frame: pd.DataFrame,
    splits: DataSplits,
    trained: dict[str, Any],
    predictions: pd.DataFrame,
) -> dict[str, Any]:
    """Generate the requested error-analysis tables and labeled figures."""
    data = _test_analysis_frame(frame, predictions)
    data["is_error"] = data["true_label"] != data["predicted_label"]

    pairs = confusion_pairs(predictions)
    r_table = _bin_error(data.assign(dered_r=data["psfMag_r"] - data["extinction_r"]), "dered_r")
    _save_table("error_by_r_magnitude.csv", r_table)
    _plot_binned_error(
        r_table,
        "Extinction-corrected PSF r magnitude (mag)",
        "Held-out error rate vs r magnitude",
        "error_by_r_magnitude.png",
    )

    redshift = analyze_redshift_errors(data)

    color_rows = []
    for color in ("u_g", "g_r", "r_i", "i_z", "u_r", "g_i"):
        table = _bin_error(data, color)
        table.insert(0, "color_index", color)
        color_rows.append(table)
    color_table = pd.concat(color_rows, ignore_index=True)
    _save_table("error_by_color.csv", color_table)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, color in zip(axes.flat, ("u_g", "g_r", "r_i", "i_z", "u_r", "g_i")):
        subset = color_table.loc[color_table["color_index"] == color]
        ax.plot(subset["bin_midpoint"], subset["error_rate"], marker="o")
        ax.fill_between(subset["bin_midpoint"], subset["ci_low"], subset["ci_high"], alpha=0.2)
        ax.set_title(color.replace("_", "−"))
        ax.set_xlabel("Extinction-corrected colour (mag)")
        ax.set_ylabel("Error rate")
        ax.set_ylim(0, 1)
    fig.suptitle("Held-out errors vs extinction-corrected colour indices")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "error_by_color.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (x_name, y_name) in zip(axes, (("u_g", "g_r"), ("g_r", "r_i"))):
        for wrong, group in data.groupby("is_error"):
            ax.scatter(
                group[x_name],
                group[y_name],
                s=7,
                alpha=0.45,
                label="Misclassified" if wrong else "Correct",
                color="crimson" if wrong else "steelblue",
            )
        ax.set_xlabel(f"{x_name} (mag)")
        ax.set_ylabel(f"{y_name} (mag)")
        ax.legend()
    fig.suptitle("Colour-colour planes; held-out errors highlighted")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "color_color_errors.png", dpi=160)
    plt.close(fig)
    _save_table(
        "color_color_points.csv",
        data.loc[:, ["objID", "true_label", "predicted_label", "is_error", "u_g", "g_r", "r_i"]],
    )

    morph = _bin_error(data, "psf_minus_model_r")
    morph.insert(0, "analysis_feature", "psf_minus_model_r")
    phot_error = data.loc[:, list(ERROR_COLUMNS)].max(axis=1)
    data["max_photometric_error"] = phot_error
    error_bins = _bin_error(data, "max_photometric_error")
    error_bins.insert(0, "analysis_feature", "maximum PSF magnitude error")
    _save_table(
        "error_by_morphology_and_photometric_error.csv",
        pd.concat([morph, error_bins], ignore_index=True),
    )
    _plot_binned_error(
        morph,
        "PSF r − model r (mag; morphology proxy)",
        "Held-out error rate vs morphology proxy",
        "error_by_morphology.png",
    )
    _plot_binned_error(
        error_bins,
        "Maximum PSF magnitude error (mag)",
        "Held-out error rate vs photometric error",
        "error_by_photometric_error.png",
    )

    data["ra_bin"] = pd.cut(data["ra"], bins=np.linspace(0, 360, 13), include_lowest=True)
    data["dec_bin"] = pd.cut(data["dec"], bins=np.linspace(-90, 90, 13), include_lowest=True)
    sky = data.groupby(["ra_bin", "dec_bin"], observed=True).agg(
        objects=("objID", "size"), errors=("is_error", "sum")
    ).reset_index()
    sky["error_rate"] = sky["errors"] / sky["objects"]
    sky["ra_midpoint"] = sky["ra_bin"].map(lambda value: value.mid)
    sky["dec_midpoint"] = sky["dec_bin"].map(lambda value: value.mid)
    _save_table("errors_by_sky_region.csv", sky)
    pivot = sky.pivot(index="dec_midpoint", columns="ra_midpoint", values="error_rate")
    fig, ax = plt.subplots(figsize=(10, 5))
    image = ax.imshow(
        pivot.to_numpy(),
        origin="lower",
        aspect="auto",
        extent=[0, 360, -90, 90],
        vmin=0,
        vmax=1,
        cmap="magma",
    )
    ax.set_xlabel("Right ascension (degrees; analysis only)")
    ax.set_ylabel("Declination (degrees; analysis only)")
    ax.set_title("Held-out error rate by sky region")
    fig.colorbar(image, ax=ax, label="Misclassification rate")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "errors_by_sky_region.png", dpi=160)
    plt.close(fig)

    thresholds = np.linspace(0, 1, 21)
    abstain_rows = []
    for threshold in thresholds:
        retained = data.loc[data["confidence"] >= threshold]
        abstain_rows.append(
            {
                "confidence_threshold": threshold,
                "coverage": len(retained) / len(data),
                "objects_retained": len(retained),
                "accuracy": float((retained["true_label"] == retained["predicted_label"]).mean())
                if len(retained)
                else np.nan,
                "macro_f1": float(
                    f1_score(
                        retained["true_label"],
                        retained["predicted_label"],
                        labels=CLASS_ORDER,
                        average="macro",
                        zero_division=0,
                    )
                )
                if len(retained)
                else np.nan,
            }
        )
    abstain = pd.DataFrame(abstain_rows)
    _save_table("confidence_abstention.csv", abstain)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for error, group in data.groupby("is_error"):
        axes[0].hist(
            group["confidence"],
            bins=np.linspace(0, 1, 21),
            alpha=0.6,
            label="Wrong" if error else "Correct",
        )
    axes[0].set_xlabel("Maximum predicted probability")
    axes[0].set_ylabel("Test objects (count)")
    axes[0].set_title("Confidence: correct vs wrong")
    axes[0].legend()
    axes[1].plot(abstain["coverage"], abstain["accuracy"], marker="o", label="Accuracy")
    axes[1].plot(abstain["coverage"], abstain["macro_f1"], marker="o", label="Macro F1")
    axes[1].set_xlabel("Coverage retained after abstention")
    axes[1].set_ylabel("Score (unitless)")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Coverage vs retained-set performance")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confidence_abstention.png", dpi=160)
    plt.close(fig)

    development_x = splits.X_train
    development_y = splits.y_train
    validation_x = splits.X_validation
    feature_groups = {
        "colours_only": list(COLOR_FEATURES),
        "colours_plus_morphology": [*COLOR_FEATURES, "psf_minus_model_r"],
        "colours_morphology_and_errors": [
            *COLOR_FEATURES,
            "psf_minus_model_r",
            "magerr_u",
            "magerr_g",
            "magerr_r",
            "magerr_i",
            "magerr_z",
            "r_mag",
        ],
    }
    ablation_rows = []
    for name, columns in feature_groups.items():
        estimator = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=SEED,
                solver="lbfgs",
            ),
        )
        estimator.fit(development_x[columns], development_y)
        prediction = estimator.predict(validation_x[columns])
        score = f1_score(
            splits.y_validation,
            prediction,
            labels=CLASS_ORDER,
            average="macro",
            zero_division=0,
        )
        recalls = recall_score(
            splits.y_validation,
            prediction,
            labels=CLASS_ORDER,
            average=None,
            zero_division=0,
        )
        ablation_rows.append(
            {
                "feature_group": name,
                "features": ";".join(columns),
                "validation_macro_f1": float(score),
                **{
                    f"{label.lower()}_recall": float(value)
                    for label, value in zip(CLASS_ORDER, recalls)
                },
            }
        )
    ablation = pd.DataFrame(ablation_rows)
    baseline_score = float(ablation.iloc[0]["validation_macro_f1"])
    ablation["macro_f1_change_vs_colours_only"] = (
        ablation["validation_macro_f1"] - baseline_score
    )
    _save_table("feature_ablation.csv", ablation)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(ablation["feature_group"], ablation["validation_macro_f1"])
    ax.set_ylabel("Validation macro F1 (unitless)")
    ax.set_ylim(0, 1)
    ax.set_title("Feature-group ablation (logistic regression)")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_ablation.png", dpi=160)
    plt.close(fig)

    learning_rows = []
    learning_order = np.random.default_rng(SEED).permutation(len(development_y))
    for fraction in (0.1, 0.25, 0.5, 0.75, 1.0):
        count = max(3, int(len(development_y) * fraction))
        count = min(count, len(development_y))
        selected_rows = learning_order[:count]
        subset_x = development_x.iloc[selected_rows]
        subset_y = development_y.iloc[selected_rows]
        learner = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=SEED,
                solver="lbfgs",
            ),
        )
        learner.fit(subset_x, subset_y)
        score = f1_score(
            splits.y_validation,
            learner.predict(validation_x),
            labels=CLASS_ORDER,
            average="macro",
            zero_division=0,
        )
        learning_rows.append(
            {
                "training_rows": count,
                "training_fraction": count / len(development_y),
                "validation_macro_f1": float(score),
            }
        )
    learning = pd.DataFrame(learning_rows).drop_duplicates("training_rows")
    _save_table("learning_curve.csv", learning)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(learning["training_rows"], learning["validation_macro_f1"], marker="o")
    ax.set_xlabel("Training rows (objects)")
    ax.set_ylabel("Validation macro F1 (unitless)")
    ax.set_ylim(0, 1)
    ax.set_title("Learning curve; validation set held fixed")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "learning_curve.png", dpi=160)
    plt.close(fig)

    wrong = data.loc[data["is_error"]].sort_values("confidence", ascending=False).head(20).copy()
    wrong["label_review_note"] = np.where(
        wrong["zWarning"].ne(0),
        "nonzero zWarning; inspect spectroscopic quality",
        "zWarning is zero; label still requires external spectroscopic review",
    )
    _save_table(
        "most_confident_wrong.csv",
        wrong.loc[
            :,
            [
                column
                for column in (
                    "objID",
                    "true_label",
                    "predicted_label",
                    "confidence",
                    "z",
                    "subClass",
                    "zWarning",
                    "label_review_note",
                )
                if column in wrong
            ],
        ],
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    if not wrong.empty:
        ax.barh(
            wrong["objID"].astype(str),
            wrong["confidence"],
            color="crimson",
        )
    ax.set_xlabel("Predicted class probability (unitless)")
    ax.set_ylabel("Object ID (analysis only)")
    ax.set_title("Up to 20 most-confident held-out errors")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "most_confident_wrong.png", dpi=160)
    plt.close(fig)

    comparisons = pd.read_csv(TABLES_DIR / "model_comparison.csv")
    imbalance_columns = [
        "model",
        *[f"{label.lower()}_recall" for label in CLASS_ORDER],
        "macro_f1",
        "accuracy",
    ]
    imbalance = comparisons.loc[
        :, [column for column in imbalance_columns if column in comparisons]
    ].copy()
    imbalance["strategy"] = imbalance["model"].map(
        lambda value: (
            "resampling"
            if "oversampled" in value
            else "no class weighting"
            if "unweighted" in value or value == "majority_baseline"
            else "class weighting"
        )
    )
    _save_table("imbalance_strategy.csv", imbalance)
    fig, ax = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(imbalance))
    width = 0.24
    for offset, label in enumerate(CLASS_ORDER):
        column = f"{label.lower()}_recall"
        if column in imbalance:
            ax.bar(positions + (offset - 1) * width, imbalance[column], width, label=label)
    ax.set_xticks(positions, imbalance["model"], rotation=25, ha="right")
    ax.set_ylabel("Held-out per-class recall (unitless)")
    ax.set_ylim(0, 1)
    ax.set_title("Class imbalance strategy comparison")
    ax.legend(title="Class")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "imbalance_strategy.png", dpi=160)
    plt.close(fig)

    limitations = pd.DataFrame(
        [
            ("photometry_only", "Photometric degeneracies can make STAR/GALAXY/QSO ambiguous."),
            ("spectroscopic_reference", "SpecPhoto.class is a spectroscopic label and may contain label uncertainty."),
            ("selected_sample", "SciencePrimary, clean-flag and magnitude cuts limit catalog coverage."),
            ("probabilities", "Calibrated probabilities are empirical confidence estimates, not physical certainty."),
            ("generalization", "Results apply only to the sampled DR17 population and stated cuts."),
        ],
        columns=["limitation", "description"],
    )
    _save_table("model_limitations.csv", limitations)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.axis("off")
    ax.table(
        cellText=limitations[["limitation", "description"]].values,
        colLabels=["Limitation", "What it means"],
        loc="center",
        cellLoc="left",
        colWidths=[0.25, 0.75],
    )
    ax.set_title("What the photometry-only model cannot do")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_limitations.png", dpi=160)
    plt.close(fig)

    return {
        "confused_pairs": int((predictions["true_label"] != predictions["predicted_label"]).sum()),
        "redshift_locus_check": pd.read_csv(TABLES_DIR / "qso_stellar_locus_check.csv").to_dict(orient="records"),
        "feature_ablation": pd.read_csv(TABLES_DIR / "feature_ablation.csv").to_dict(
            orient="records"
        ),
        "most_confident_errors": int(len(wrong)),
        "diagnostics": [
            "confusion_pairs",
            "error_by_r_magnitude",
            "error_by_redshift_and_qso_locus",
            "error_by_colour_and_colour_colour",
            "error_by_morphology_and_photometric_error",
            "error_by_sky_region",
            "confidence_and_abstention",
            "permutation_importance_and_ablation",
            "learning_curve",
            "most_confident_wrong_labels",
            "class_imbalance_strategies",
            "model_limitations",
        ],
    }
