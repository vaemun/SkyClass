"""Streamlit interface for the saved SkyClass classifier."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skyclass.config import (  # noqa: E402
    ARTIFACTS_DIR,
    CLASS_ORDER,
    FIGURES_DIR,
    METRICS_PATH,
    PHOTOMETRY_COLUMNS,
    TABLES_DIR,
    UPLOAD_MAX_ROWS,
)
from skyclass.predict import (  # noqa: E402
    load_model,
    predict_frame,
    predict_observation,
    validate_photometry_input,
)

st.set_page_config(page_title="SkyClass", page_icon="🔭", layout="wide")


@st.cache_resource
def get_model() -> dict:
    return load_model()


def _show_saved_figure(name: str, caption: str) -> None:
    path = FIGURES_DIR / name
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info("Run the reproducible pipeline to create this figure.")


def _show_table(name: str, label: str) -> None:
    path = TABLES_DIR / name
    if path.exists():
        st.subheader(label)
        st.dataframe(pd.read_csv(path), use_container_width=True, hide_index=True)


def predict_tab(model_bundle: dict) -> None:
    st.subheader("Classify one object or a photometry-only CSV")
    st.write(
        "Enter SDSS-style PSF magnitudes, their uncertainties, and the r-band "
        "model magnitude. Identifiers, coordinates, redshift, and spectroscopy "
        "are not accepted as model inputs."
    )
    if st.button("Load example star photometry"):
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
        for name, value in example.items():
            st.session_state[f"input_{name}"] = value
        st.rerun()

    defaults = {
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
    labels = {
        "psfMag_u": "PSF u magnitude",
        "psfMag_g": "PSF g magnitude",
        "psfMag_r": "PSF r magnitude",
        "psfMag_i": "PSF i magnitude",
        "psfMag_z": "PSF z magnitude",
        "psfMagErr_u": "u magnitude error",
        "psfMagErr_g": "g magnitude error",
        "psfMagErr_r": "r magnitude error",
        "psfMagErr_i": "i magnitude error",
        "psfMagErr_z": "z magnitude error",
        "modelMag_r": "Model r magnitude",
    }
    with st.form("single_prediction"):
        columns = st.columns(3)
        observation = {}
        for index, name in enumerate(PHOTOMETRY_COLUMNS):
            with columns[index % len(columns)]:
                observation[name] = st.number_input(
                    labels[name],
                    value=float(defaults[name]),
                    format="%.6f",
                    key=f"input_{name}",
                )
        submitted = st.form_submit_button("Predict class")
    if submitted:
        try:
            result = predict_observation(model_bundle, observation)
            st.success(
                f"Predicted class: **{result['predicted_class']}** "
                f"(confidence {result['confidence']:.1%})"
            )
            st.bar_chart(
                pd.Series(
                    {
                        label: result[f"probability_{label}"]
                        for label in CLASS_ORDER
                    },
                    name="Probability",
                )
            )
            st.caption(
                "Probabilities are model confidence estimates, not calibrated "
                "physical certainty."
            )
        except (ValueError, KeyError) as exc:
            st.error(str(exc))

    st.markdown("---")
    st.subheader("Batch predictions")
    st.write(f"Upload a CSV with the required numeric photometry columns only (maximum {UPLOAD_MAX_ROWS:,} rows).")
    uploaded = st.file_uploader("Photometry CSV", type=["csv"], key="photometry_upload")
    if uploaded is not None:
        try:
            uploaded_frame = pd.read_csv(uploaded)
            validate_photometry_input(uploaded_frame, max_rows=UPLOAD_MAX_ROWS)
            results = predict_frame(model_bundle, uploaded_frame)
            st.dataframe(results, use_container_width=True, hide_index=True)
            st.download_button(
                "Download predictions",
                data=results.to_csv(index=False).encode("utf-8"),
                file_name="skyclass_predictions.csv",
                mime="text/csv",
            )
        except (ValueError, pd.errors.ParserError) as exc:
            st.error(f"Could not process this upload: {exc}")


def performance_tab() -> None:
    st.subheader("Saved model performance")
    if not METRICS_PATH.exists():
        st.info("Run `python scripts/run_all.py` to generate the model and evaluation artifacts.")
        return
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    test = metrics["test_metrics"]
    first, second, third = st.columns(3)
    first.metric("Accuracy", f"{test['accuracy']:.3f}")
    second.metric("Balanced accuracy", f"{test['balanced_accuracy']:.3f}")
    third.metric("Macro F1", f"{test['macro_f1']:.3f}")
    st.caption(
        f"Selected model: {metrics['selected_model']} · "
        f"held-out rows: {metrics['dataset']['split_rows']['test']} · "
        f"seed: {metrics['seed']}"
    )
    _show_table("model_comparison.csv", "Model comparison")
    _show_table("bootstrap_confidence_intervals.csv", "Bootstrap uncertainty")
    _show_table("per_class_metrics.csv", "Per-class metrics")
    left, right = st.columns(2)
    with left:
        _show_saved_figure("confusion_matrix.png", "Confusion matrices")
    with right:
        _show_saved_figure("reliability.png", "One-vs-rest reliability")
    _show_saved_figure("per_class_performance.png", "Per-class scores")
    _show_saved_figure("bootstrap_intervals.png", "Held-out metric intervals")


def error_analysis_tab() -> None:
    st.subheader("Where predictions fail")
    _show_saved_figure("confidence_by_error.png", "Confidence for correct and incorrect predictions")
    _show_saved_figure("error_by_redshift.png", "Redshift is analysis-only, not a feature")
    _show_saved_figure("feature_importance.png", "Validation-set permutation importance")
    _show_table("confusion_pairs.csv", "True and predicted class pairs")
    _show_table("misclassified_test.csv", "Misclassified held-out objects")
    _show_table("error_by_redshift.csv", "Errors grouped by analysis-only redshift")
    _show_table("feature_importance.csv", "Validation-set feature importance")
    _show_table("analysis_metadata.csv", "Separate analysis-only metadata")
    st.caption(
        "Redshift, coordinates, and object identifiers are preserved separately "
        "for analysis and never supplied to the classifier."
    )


def about_tab() -> None:
    st.subheader("About SkyClass")
    st.markdown(
        """
        SkyClass predicts the STAR, GALAXY, or QSO reference label from
        photometry only. It is an educational classification and error-analysis
        demo, not an astrophysical catalog-quality claim.

        The checked-in sample is synthetic and offline; it is not represented as
        acquired SDSS data. The acquisition utility queries SDSS DR17 SkyServer
        in deterministic `objID` modulo partitions and caches source data only
        after a successful response. To attempt acquisition and use the sample
        automatically if it fails, run `python scripts/run_all.py --acquire`.

        The model is loaded from the saved artifact and is never retrained by
        this app. Model results and their limitations are documented in
        `REPORT.md`.
        """
    )
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        st.json(
            {
                "data_source": metrics["data_source"],
                "model": metrics["selected_model"],
                "features": metrics["feature_list_file"],
                "forbidden_inputs": [
                    "redshift",
                    "coordinates",
                    "object identifiers",
                    "spectroscopic measurements",
                    "spectral subclass",
                ],
            }
        )


def main() -> None:
    st.title("🔭 SkyClass")
    st.caption("Photometry-only STAR / GALAXY / QSO classification and honest error analysis")
    try:
        model_bundle = get_model()
    except (FileNotFoundError, OSError, ValueError) as exc:
        st.error(str(exc))
        st.stop()

    predict, performance, errors, about = st.tabs(
        ["Predict", "Model performance", "Error analysis", "About"]
    )
    with predict:
        predict_tab(model_bundle)
    with performance:
        performance_tab()
    with errors:
        error_analysis_tab()
    with about:
        about_tab()


if __name__ == "__main__":
    main()
