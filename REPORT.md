# SkyClass evaluation report

## Scope and data limitations

No live SDSS rows were acquired. This report describes a synthetic offline demonstration sample only; its scores do not estimate performance on real SDSS data. Acquisition status: ReadTimeout: HTTPSConnectionPool(host='skyserver.sdss.org', port=443): Read timed out. (read timeout=12).

The target is the spectroscopic `SpecObj.class` label. The model receives only
photometric colors, the `psfMag_r - modelMag_r` morphology proxy, and magnitude
errors. Redshift and sky coordinates are retained only in a separate
analysis-metadata table. Identifiers, redshift, spectroscopic measurements, and
spectral subclasses are excluded from model features.

The post-quality-cut sample contains **300**
objects (GALAXY: 105, QSO: 31, STAR: 164). Stratified partitions contain test: 45 (15.0%), train: 210 (70.0%), validation: 45 (15.0%). The
deterministic seed is **42**.

## Model selection and test performance

The selected model was **logistic_baseline**, selected by validation
macro F1 and refit on training plus validation data. The final model uses
sigmoid, stratified three-fold cross-validation on train+validation. The held-out test set was not used for model selection.

| Model | Validation macro F1 | Test macro F1 | Test accuracy |
|---|---:|---:|---:|
| logistic_baseline | 0.919 | 0.956 | 0.978 |
| random_forest | 0.876 | 0.903 | 0.956 |
| hist_gradient_boosting | 0.838 | 0.956 | 0.978 |
| majority_baseline | 0.238 | 0.232 | 0.533 |

Selected model held-out metrics: accuracy **0.978**,
balanced accuracy **0.933**, macro precision
**0.987**, macro recall **0.933**,
macro F1 **0.956**, weighted F1 **0.977**,
log loss **0.230**, and multiclass Brier score
**0.098**.

### Per-class held-out results

| Class | Precision | Recall | F1 | Support (objects) |
|---|---:|---:|---:|---:|
| STAR | 0.960 | 1.000 | 0.980 | 24 |
| GALAXY | 1.000 | 1.000 | 1.000 | 16 |
| QSO | 1.000 | 0.800 | 0.889 | 5 |

### Class-stratified bootstrap uncertainty

Intervals are percentile intervals from **1000**
class-stratified test resamples, using seed **42**.

| Metric | Estimate | 95% interval |
|---|---:|---:|
| accuracy | 0.978 | 0.933–1.000 |
| balanced_accuracy | 0.933 | 0.800–1.000 |
| log_loss | 0.230 | 0.158–0.335 |
| macro_f1 | 0.956 | 0.838–1.000 |
| macro_precision | 0.987 | 0.963–1.000 |
| macro_recall | 0.933 | 0.800–1.000 |
| multiclass_brier_score | 0.098 | 0.047–0.172 |
| weighted_f1 | 0.977 | 0.921–1.000 |

## Error analysis

The held-out test error count is **1** out of
**45** objects (error rate
**0.022**). See the confusion matrices,
per-class metrics, reliability table, feature importance, prediction confidence,
and misclassified-object tables under `artifacts/`.

These are exploratory results on a small demo sample. Confidence intervals are
wide when the corresponding class has little support; calibration curves and
feature importance are descriptive, not evidence of physical causality. No
generalization claim to the SDSS catalog is supported by synthetic data.
