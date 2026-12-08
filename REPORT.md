# SkyClass real-data evaluation

## Provenance and sampling

Source: **SDSS DR17 SkyServer SpecPhoto**. Acquisition date: **2026-12-06T07:37:13.580763+00:00**.
The pull used this deterministic random-like partitioning rule: `specObjID modulo 251; partition order shuffled with seed 42`.
This is a new modulo-partitioned pull, not an earlier possibly non-random pull.
The analysis contains **104972** objects after cuts,
with natural class balance GALAXY: 58333, QSO: 22389, STAR: 24250. The test/train/validation partitions
contain test: 15746 (15.0%), train: 73480 (70.0%), validation: 15746 (15.0%). Seed: **42**.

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
| non_target_class | SpecPhoto.class in STAR, GALAXY, QSO | 0 |
| duplicate_objID | unique objID | 0 |
| not_science_primary | sciencePrimary == 1 | 0 |
| nonzero_zWarning | zWarning == 0 | 11580 |
| not_clean_photometry | (flags & dbo.fPhotoFlags('BINNED1')) != 0 AND (flags & dbo.fPhotoFlags('SATURATED')) = 0 AND (flags & dbo.fPhotoFlags('EDGE')) = 0 AND (flags & dbo.fPhotoFlags('BLENDED')) = 0 AND (flags & dbo.fPhotoFlags('NODEBLEND')) = 0 AND (flags & dbo.fPhotoFlags('BRIGHT')) = 0 AND (flags & dbo.fPhotoFlags('DEBLEND_TOO_MANY_PEAKS')) = 0 AND (flags & dbo.fPhotoFlags('PEAKCENTER')) = 0 | 16442 |
| invalid_or_out_of_range_magnitude | all PSF and model magnitudes are finite, not -9999, and between 10 and 25 | 13998 |

## Selection effects and scope

Labels come from SDSS spectroscopy. SDSS spectroscopic targets are selected
in part using colour-based criteria. The `zWarning = 0` and clean-photometry
cuts together removed **28022** of **146992**
pulled rows (**19.1%**); all quality
cuts removed **42020** rows
(**28.6%**). Results therefore apply
to well-measured, spectroscopically targeted objects and may not transfer to
arbitrary photometric objects.

## Model selection and held-out evaluation

Models were selected by validation macro F1; the held-out test partition was
evaluated after model selection. Selected model: **hist_gradient_boosting**.
Calibration: sigmoid, stratified three-fold cross-validation on train+validation.

### Model selection note

The selection rule was fixed in advance as the highest validation macro F1, before any test score was computed; the class-weighted variant was selected with validation macro F1 0.9260. The unweighted variant scored 0.9250 on validation and 0.9310 versus 0.9293 on test, so the two are within noise. The test set was not used to choose between them.

Macro F1 is the primary aggregate score. Held-out macro F1 is
**0.9293** with macro recall **0.9272**;
per-class recall is shown below. Accuracy is included for context, not as the
sole criterion. Any score above the high-accuracy leakage review threshold is
checked against the saved feature list and leakage audit.

| Model | Validation macro F1 | Test macro F1 | Test accuracy |
|---|---:|---:|---:|
| hist_gradient_boosting | 0.9260 | 0.9293 | 0.9451 |
| hist_gradient_boosting_unweighted | 0.9250 | 0.9310 | 0.9464 |
| random_forest | 0.9218 | 0.9265 | 0.9423 |
| random_forest_unweighted | 0.9212 | 0.9271 | 0.9430 |
| random_forest_oversampled | 0.9202 | 0.9280 | 0.9436 |
| logistic_baseline | 0.7067 | 0.7068 | 0.7233 |
| majority_baseline | 0.2381 | 0.2381 | 0.5557 |

| Class | Precision | Recall | F1 | Test support |
|---|---:|---:|---:|---:|
| STAR | 0.9332 | 0.9101 | 0.9215 | 3638 |
| GALAXY | 0.9704 | 0.9802 | 0.9753 | 8750 |
| QSO | 0.8910 | 0.8913 | 0.8912 | 3358 |

### Bootstrap uncertainty and calibration

Intervals are class-stratified percentile bootstrap intervals from
**1000** resamples, with seed
**42**.

| Metric | Estimate | 95% interval |
|---|---:|---:|
| accuracy | 0.9451 | 0.9418–0.9485 |
| balanced_accuracy | 0.9272 | 0.9227–0.9321 |
| expected_calibration_error | 0.0123 | 0.0093–0.0156 |
| galaxy_f1 | 0.9753 | 0.9731–0.9773 |
| galaxy_pr_auc | 0.9936 | 0.9924–0.9947 |
| galaxy_precision | 0.9704 | 0.9670–0.9736 |
| galaxy_recall | 0.9802 | 0.9774–0.9829 |
| galaxy_roc_auc | 0.9932 | 0.9921–0.9943 |
| log_loss | 0.1628 | 0.1547–0.1711 |
| macro_f1 | 0.9293 | 0.9250–0.9339 |
| macro_precision | 0.9315 | 0.9270–0.9360 |
| macro_recall | 0.9272 | 0.9227–0.9321 |
| multiclass_brier_score | 0.0846 | 0.0802–0.0887 |
| qso_f1 | 0.8912 | 0.8840–0.8991 |
| qso_pr_auc | 0.9538 | 0.9487–0.9590 |
| qso_precision | 0.8910 | 0.8818–0.9008 |
| qso_recall | 0.8913 | 0.8809–0.9029 |
| qso_roc_auc | 0.9840 | 0.9816–0.9861 |
| star_f1 | 0.9215 | 0.9154–0.9277 |
| star_pr_auc | 0.9767 | 0.9736–0.9796 |
| star_precision | 0.9332 | 0.9256–0.9408 |
| star_recall | 0.9101 | 0.9008–0.9197 |
| star_roc_auc | 0.9905 | 0.9889–0.9919 |
| weighted_f1 | 0.9449 | 0.9416–0.9484 |

These class-stratified bootstrap intervals resample the fixed seed-42
test predictions. They quantify test-sample resampling uncertainty conditional
on that split and trained model; they do not measure split/training-seed
variation or selection effects.

Seed sensitivity across seeds **42, 43, 44, 45, 46** repeats splitting, model
selection, training, calibration, and test evaluation. The entries below are
the mean and sample standard deviation across those runs; this spread is not
a confidence interval and does not establish performance on untargeted objects.

| Metric | Mean across seeds | Sample standard deviation |
|---|---:|---:|
| Macro F1 | 0.9295 | 0.0015 |
| STAR recall | 0.9123 | 0.0032 |
| GALAXY recall | 0.9772 | 0.0020 |
| QSO recall | 0.8962 | 0.0044 |

Expected calibration error: **0.0123**.
One-vs-rest ROC-AUC and PR-AUC are included per class in `metrics.json` and the
CSV comparison and bootstrap tables.

## Error analysis

Held-out errors: **865** of
**15746** (rate **0.0549**).
The QSO error rate at z=2.5–3.5 was
**31.2%** (145/464);
outside that interval it was **7.6%**
(220/2894). The risk difference
was **0.236**
(95% Newcombe-Wilson interval
**0.195** to
**0.281**); two-sided Fisher exact
p-value: **4.03e-40**.

| QSO subgroup | Objects | Errors | Error rate |
|---|---:|---:|---:|
| QSO z 2.5-3.5 | 464 | 145 | 0.3125 |
| QSO outside z 2.5-3.5 | 2894 | 220 | 0.0760 |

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
The following seed-42 validation ablation compares colour
features without and with `psf_minus_model_r`:

| Metric | Colours only | Colours plus morphology | Change |
|---|---:|---:|---:|
| Validation macro F1 | 0.7067 | 0.8510 | +0.1443 |
| STAR recall | 0.6833 | 0.8362 | +0.1528 |
| GALAXY recall | 0.6904 | 0.9104 | +0.2200 |
| QSO recall | 0.8472 | 0.8419 | -0.0054 |

In particular, the STAR and QSO recall changes show how this morphology proxy
shifts errors between those classes. This linear ablation shows a large
dependence of macro F1 on `psf_minus_model_r` (validation macro F1 from
0.7067 to 0.8510,
a change of +0.1443), and the selected
model's permutation importance for `psf_minus_model_r` is
0.3668 mean validation macro F1 decrease, which points
the same way; the exact size of the dependence for the selected model was not
measured by an ablation. QSO recall moves only from
0.8472 to 0.8419
(-0.0054) and barely changes with it. This is a
validation-set diagnostic, not a causal estimate. The SDSS `type` column is not
used as a feature.

![bootstrap_intervals.png](artifacts/figures/bootstrap_intervals.png)
![class_distribution.png](artifacts/figures/class_distribution.png)
![color_color_errors.png](artifacts/figures/color_color_errors.png)
![confidence_abstention.png](artifacts/figures/confidence_abstention.png)
![confidence_by_error.png](artifacts/figures/confidence_by_error.png)
![confusion_matrix.png](artifacts/figures/confusion_matrix.png)
![confusion_pairs.png](artifacts/figures/confusion_pairs.png)
![error_by_color.png](artifacts/figures/error_by_color.png)
![error_by_morphology.png](artifacts/figures/error_by_morphology.png)
![error_by_photometric_error.png](artifacts/figures/error_by_photometric_error.png)
![error_by_r_magnitude.png](artifacts/figures/error_by_r_magnitude.png)
![error_by_redshift.png](artifacts/figures/error_by_redshift.png)
![errors_by_sky_region.png](artifacts/figures/errors_by_sky_region.png)
![feature_ablation.png](artifacts/figures/feature_ablation.png)
![feature_importance.png](artifacts/figures/feature_importance.png)
![imbalance_strategy.png](artifacts/figures/imbalance_strategy.png)
![learning_curve.png](artifacts/figures/learning_curve.png)
![model_limitations.png](artifacts/figures/model_limitations.png)
![most_confident_wrong.png](artifacts/figures/most_confident_wrong.png)
![per_class_performance.png](artifacts/figures/per_class_performance.png)
![sdss_magnitude_by_class.png](artifacts/figures/sdss_magnitude_by_class.png)
![sdss_sky_coverage.png](artifacts/figures/sdss_sky_coverage.png)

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
