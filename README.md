# SkyClass

SkyClass classifies SDSS objects as STAR, GALAXY, or QSO from photometry only.
It provides a reproducible data pull, model evaluation, error analysis, and a
Streamlit prediction demo.

## Current real-data results

Source: **SDSS DR17 SkyServer SpecPhoto**. Acquisition date: **2026-12-06T07:37:13.580763+00:00**.
The cleaned, quality-cut sample contains **104972**
objects. The held-out macro F1 is **0.9293** and macro recall
is **0.9272**. Per-class recall:

| Class | Recall | Test support |
|---|---:|---:|
| STAR | 0.9101 | 3638 |
| GALAXY | 0.9802 | 8750 |
| QSO | 0.8913 | 3358 |

Seed sensitivity across seeds 42, 43, 44, 45, 46; the shipped model is the
seed-42 model.

| Metric | Mean | Sample standard deviation |
|---|---:|---:|
| Macro F1 | 0.9295 | 0.0015 |
| STAR recall | 0.9123 | 0.0032 |
| GALAXY recall | 0.9772 | 0.0020 |
| QSO recall | 0.8962 | 0.0044 |

This spread reflects split, selection and training randomness, is not a
confidence interval, and differs from the bootstrap interval, which covers
test-set sampling only.

## Key findings

- For QSOs at z=2.5–3.5, the error rate was
  31.2% (145/464),
  versus 7.6% (220/2894)
  outside that range. The risk difference was
  0.236 (95% interval
  0.195 to
  0.281); two-sided Fisher exact p-value:
  4.03e-40.
- The weakest class pair by combined off-diagonal errors was **QSO/STAR**
  (430 total; STAR to QSO: 226 + QSO to STAR: 204).
- In the logistic-regression ablation, adding the morphology proxy to colours
  raised validation macro F1 from 0.7067 to
  0.8510
  (change +0.1443).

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

The partition rule is `specObjID modulo 251; partition order shuffled with seed 42`. The held-out test set
is used only for final evaluation. Model selection and preprocessing are fit
without using it.

| Ordered cut | Criterion | Rows removed |
|---|---|---:|
| non_target_class | SpecPhoto.class in STAR, GALAXY, QSO | 0 |
| duplicate_objID | unique objID | 0 |
| not_science_primary | sciencePrimary == 1 | 0 |
| nonzero_zWarning | zWarning == 0 | 11580 |
| not_clean_photometry | clean-photometry flag set (full expression in REPORT.md) | 16442 |
| invalid_or_out_of_range_magnitude | all PSF and model magnitudes are finite, not -9999, and between 10 and 25 | 13998 |

## Installation and execution

Create a virtual environment and install pinned dependencies.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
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
- `scripts/pull_sdss.py`: resumable acquisition from `https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch`.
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
