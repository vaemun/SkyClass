# SkyClass

SkyClass is a reproducible educational classifier for labeling SDSS objects as
STAR, GALAXY, or QSO from photometry only. It also produces uncertainty
estimates and error-analysis artifacts, with a Streamlit demo.

## Data integrity

The checked-in dataset and evaluation are synthetic, offline demonstration
data. They are not real SDSS observations, and their metrics must not be
interpreted as performance on the SDSS catalog. Live acquisition is opt-in and
uses the SDSS SkyServer SQL endpoint in deterministic `objID` modulo
partitions. Raw and acquisition-metadata caches are written only after a
successful real response; endpoint status and source limitations are recorded
with each run.

The target is the spectroscopic `SpecObj.class` value. The model uses
photometric color differences, an r-band PSF-minus-model magnitude proxy, and
photometric magnitude errors. Redshift, coordinates, object identifiers,
spectroscopic measurements, spectral subclasses, and other metadata never
enter the feature matrix. Redshift and sky position are kept in a separate,
identifier-keyed analysis table.

## Run locally

Install the exact dependency versions from `requirements.txt`, then run:

```powershell
python -m pip install -r requirements.txt
python scripts/run_all.py
```

On a clean clone, the default run uses the checked-in offline sample and
deterministic seeds. If a valid real-data cache already exists, it is reused.
To attempt live SDSS acquisition first and automatically fall back to the
checked-in sample if unavailable:

```powershell
python scripts/run_all.py --acquire
```

Run the tests and launch the app:

```powershell
python -m pytest
streamlit run app/streamlit_app.py
```

The Streamlit app loads the saved model without retraining. It provides
single-object numeric inputs, a validated photometry-only CSV upload, model
performance, error analysis, and project limitations.

## Project outputs

The complete pipeline writes the fitted model and metadata, feature list,
metrics, CSV analysis tables, and labeled figures under `artifacts/`. It
generates `REPORT.md` from `metrics.json` and the saved CSV results. Re-run the
pipeline to regenerate these outputs from the configured data source.

The SDSS acquisition utility can also be used from `skyclass.data`. Its status
and data provenance are preserved in generated artifacts; no acquisition is
claimed unless the service returned valid rows.

## Current offline-demo results

These values describe the checked-in synthetic sample only and are not SDSS
generalization results:

- Synthetic rows: 300
- Held-out test rows: 45
- Test accuracy: 0.9777777777777777
- Test balanced accuracy: 0.9333333333333332
- Test macro F1: 0.9561602418745275
- Test weighted F1: 0.9767699672461576
- STAR precision / recall / F1: 0.96 / 1.0 / 0.9795918367346939
- GALAXY precision / recall / F1: 1.0 / 1.0 / 1.0
- QSO precision / recall / F1: 1.0 / 0.8 / 0.8888888888888888

The no-SDSS-acquisition limitation is stated in `metrics.json`, `REPORT.md`,
and `artifacts/tables/data_source.csv`.

## License

This project is distributed under the MIT License. See `LICENSE`.
