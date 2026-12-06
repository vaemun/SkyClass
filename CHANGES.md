# Change log and audit notes

## Repository audit

- The previous main branch contained the Study Notes RAG application and its
  SQLite, Gemini, LangChain, and ChromaDB dependencies. It was archived on
  `archive/study-notes-rag` before those files were removed from the active
  project.
- `_old/` did not contain `raw_sdss_dr17.csv` or any earlier raw data
  artifacts. No earlier dataset was used.
- The previous report, model, figures, and metrics were derived from synthetic
  rows. They were replaced by artifacts regenerated from live SDSS DR17
  `SpecPhoto` rows.

## Data acquisition and schema decisions

- The live SQL endpoint was probed with `SELECT TOP 10 objID FROM PhotoObj`
  using CSV output. A `SpecPhoto` schema query then verified the fields used
  for labels, quality cuts, photometry, errors, extinction, target flags, and
  analysis metadata.
- In the verified `SpecPhoto` view, there is no field named `primTarget`.
  The view provides `sciencePrimary` and survey-specific target flag fields;
  those were recorded as metadata, not features.
- `specObjID % 512` was rejected after live results showed that this modulus
  returned a degenerate residue for the identifiers. The pull instead uses
  shuffled residues of `specObjID modulo 251`, ordered by the fixed seed, and
  saves each response as a resumable chunk.
- The acquisition query returns raw partition rows and evaluates the standard
  SDSS clean-photometry flag set. Label, primary-spectrum, redshift-warning,
  clean-photometry, duplicate, and magnitude-range cuts are applied and
  counted locally in a documented order.
- Magnitudes are required to be finite and between the configured broad
  photometric limits, with sentinel values excluded. Extinction-corrected PSF
  colours are used. The morphology proxy subtracts the extinction-corrected
  model r magnitude from the extinction-corrected PSF r magnitude.
- The raw pull, chunk responses, and acquisition metadata remain local and are
  ignored by Git. A small sample of real pulled rows is kept for offline tests
  and the app example; the full pipeline does not fall back to that sample.

## Model, analysis, and application

- Features are derived only from PSF photometry, extinction values, PSF
  magnitude errors, and the r-band PSF/model morphology difference. Redshift,
  spectroscopic fields, coordinates, object IDs, and target labels are
  excluded from model inputs and retained separately for analysis.
- The pipeline uses stratified train/validation/test partitions, validation
  model selection, class-weighting and resampling comparisons, probability
  calibration, held-out metrics, and class-stratified bootstrap intervals.
- Error analysis includes class-pair confusions, magnitude and redshift
  subgroups, QSO stellar-locus checks, colour planes, morphology, photometric
  error, sky regions, confidence-based abstention, permutation importance,
  feature ablation, learning curves, label-review candidates, imbalance
  strategies, and explicit limitations.
- The Streamlit application loads the saved model, uses real photometry
  examples, validates batch input, and reports source provenance and quality
  cuts without retraining.
- Synthetic data generation and all synthetic-derived evaluation outputs were
  removed from the active pipeline. No synthetic results are used as fallback
  metrics.
