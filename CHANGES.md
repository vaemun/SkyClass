# Project rebuild and audit notes

- Replaced the previous Gemini, LangChain, ChromaDB, dotenv, and retrieval
  runtime with a standalone photometry-classification workflow.
- Removed the legacy root Streamlit app, SQLite chat database module, vector
  helpers, and their runtime assumptions.
- Added a deterministic offline sample because the SkyServer endpoint did not
  return a usable response during the acquisition check. The checked-in sample
  is explicitly synthetic and must not be described as acquired SDSS data.
- Added optional DR17 SkyServer acquisition using deterministic object-ID
  modulo partitions rather than `TOP N` sampling. Real raw data and acquisition
  metadata are cached only after a successful, schema-valid response.
- Applied label normalization, SDSS clean/mode quality cuts when present,
  object-ID deduplication, and basic magnitude-range validation. Magnitude
  errors outside the positive domain become missing values for pipeline
  imputation.
- Kept the label `SpecObj.class` separate from the model feature matrix.
  Redshift, coordinates, object IDs, spectroscopic measurements, and spectral
  subclasses are not model inputs. Redshift and positions are retained only in
  a separate keyed analysis table.
- Added stratified data partitions, majority and logistic baselines, tuned
  random-forest and histogram-gradient-boosting candidates, class weights,
  sigmoid calibration, held-out metrics, class-stratified bootstrap intervals,
  reliability analysis, and error-focused tables and figures.
- Added a Streamlit demo that loads the saved artifact, accepts numeric
  photometry, validates and caps CSV uploads, and does not retrain.
- `README.md` contains no hand-entered performance or sample-size values.
  `REPORT.md` is generated from `metrics.json` and saved result tables.
