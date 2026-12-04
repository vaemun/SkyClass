"""Shared, reproducible project configuration."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
CLASS_ORDER = ("STAR", "GALAXY", "QSO")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SAMPLE_DATA_PATH = RAW_DIR / "sample_sdss_dr17.csv"
ACQUIRED_DATA_PATH = RAW_DIR / "sdss_dr17.csv"
ACQUISITION_METADATA_PATH = RAW_DIR / "sdss_dr17_metadata.json"

ARTIFACTS_DIR = ROOT / "artifacts"
TABLES_DIR = ARTIFACTS_DIR / "tables"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
MODEL_PATH = ARTIFACTS_DIR / "skyclass_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
FEATURE_LIST_PATH = ARTIFACTS_DIR / "feature_list.json"

SDSS_ENDPOINT = "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch"
UPLOAD_MAX_ROWS = 2000

PHOTOMETRY_COLUMNS = (
    "psfMag_u",
    "psfMag_g",
    "psfMag_r",
    "psfMag_i",
    "psfMag_z",
    "psfMagErr_u",
    "psfMagErr_g",
    "psfMagErr_r",
    "psfMagErr_i",
    "psfMagErr_z",
    "modelMag_r",
)
MAGNITUDE_COLUMNS = PHOTOMETRY_COLUMNS[:5]
ERROR_COLUMNS = PHOTOMETRY_COLUMNS[5:10]
ANALYSIS_COLUMNS = ("objID", "ra", "dec", "z")
FORBIDDEN_FEATURE_COLUMNS = (
    "objID",
    "ra",
    "dec",
    "z",
    "zErr",
    "class",
    "specClass",
    "subclass",
    "zWarning",
)
