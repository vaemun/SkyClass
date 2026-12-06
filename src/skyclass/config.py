"""Shared, reproducible project configuration."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
SEED_SENSITIVITY_SEEDS = tuple(range(SEED, SEED + 5))
CLASS_ORDER = ("STAR", "GALAXY", "QSO")
MAGNITUDE_MIN = 10.0
MAGNITUDE_MAX = 25.0
QUALITY_CUT_ORDER = (
    "non_target_class",
    "duplicate_objID",
    "not_science_primary",
    "nonzero_zWarning",
    "not_clean_photometry",
    "invalid_or_out_of_range_magnitude",
)

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SAMPLE_DATA_PATH = RAW_DIR / "sample_sdss_dr17.csv"
ACQUIRED_DATA_PATH = RAW_DIR / "raw_sdss_dr17.csv"
ACQUISITION_METADATA_PATH = RAW_DIR / "sdss_dr17_metadata.json"

ARTIFACTS_DIR = ROOT / "artifacts"
TABLES_DIR = ARTIFACTS_DIR / "tables"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
MODEL_PATH = ARTIFACTS_DIR / "skyclass_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
FEATURE_LIST_PATH = ARTIFACTS_DIR / "features.json"

SDSS_ENDPOINT = "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch"
UPLOAD_MAX_ROWS = 2000

PSF_MAG_COLUMNS = tuple(f"psfMag_{band}" for band in "ugriz")
MAGNITUDE_INPUT_COLUMNS = (*PSF_MAG_COLUMNS, "modelMag_r")
PSF_ERROR_COLUMNS = tuple(f"psfMagErr_{band}" for band in "ugriz")
MODEL_MAG_COLUMNS = tuple(f"modelMag_{band}" for band in "ugriz")
EXTINCTION_COLUMNS = tuple(f"extinction_{band}" for band in "ugriz")
PHOTOMETRY_COLUMNS = (
    *PSF_MAG_COLUMNS,
    *PSF_ERROR_COLUMNS,
    "modelMag_r",
    *EXTINCTION_COLUMNS,
)
MAGNITUDE_COLUMNS = (*PSF_MAG_COLUMNS, *MODEL_MAG_COLUMNS)
ERROR_COLUMNS = PSF_ERROR_COLUMNS
ANALYSIS_COLUMNS = ("specObjID", "objID", "ra", "dec", "z", "zErr")
SOURCE_COLUMNS = (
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
    "modelMag_u",
    "modelMag_g",
    "modelMag_r",
    "modelMag_i",
    "modelMag_z",
    "modelMagErr_u",
    "modelMagErr_g",
    "modelMagErr_r",
    "modelMagErr_i",
    "modelMagErr_z",
    "extinction_u",
    "extinction_g",
    "extinction_r",
    "extinction_i",
    "extinction_z",
)
FORBIDDEN_FEATURE_COLUMNS = (
    "objID",
    "specObjID",
    "ra",
    "dec",
    "z",
    "zErr",
    "specClass",
    "subClass",
    "class",
    "zWarning",
    "sciencePrimary",
    "clean_photometry",
)
