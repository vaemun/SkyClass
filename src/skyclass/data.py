"""SDSS DR17 input acquisition, offline sample generation, and data cleaning."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from skyclass.config import (
    ACQUIRED_DATA_PATH,
    ACQUISITION_METADATA_PATH,
    ANALYSIS_COLUMNS,
    CLASS_ORDER,
    MAGNITUDE_COLUMNS,
    PHOTOMETRY_COLUMNS,
    RAW_DIR,
    SAMPLE_DATA_PATH,
    SDSS_ENDPOINT,
    SEED,
)

LABEL_COLUMN = "class"
REQUIRED_COLUMNS = (*ANALYSIS_COLUMNS, LABEL_COLUMN, *PHOTOMETRY_COLUMNS)
QUALITY_COLUMNS = ("clean", "mode")
ACQUISITION_COLUMNS = (
    "objID",
    "ra",
    "dec",
    "z",
    "class",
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
    "clean",
    "mode",
)


def _sample_frame(rows: int = 300, seed: int = SEED) -> pd.DataFrame:
    """Create a deterministic, explicitly synthetic photometry-only demo sample."""
    rng = np.random.default_rng(seed)
    class_names = np.array(["STAR", "GALAXY", "QSO"])
    labels = rng.choice(class_names, size=rows, p=[0.54, 0.34, 0.12])

    color_means = {
        "STAR": np.array([1.05, 0.42, 0.14, 0.06]),
        "GALAXY": np.array([1.58, 0.79, 0.43, 0.28]),
        "QSO": np.array([0.34, 0.12, 0.07, 0.03]),
    }
    color_scales = {
        "STAR": np.array([0.35, 0.22, 0.12, 0.12]),
        "GALAXY": np.array([0.42, 0.29, 0.22, 0.20]),
        "QSO": np.array([0.45, 0.24, 0.18, 0.16]),
    }
    r_magnitude = rng.uniform(15.0, 21.4, size=rows)
    r_magnitude += np.select(
        [labels == "STAR", labels == "GALAXY", labels == "QSO"],
        [0.0, 0.6, 1.0],
        default=0.0,
    )
    color_values = np.vstack(
        [
            rng.normal(color_means[label], color_scales[label])
            for label in labels
        ]
    )
    g_r = color_values[:, 1]
    r_i = color_values[:, 2]
    i_z = color_values[:, 3]
    u_g = color_values[:, 0]
    g_magnitude = r_magnitude + g_r
    u_magnitude = g_magnitude + u_g
    i_magnitude = r_magnitude - r_i
    z_magnitude = i_magnitude - i_z
    magnitude_matrix = np.column_stack(
        [u_magnitude, g_magnitude, r_magnitude, i_magnitude, z_magnitude]
    )

    # Fainter sources receive larger, but still plausible, photometric errors.
    error_base = 0.006 + 0.004 * np.maximum(r_magnitude - 17.0, 0.0) ** 1.45
    errors = np.column_stack(
        [error_base * rng.uniform(0.75, 1.7, size=rows) for _ in range(5)]
    )
    morphology_offset = np.select(
        [labels == "STAR", labels == "GALAXY", labels == "QSO"],
        [0.006, 0.72, 0.04],
        default=0.0,
    )
    morphology = np.maximum(0.0, rng.normal(morphology_offset, 0.06, size=rows))
    model_r = r_magnitude - morphology

    frame = pd.DataFrame(
        {
            "objID": np.arange(900000000000000000, 900000000000000000 + rows, dtype=np.int64),
            "ra": rng.uniform(0.0, 360.0, size=rows),
            "dec": rng.uniform(-20.0, 75.0, size=rows),
            "z": np.select(
                [labels == "STAR", labels == "GALAXY", labels == "QSO"],
                [
                    rng.uniform(0.0, 0.003, size=rows),
                    rng.uniform(0.01, 0.45, size=rows),
                    rng.uniform(0.4, 3.5, size=rows),
                ],
            ),
            "class": labels,
            "psfMag_u": magnitude_matrix[:, 0],
            "psfMag_g": magnitude_matrix[:, 1],
            "psfMag_r": magnitude_matrix[:, 2],
            "psfMag_i": magnitude_matrix[:, 3],
            "psfMag_z": magnitude_matrix[:, 4],
            "psfMagErr_u": errors[:, 0],
            "psfMagErr_g": errors[:, 1],
            "psfMagErr_r": errors[:, 2],
            "psfMagErr_i": errors[:, 3],
            "psfMagErr_z": errors[:, 4],
            "modelMag_r": model_r,
            "clean": 1,
            "mode": 1,
        }
    )
    return frame.loc[:, ACQUISITION_COLUMNS]


def ensure_offline_sample(path: Path = SAMPLE_DATA_PATH) -> Path:
    """Write the reproducible synthetic sample when it is absent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        _sample_frame().to_csv(path, index=False, float_format="%.8f")
    return path


def _query_for_partition(partition: int, partitions: int) -> str:
    """Build one deterministic modulo partition query; no row-count sampling."""
    selected = ", ".join(f"p.[{name}]" for name in ACQUISITION_COLUMNS if name != "class")
    return (
        f"SELECT {selected}, s.[class] "
        "FROM SpecObj AS s "
        "JOIN PhotoObjAll AS p ON s.bestObjID = p.objID "
        "WHERE s.[class] IN ('STAR', 'GALAXY', 'QSO') "
        "AND s.zWarning = 0 AND p.clean = 1 AND p.mode = 1 "
        f"AND p.objID % {partitions} = {partition} "
        "ORDER BY p.objID"
    )


def _parse_csv_response(content: str) -> pd.DataFrame:
    from io import StringIO

    text = content.lstrip("\ufeff")
    if not text.strip() or "<html" in text[:500].lower():
        raise ValueError("SkyServer returned an empty or non-CSV response")
    frame = pd.read_csv(StringIO(text), skipinitialspace=True)
    frame.columns = [str(column).strip().replace("[", "").replace("]", "") for column in frame.columns]
    return frame


def verify_endpoint(timeout: int = 12) -> dict[str, Any]:
    """Perform a lightweight modulo query and describe the observed endpoint result."""
    query = _query_for_partition(0, 10007)
    try:
        response = requests.get(
            SDSS_ENDPOINT,
            params={"cmd": query, "format": "csv"},
            timeout=timeout,
        )
        response.raise_for_status()
        frame = _parse_csv_response(response.text)
        return {
            "available": True,
            "http_status": response.status_code,
            "message": "SkyServer returned a parseable DR17 CSV response.",
            "probe_rows": int(len(frame)),
        }
    except Exception as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        return {
            "available": False,
            "http_status": status,
            "message": f"{type(exc).__name__}: {exc}",
            "probe_rows": 0,
        }


def acquire_sdss(
    *,
    max_rows: int = 5000,
    max_chunks: int = 24,
    partitions: int = 10007,
    timeout: int = 30,
    endpoint_status: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Acquire real DR17 rows using deterministic objID modulo chunks.

    A stable SHA-256 ordering trims any overshoot without depending on API row
    order. The raw cache and its metadata are written only after nonempty,
    schema-valid data has been received successfully.
    """
    chunks: list[pd.DataFrame] = []
    requests_made = 0
    for partition in range(max_chunks):
        response = requests.get(
            SDSS_ENDPOINT,
            params={
                "cmd": _query_for_partition(partition, partitions),
                "format": "csv",
            },
            timeout=timeout,
        )
        response.raise_for_status()
        batch = _parse_csv_response(response.text)
        if not batch.empty:
            chunks.append(batch)
        requests_made += 1
        if sum(len(chunk) for chunk in chunks) >= max_rows:
            break
        time.sleep(0.1)

    if not chunks:
        raise RuntimeError("SkyServer returned no eligible rows in the requested partitions")
    acquired = pd.concat(chunks, ignore_index=True)
    missing = sorted(set(REQUIRED_COLUMNS) - set(acquired.columns))
    if missing:
        raise ValueError(f"SkyServer response is missing required columns: {missing}")
    acquired = acquired.loc[:, list(ACQUISITION_COLUMNS)].drop_duplicates("objID")
    if len(acquired) > max_rows:
        hashes = acquired["objID"].astype(str).map(
            lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest()
        )
        acquired = acquired.assign(_sample_hash=hashes).sort_values("_sample_hash").head(max_rows)
        acquired = acquired.drop(columns="_sample_hash")

    metadata = {
        "source": "SDSS DR17 SkyServer",
        "endpoint": SDSS_ENDPOINT,
        "acquisition_success": True,
        "chunks_requested": requests_made,
        "partition_count": partitions,
        "partition_rule": "objID modulo partition_count",
        "rows_returned_before_cleaning": int(len(acquired)),
        "endpoint_probe": endpoint_status,
    }
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    acquired.to_csv(ACQUIRED_DATA_PATH, index=False, float_format="%.8f")
    ACQUISITION_METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    return acquired, metadata


def load_and_clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply label, SDSS quality, duplicate, and basic photometry checks."""
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Input data is missing required columns: {missing}")
    cleaned = frame.copy()
    cleaned["class"] = cleaned["class"].astype(str).str.strip().str.upper()
    cleaned = cleaned.loc[cleaned["class"].isin(CLASS_ORDER)].copy()

    if "clean" in cleaned:
        cleaned = cleaned.loc[pd.to_numeric(cleaned["clean"], errors="coerce") == 1]
    if "mode" in cleaned:
        cleaned = cleaned.loc[pd.to_numeric(cleaned["mode"], errors="coerce") == 1]

    numeric_columns = [*ANALYSIS_COLUMNS, *PHOTOMETRY_COLUMNS]
    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    cleaned = cleaned.dropna(subset=["objID", "ra", "dec"])
    cleaned = cleaned.drop_duplicates(subset="objID", keep="first")

    # Invalid magnitude values are treated as missing so the sklearn imputer
    # handles them inside the fitted pipeline; grossly invalid rows are removed.
    magnitude_values = cleaned.loc[:, MAGNITUDE_COLUMNS]
    valid_range = magnitude_values.apply(lambda col: col.between(-5, 40) | col.isna()).all(axis=1)
    cleaned = cleaned.loc[valid_range].copy()
    for column in PHOTOMETRY_COLUMNS:
        cleaned[column] = cleaned[column].replace([np.inf, -np.inf], np.nan)
    cleaned.loc[:, list(PHOTOMETRY_COLUMNS[5:10])] = cleaned.loc[
        :, list(PHOTOMETRY_COLUMNS[5:10])
    ].where(cleaned.loc[:, list(PHOTOMETRY_COLUMNS[5:10])] > 0)
    return cleaned.reset_index(drop=True)


def load_source(
    *,
    acquire: bool = False,
    prefer_cached_acquisition: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load cached real rows, attempt acquisition, or use the checked-in sample."""
    if prefer_cached_acquisition and ACQUIRED_DATA_PATH.exists():
        frame = pd.read_csv(ACQUIRED_DATA_PATH)
        metadata = (
            json.loads(ACQUISITION_METADATA_PATH.read_text(encoding="utf-8"))
            if ACQUISITION_METADATA_PATH.exists()
            else {"source": "SDSS DR17 SkyServer cached acquisition"}
        )
        return load_and_clean(frame), metadata

    if acquire:
        probe = verify_endpoint()
        if probe["available"]:
            try:
                frame, metadata = acquire_sdss(endpoint_status=probe)
                return load_and_clean(frame), metadata
            except Exception as exc:
                acquisition_note = f"{type(exc).__name__}: {exc}"
        else:
            acquisition_note = probe["message"]
        sample_path = ensure_offline_sample()
        return load_and_clean(pd.read_csv(sample_path)), {
            "source": "synthetic offline demonstration sample",
            "acquisition_success": False,
            "endpoint_probe": probe,
            "acquisition_note": acquisition_note,
            "limitation": "No real SDSS rows were acquired; results describe only synthetic demo data.",
        }

    sample_path = ensure_offline_sample()
    return load_and_clean(pd.read_csv(sample_path)), {
        "source": "synthetic offline demonstration sample",
        "acquisition_success": False,
        "endpoint_probe": None,
        "limitation": "Live acquisition was not requested; results describe only synthetic demo data.",
    }
