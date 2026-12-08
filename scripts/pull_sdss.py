"""Resumable, chunked acquisition of photometry and labels from SDSS DR17."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skyclass.config import (  # noqa: E402
    ACQUIRED_DATA_PATH,
    ACQUISITION_METADATA_PATH,
    RAW_DIR,
    SAMPLE_DATA_PATH,
    SDSS_ENDPOINT,
    SEED,
)
from skyclass.data import clean_photometry_frame  # noqa: E402

PARTITION_MODULUS = 251
TARGET_CLEAN_ROWS = 100_000
MAX_CHUNK_ROWS = 20_000
REQUEST_TIMEOUT_SECONDS = 120
MAX_ATTEMPTS = 5

MAG_BANDS = ("u", "g", "r", "i", "z")
TARGET_COLUMNS = (
    "specObjID",
    "objID",
    "ra",
    "dec",
    "z",
    "zErr",
    "class",
    "subClass",
    "zWarning",
    "sciencePrimary",
    "legacy_target1",
    "legacy_target2",
    "segue1_target1",
    "segue1_target2",
    "segue2_target1",
    "segue2_target2",
    "boss_target1",
    "ancillary_target1",
    "ancillary_target2",
    "mode",
    "type",
    "flags",
    *(f"psfMag_{band}" for band in MAG_BANDS),
    *(f"psfMagErr_{band}" for band in MAG_BANDS),
    *(f"modelMag_{band}" for band in MAG_BANDS),
    *(f"modelMagErr_{band}" for band in MAG_BANDS),
    *(f"extinction_{band}" for band in MAG_BANDS),
    "clean_photometry",
)

CLEAN_FLAG_EXPRESSION = (
    "(flags & dbo.fPhotoFlags('BINNED1')) != 0 "
    "AND (flags & dbo.fPhotoFlags('SATURATED')) = 0 "
    "AND (flags & dbo.fPhotoFlags('EDGE')) = 0 "
    "AND (flags & dbo.fPhotoFlags('BLENDED')) = 0 "
    "AND (flags & dbo.fPhotoFlags('NODEBLEND')) = 0 "
    "AND (flags & dbo.fPhotoFlags('BRIGHT')) = 0 "
    "AND (flags & dbo.fPhotoFlags('DEBLEND_TOO_MANY_PEAKS')) = 0 "
    "AND (flags & dbo.fPhotoFlags('PEAKCENTER')) = 0"
)

SCHEMA_REQUIRED = set(TARGET_COLUMNS) - {"clean_photometry"}


def parse_skyserver_csv(content: str) -> pd.DataFrame:
    """Parse SkyServer's CSV payload, whose first line is a table marker."""
    lines = content.lstrip("\ufeff").splitlines()
    if not lines or not lines[0].strip().startswith("#Table"):
        raise ValueError("SkyServer response did not contain its expected CSV table header")
    return pd.read_csv(StringIO("\n".join(lines[1:])), skipinitialspace=True)


def build_schema_query() -> str:
    return "SELECT TOP 1 * FROM SpecPhoto"


def build_partition_query(partition: int, modulus: int = PARTITION_MODULUS) -> str:
    selected = [column for column in TARGET_COLUMNS if column != "clean_photometry"]
    columns = ", ".join(f"[{column}]" for column in selected)
    columns += (
        f", CASE WHEN {CLEAN_FLAG_EXPRESSION} "
        "THEN 1 ELSE 0 END AS clean_photometry"
    )
    return (
        f"SELECT {columns} FROM SpecPhoto "
        f"WHERE specObjID % {modulus} = {partition}"
    )


def request_csv(
    query: str,
    *,
    session: requests.Session | None = None,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
    attempts: int = MAX_ATTEMPTS,
    sleep=time.sleep,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Request CSV with bounded exponential backoff and explicit failures."""
    client = session or requests.Session()
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            response = client.get(
                SDSS_ENDPOINT,
                params={"cmd": query, "format": "csv"},
                timeout=timeout,
            )
            response.raise_for_status()
            return parse_skyserver_csv(response.text), {
                "attempts": attempt + 1,
                "http_status": int(response.status_code),
            }
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt + 1 < attempts:
                sleep(2**attempt)
    raise RuntimeError(
        f"SkyServer request failed after {attempts} attempts: {last_error}"
    ) from last_error


def verify_schema(session: requests.Session | None = None) -> dict[str, Any]:
    """Check all used SpecPhoto fields against the live DR17 view."""
    frame, response_info = request_csv(build_schema_query(), session=session)
    columns = set(map(str, frame.columns))
    missing = sorted(SCHEMA_REQUIRED - columns)
    if missing:
        raise ValueError(f"SpecPhoto schema is missing required columns: {missing}")
    return {
        **response_info,
        "view": "SpecPhoto",
        "verified_columns": sorted(SCHEMA_REQUIRED),
        "unavailable_requested_column": "primTarget",
        "target_flag_columns_used": [
            "legacy_target1",
            "legacy_target2",
            "segue1_target1",
            "segue1_target2",
            "segue2_target1",
            "segue2_target2",
            "boss_target1",
            "ancillary_target1",
            "ancillary_target2",
        ],
        "note": (
            "SpecPhoto exposes sciencePrimary and survey-specific target flags, "
            "not a column named primTarget."
        ),
    }


def _chunk_path(partition: int) -> Path:
    return RAW_DIR / "chunks" / f"specphoto_mod{PARTITION_MODULUS}_part{partition:03d}.csv"


def _load_chunk(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = sorted(SCHEMA_REQUIRED - set(frame.columns))
    if missing:
        raise ValueError(f"Saved chunk {path.name} is missing columns: {missing}")
    return frame


def _write_metadata(metadata: dict[str, Any]) -> None:
    ACQUISITION_METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    ACQUISITION_METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _eligible_count(raw: pd.DataFrame) -> int:
    return len(clean_photometry_frame(raw)[0])


def pull(
    *,
    target_rows: int = TARGET_CLEAN_ROWS,
    partition_modulus: int = PARTITION_MODULUS,
    session: requests.Session | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download deterministic shuffled modulo partitions and resume from disk."""
    if partition_modulus != PARTITION_MODULUS:
        raise ValueError(f"Partition modulus is fixed at {PARTITION_MODULUS} for chunk naming")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    chunk_dir = RAW_DIR / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    schema = verify_schema(session=session)
    partitions = np.random.default_rng(SEED).permutation(partition_modulus).tolist()
    metadata: dict[str, Any] = {
        "source": "SDSS DR17 SkyServer SpecPhoto",
        "endpoint": SDSS_ENDPOINT,
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "query": build_partition_query("<partition>").replace(
            "<partition>", "partition_number"
        ),
        "query_schema_check": build_schema_query(),
        "schema_verification": schema,
        "partition_rule": f"specObjID modulo {partition_modulus}; partition order shuffled with seed {SEED}",
        "partition_modulus": partition_modulus,
        "target_clean_rows": target_rows,
        "request_timeout_seconds": REQUEST_TIMEOUT_SECONDS,
        "retry_attempts": MAX_ATTEMPTS,
        "max_chunk_rows": MAX_CHUNK_ROWS,
        "quality_cuts": {
            "label": "SpecPhoto.class in STAR, GALAXY, QSO",
            "science_primary": "sciencePrimary == 1",
            "redshift_warning": "zWarning == 0",
            "clean_photometry": CLEAN_FLAG_EXPRESSION,
            "valid_magnitudes": "all PSF and model magnitudes are finite, not -9999, and between 10 and 25",
            "deduplication": "unique objID",
        },
        "chunks": {},
        "acquisition_success": False,
    }
    if ACQUISITION_METADATA_PATH.exists():
        try:
            previous = json.loads(ACQUISITION_METADATA_PATH.read_text(encoding="utf-8"))
            if previous.get("source") == metadata["source"] and previous.get("partition_modulus") == partition_modulus:
                metadata["chunks"] = previous.get("chunks", {})
                metadata["date_utc"] = previous.get("date_utc", metadata["date_utc"])
        except (OSError, json.JSONDecodeError):
            pass

    frames: list[pd.DataFrame] = []
    for partition in partitions:
        path = _chunk_path(partition)
        if path.exists():
            try:
                frame = _load_chunk(path)
                previous_chunk = metadata["chunks"].get(str(partition), {})
                metadata["chunks"][str(partition)] = {
                    **previous_chunk,
                    "file": str(path.relative_to(ROOT)).replace("\\", "/"),
                    "rows": int(len(frame)),
                    "query": previous_chunk.get(
                        "query", build_partition_query(partition, partition_modulus)
                    ),
                    "status": "resumed",
                }
            except (OSError, ValueError, pd.errors.ParserError):
                path.unlink()
                frame = pd.DataFrame()
        else:
            frame = pd.DataFrame()

        if frame.empty:
            query = build_partition_query(partition, partition_modulus)
            frame, response_info = request_csv(query, session=session)
            missing = sorted(SCHEMA_REQUIRED - set(frame.columns))
            if missing:
                raise ValueError(f"Partition {partition} is missing columns: {missing}")
            if len(frame) > MAX_CHUNK_ROWS:
                raise ValueError(
                    f"Partition {partition} returned {len(frame)} rows, above the "
                    f"{MAX_CHUNK_ROWS}-row chunk limit; split the partition before continuing."
                )
            frame.to_csv(path, index=False)
            metadata["chunks"][str(partition)] = {
                "file": str(path.relative_to(ROOT)).replace("\\", "/"),
                "rows": int(len(frame)),
                "query": query,
                **response_info,
                "status": "complete",
            }
            _write_metadata(metadata)

        frames.append(frame)
        current = pd.concat(frames, ignore_index=True)
        if _eligible_count(current) >= target_rows:
            break

    if not frames:
        raise RuntimeError("No complete SpecPhoto chunks are available")

    combined = pd.concat(frames, ignore_index=True)
    raw = combined.drop_duplicates(subset="objID", keep="first").reset_index(drop=True)
    # Count cuts on the same deduplicated frame that is cached, so the recorded
    # counts match a fresh recomputation from the cache (no duplicate_objID cut).
    cleaned, cut_counts = clean_photometry_frame(raw)
    raw.to_csv(ACQUIRED_DATA_PATH, index=False)
    sample = cleaned.sample(
        n=min(300, len(cleaned)),
        random_state=SEED,
    )
    SAMPLE_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(SAMPLE_DATA_PATH, index=False)
    metadata.update(
        {
            "acquisition_success": True,
            "raw_rows": int(len(raw)),
            "rows_before_deduplication": int(len(combined)),
            "cut_rows_before_deduplication": int(len(combined) - len(raw)),
            "clean_rows": int(len(cleaned)),
            "rows_per_chunk": {
                key: value["rows"] for key, value in sorted(metadata["chunks"].items())
            },
            "cut_counts": cut_counts,
            "target_reached": bool(len(cleaned) >= target_rows),
            "limitation": (
                None
                if len(cleaned) >= target_rows
                else f"All deterministic partitions exhausted with {len(cleaned)} clean rows."
            ),
        }
    )
    _write_metadata(metadata)
    return raw, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-rows", type=int, default=TARGET_CLEAN_ROWS)
    args = parser.parse_args()
    raw, metadata = pull(target_rows=args.target_rows)
    print(
        json.dumps(
            {
                "source": metadata["source"],
                "raw_rows": len(raw),
                "clean_rows": metadata["clean_rows"],
                "chunks": metadata["rows_per_chunk"],
                "target_reached": metadata["target_reached"],
                "metadata_path": str(ACQUISITION_METADATA_PATH.relative_to(ROOT)),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
