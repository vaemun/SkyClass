from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skyclass.config import SAMPLE_DATA_PATH  # noqa: E402
from skyclass.data import load_sample_data  # noqa: E402
from skyclass.train import fit_models, make_splits  # noqa: E402


@pytest.fixture(scope="session")
def sample_frame() -> pd.DataFrame:
    return load_sample_data(SAMPLE_DATA_PATH)


@pytest.fixture(scope="session")
def trained_sample(sample_frame: pd.DataFrame):
    splits = make_splits(sample_frame)
    trained = fit_models(splits)
    return splits, trained
