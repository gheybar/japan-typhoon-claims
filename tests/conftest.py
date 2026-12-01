# tests/conftest.py
"""
Shared fixtures for the test suite.

The acceptance tests (ported from ``pipeline/notebooks/validate_estimation_methods.ipynb``, T2-T5) need the history
panel and both trained models; training is the slow part, so each is built once per session. T6/T7 need a live
GeoEngine login and stay in the notebook.
"""
import os
from pathlib import Path

import pandas as pd
import pytest

from pipeline.orchestrators import load_claims_panel, train_model
from pipeline.orchestrators.estimation_workflow import ESTIMATION_METHODS

REPO_ROOT = Path(__file__).resolve().parents[1]

# Cached best-track feature snapshots for Hagibis and Faxai - a fixed input to the contract and gate tests
SNAPSHOT_DIR = REPO_ROOT / "pipeline" / "notebooks" / "snapshots"
SNAPSHOT_ATCF_IDS = ["WP202019", "WP142019"]


@pytest.fixture(scope="session")
def repo_root_cwd():
    """Run from the repo root: the loaders' default paths are repo-root-relative (e.g. ``pipeline/io/...``)."""
    previous_cwd = os.getcwd()
    os.chdir(REPO_ROOT)
    yield REPO_ROOT
    os.chdir(previous_cwd)


@pytest.fixture(scope="session")
def snapshot_dict():
    """``{atcf_id: {"feature_df"}}`` for each snapshot storm."""
    return {
        atcf_id: {"feature_df": pd.read_pickle(SNAPSHOT_DIR / f"{atcf_id}_feature_df.pkl")}
        for atcf_id in SNAPSHOT_ATCF_IDS
    }


@pytest.fixture(params=SNAPSHOT_ATCF_IDS)
def snapshot_atcf_id(request):
    """Parametrises a test over the snapshot storms."""
    return request.param


@pytest.fixture(params=ESTIMATION_METHODS)
def estimation_method(request):
    """Parametrises a test over both estimation methods."""
    return request.param


@pytest.fixture(scope="session")
def history_panel(repo_root_cwd):
    """The historical claims panel, as the app loads it at startup."""
    return load_claims_panel()


@pytest.fixture(scope="session")
def model_dict(history_panel):
    """Both trained models, as the app's "Train Model" button builds them."""
    return {estimation_method: train_model(estimation_method, history_panel) for estimation_method in ESTIMATION_METHODS}
