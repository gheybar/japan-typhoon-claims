# tests/unit/test_loss_cost_model.py
"""Unit tests for ``LossCostModel``'s design matrix and PPML solver, on synthetic inputs."""
import numpy as np
import pandas as pd
import pytest

from pipeline.models.loss_cost_model import VONSET, LossCostModel
from pipeline.setup import PREFECTURE_META

VHALF = 100
POWER = 3


@pytest.fixture
def bare_model():
    """A ``LossCostModel`` without running ``__init__`` (which grid-searches the full panel)."""
    return object.__new__(LossCostModel)


@pytest.fixture
def synthetic_inputs():
    """40 windy rows and 30 rows at 0 kt, with distances and storm footprints that vary."""
    rng = np.random.default_rng(0)
    wind = np.concatenate([np.linspace(34, 120, 40), np.zeros(30)])
    ge_distance_to_trajectory_km = np.concatenate([np.full(40, np.nan), rng.uniform(20, 900, 30)])  # windy rows don't use their distance
    capitals_reached = rng.integers(0, 40, 70)
    return wind, ge_distance_to_trajectory_km, capitals_reached


def test_design_matrix_keeps_each_row_to_its_own_part(bare_model, synthetic_inputs):
    wind, ge_distance_to_trajectory_km, capitals_reached = synthetic_inputs

    design_matrix = bare_model._build_design_matrix(wind, ge_distance_to_trajectory_km, capitals_reached, VHALF, POWER)

    windy = wind > VONSET
    # Windy rows carry the wind curve only; 0 kt rows carry the near-miss term only
    assert np.isfinite(design_matrix).all()
    assert (design_matrix[windy, 2:] == 0).all()
    assert (design_matrix[~windy, 1] == 0).all() and (design_matrix[~windy, 2] == 1).all()


def test_ppml_recovers_known_coefficients(bare_model, synthetic_inputs):
    wind, ge_distance_to_trajectory_km, capitals_reached = synthetic_inputs
    true_coef = np.array([-2.0, 0.8, -5.0, -0.7, 1.4])
    log_population = np.log(np.linspace(5e5, 1.4e7, len(wind)))  # population exposure
    design_matrix = bare_model._build_design_matrix(wind, ge_distance_to_trajectory_km, capitals_reached, VHALF, POWER)
    # Noise-free claims at exactly the model's mean, so the fit must land on the true coefficients
    actual_claim_value = np.exp(log_population + design_matrix @ true_coef)

    coef = bare_model._fit_ppml(design_matrix, actual_claim_value, log_population)

    np.testing.assert_allclose(coef, true_coef, atol=1e-6)


def test_incomplete_typhoon_in_panel_raises():
    # One complete typhoon and one missing a prefecture: the check runs before any fitting, so only its columns are needed
    prefecture_lst = list(PREFECTURE_META)
    panel_df = pd.DataFrame({
        "atcf_id": ["WP012019"] * 47 + ["WP012099"] * 46,
        "prefecture_eng": prefecture_lst + prefecture_lst[1:],
    })

    with pytest.raises(ValueError, match="WP012099"):
        LossCostModel(panel_df)


def test_missing_atcf_id_in_panel_raises():
    # A typhoon without an ATCF ID would drop out of every groupby, so it must be rejected by its JMA typhoon number before any fitting
    panel_df = pd.DataFrame({
        "atcf_id": [np.nan] * 47,
        "typhoon_num": [209901] * 47,
        "prefecture_eng": list(PREFECTURE_META),
    })

    with pytest.raises(ValueError, match="209901"):
        LossCostModel(panel_df)


def test_poisson_deviance_is_zero_only_at_a_perfect_fit(bare_model):
    actual_claim_value = np.array([1.0, 5.0, 20.0])
    assert bare_model._poisson_deviance(actual_claim_value, actual_claim_value) == pytest.approx(0)
    assert bare_model._poisson_deviance(actual_claim_value, actual_claim_value + 1) > 0


def test_poisson_deviance_handles_zero_claims(bare_model):
    # Zero claims are common (0 kt rows aside, small storms); the mean is exp(...) so always positive
    deviance = bare_model._poisson_deviance(np.array([0.0, 5.0]), np.array([0.5, 5.0]))
    assert np.isfinite(deviance) and deviance > 0
