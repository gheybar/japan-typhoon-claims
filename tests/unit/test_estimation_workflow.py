# tests/unit/test_estimation_workflow.py
"""Unit tests for the orchestrator's helpers: earnings sensitivity, insurer slugs and method validation."""
import numpy as np
import pandas as pd
import pytest

from pipeline.orchestrators import estimation_workflow, train_model
from pipeline.orchestrators.estimation_workflow import _compute_earnings_sensitivity, _slugify_insurer
from pipeline.setup import INSURER_PARAMS, RETENTION_RATE, TAX_RATE


@pytest.mark.parametrize(
    ("insurer_name", "expected_slug"),
    [("MS&AD", "msad"), ("Tokio Marine", "tokio_marine")],
)
def test_slugify_insurer(insurer_name, expected_slug):
    assert _slugify_insurer(insurer_name) == expected_slug


@pytest.fixture
def sensitivity_df():
    # National totals: central ¥4,000mn, upper ¥7,000mn, lower ¥2,000mn
    prediction_df = pd.DataFrame({
        "main_ym": [3000.0, 1000.0],
        "upper_ym": [5000.0, 2000.0],
        "lower_ym": [1500.0, 500.0],
    })
    return _compute_earnings_sensitivity(prediction_df)


def test_sensitivity_scenarios_span_upper_to_lower(sensitivity_df):
    # Upper, upper/central midpoint, central, a quarter of the way to lower, central/lower midpoint, lower (¥bn)
    assert sensitivity_df["gross_claims_bn"].tolist() == pytest.approx([7.0, 5.5, 4.0, 3.5, 3.0, 2.0])


def test_sensitivity_has_both_chains_for_every_insurer(sensitivity_df):
    for insurer, params in INSURER_PARAMS.items():
        slug = _slugify_insurer(insurer)
        expected_impact = sensitivity_df["gross_claims_bn"] * params["market_share"] * RETENTION_RATE * (1 - TAX_RATE) / params["adjusted_profit"]
        expected_budget = sensitivity_df["gross_claims_bn"] * RETENTION_RATE * params["market_share"] / params["domestic_budget"]
        pd.testing.assert_series_equal(sensitivity_df[f"{slug}_earnings_impact_pct"], expected_impact, check_names=False)
        pd.testing.assert_series_equal(sensitivity_df[f"{slug}_budget_pct"], expected_budget, check_names=False)


def test_sensitivity_average_is_the_mean_across_insurers(sensitivity_df):
    earnings_impact_cols = [f"{_slugify_insurer(insurer)}_earnings_impact_pct" for insurer in INSURER_PARAMS]
    pd.testing.assert_series_equal(
        sensitivity_df["average_earnings_impact_pct"], sensitivity_df[earnings_impact_cols].mean(axis=1), check_names=False
    )


def test_train_model_rejects_unknown_method():
    with pytest.raises(ValueError, match="estimation_method"):
        train_model("bogus", pd.DataFrame({"has_giroj_row": [True]}))


@pytest.mark.parametrize(("estimation_method", "model_class_name"), [("legacy", "JapanModel"), ("loss_cost", "LossCostModel")])
def test_trains_on_unpublished_rows_with_wind(monkeypatch, estimation_method, model_class_name):
    # Capture the panel train_model hands to the model instead of fitting it
    captured = {}
    monkeypatch.setattr(estimation_workflow, model_class_name, lambda panel_df, **kwargs: captured.setdefault("panel_df", panel_df))
    history_panel = pd.DataFrame({
        "typhoon_num": [201901, 201901, 201102],
        "has_giroj_row": [True, False, True],
        "capital_max_wind_kt": [50.0, 34.0, np.nan],
    })

    train_model(estimation_method, history_panel)

    # The unpublished zero-claim row stays in; only the row without a wind feature is dropped
    assert captured["panel_df"]["has_giroj_row"].tolist() == [True, False]
