# tests/unit/test_estimation_workflow.py
"""Unit tests for the orchestrator's helpers: earnings sensitivity, method validation and storm retrieval."""
import logging

import numpy as np
import pandas as pd
import pytest

from pipeline.orchestrators import estimation_workflow, retrieve_storm, train_model
from pipeline.orchestrators.estimation_workflow import _compute_earnings_sensitivity
from pipeline.setup import INSURER_PARAMS, RETENTION_RATE, TAX_RATE

# The column key each insurer's sensitivity columns are named by
SLUG_DICT = {"Tokio Marine": "tokio_marine", "Sompo": "sompo", "MS&AD": "msad"}


@pytest.fixture
def sensitivity_df():
    # National totals: central ¥4,000mn, upper ¥7,000mn, lower ¥2,000mn
    prediction_df = pd.DataFrame({
        "main_ym": [3000.0, 1000.0],
        "upper_ym": [5000.0, 2000.0],
        "lower_ym": [1500.0, 500.0],
    })
    return _compute_earnings_sensitivity(prediction_df)


def test_sensitivity_scenarios_are_symmetric_about_the_central_estimate(sensitivity_df):
    # Upper, half and a quarter of the way down to central, central, a quarter and half of the way to lower, lower (¥bn)
    assert sensitivity_df["national_claim_value_yb"].tolist() == pytest.approx([7.0, 5.5, 4.75, 4.0, 3.5, 3.0, 2.0])


def test_sensitivity_scenarios_are_labelled_in_order(sensitivity_df):
    # The label comes first, so each row reads scenario -> national claim value -> insurer impacts
    assert sensitivity_df.columns[0] == "scenario"
    assert sensitivity_df["scenario"].tolist() == [
        "Upper bound", "Half way to upper", "Quarter way to upper", "Central estimate",
        "Quarter way to lower", "Half way to lower", "Lower bound",
    ]


def test_sensitivity_columns_are_keyed_by_insurer_slug(sensitivity_df):
    assert set(SLUG_DICT) == set(INSURER_PARAMS)
    for slug in SLUG_DICT.values():
        assert {f"{slug}_earnings_impact_share", f"{slug}_budget_share"} <= set(sensitivity_df.columns)


def test_sensitivity_has_both_measures_for_every_insurer(sensitivity_df):
    for insurer, params in INSURER_PARAMS.items():
        slug = SLUG_DICT[insurer]
        net_retained_claim_value_yb = sensitivity_df["national_claim_value_yb"] * params["market_share"] * RETENTION_RATE
        expected_impact = net_retained_claim_value_yb * (1 - TAX_RATE) / params["adjusted_profit"]
        expected_budget = net_retained_claim_value_yb / params["domestic_budget"]
        pd.testing.assert_series_equal(sensitivity_df[f"{slug}_earnings_impact_share"], expected_impact, check_names=False)
        pd.testing.assert_series_equal(sensitivity_df[f"{slug}_budget_share"], expected_budget, check_names=False)


def test_sensitivity_average_is_the_mean_across_insurers(sensitivity_df):
    earnings_impact_col_lst = [f"{slug}_earnings_impact_share" for slug in SLUG_DICT.values()]
    pd.testing.assert_series_equal(
        sensitivity_df["average_earnings_impact_share"], sensitivity_df[earnings_impact_col_lst].mean(axis=1), check_names=False
    )


def test_train_model_rejects_unknown_method():
    with pytest.raises(ValueError, match="estimation_method"):
        train_model("bogus", pd.DataFrame({"has_giroj_row": [True]}))


@pytest.mark.parametrize(("estimation_method", "model_class_name"), [("legacy", "JapanModel"), ("loss_cost", "LossCostModel")])
def test_trains_on_unpublished_rows_with_geoengine_features(monkeypatch, estimation_method, model_class_name):
    # Capture the panel train_model hands to the model instead of fitting it
    captured = {}
    monkeypatch.setattr(estimation_workflow, model_class_name, lambda panel_df, **kwargs: captured.setdefault("panel_df", panel_df))
    claims_panel = pd.DataFrame({
        "typhoon_num": [201901, 201901, 201102, 201103],
        "has_giroj_row": [True, False, True, True],
        "capital_max_wind_kt": [50.0, 34.0, np.nan, 40.0],
        "ge_distance_to_trajectory_km": [20.0, 150.0, np.nan, np.nan],
    })

    train_model(estimation_method, claims_panel)

    # The unpublished zero-claim row stays in; the rows without a wind or a distance are dropped
    assert captured["panel_df"]["has_giroj_row"].tolist() == [True, False]


class _FakeFetcher:
    """Stands in for an authenticated GeoEngineFetcher, returning prepared frames with no network or login."""

    def __init__(self, best_df, forecast_df):
        self.best_df, self.forecast_df = best_df, forecast_df

    def load_best(self, atcf_id):
        return self.best_df

    def load_forecast(self, atcf_id):
        return self.forecast_df


@pytest.fixture
def stub_feature_builder(monkeypatch):
    # Replace the geometry with three small frames, so retrieve_storm's own logic is tested without any GeoEngine data
    class _StubFeatureBuilder:
        def build_features(self, assembled_df):
            return pd.DataFrame({"prefecture_eng": ["Tokyo"]}), pd.DataFrame(), pd.DataFrame()

    monkeypatch.setattr(estimation_workflow, "GeoEngineFeatureBuilder", _StubFeatureBuilder)


def test_retrieve_storm_records_an_empty_track_as_none(stub_feature_builder):
    fetcher = _FakeFetcher(pd.DataFrame(), pd.DataFrame({"storm_name": ["HAGIBIS"]}))

    target_storm_dict = retrieve_storm("WP202019", fetcher)

    assert target_storm_dict["track_dict"]["best"] is None
    assert set(target_storm_dict["track_dict"]["forecast"]) == {"feature_df", "df_interpolated", "merged_swath_df"}
    assert (target_storm_dict["storm_name"], target_storm_dict["year"]) == ("Hagibis", 2019)


def test_retrieve_storm_raises_when_both_tracks_are_empty(stub_feature_builder):
    with pytest.raises(ValueError, match="WP202019"):
        retrieve_storm("WP202019", _FakeFetcher(pd.DataFrame(), pd.DataFrame()))


def test_retrieve_storm_names_from_the_best_tracks_latest_row(stub_feature_builder):
    # A storm named mid-life: the best track's latest row carries its final name, which wins over the forecast's
    fetcher = _FakeFetcher(pd.DataFrame({"storm_name": ["TWENTY", "HAGIBIS"]}), pd.DataFrame({"storm_name": ["OTHER"]}))

    assert retrieve_storm("WP202019", fetcher)["storm_name"] == "Hagibis"


def test_retrieve_storm_falls_back_to_atcf_id_when_unnamed(stub_feature_builder, caplog):
    fetcher = _FakeFetcher(pd.DataFrame(), pd.DataFrame({"storm_name": [None, None]}))

    with caplog.at_level(logging.WARNING):
        target_storm_dict = retrieve_storm("WP202019", fetcher)

    assert target_storm_dict["storm_name"] == "WP202019"
    assert "no storm name" in caplog.text
