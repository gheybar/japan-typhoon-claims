# tests/acceptance/test_near_miss_term.py
"""
T5 - Loss Cost's near-miss term for 0 kt prefectures: a capital outside every wind band gets a positive claim that falls with
its distance to the track and rises with the number of capitals the storm reached.
"""
import warnings

import numpy as np
import pytest

from pipeline.setup import PREFECTURE_META

pytestmark = pytest.mark.acceptance

CLAIM_COLUMNS = ["main_ym", "upper_ym", "lower_ym"]
NUM_ZEROED_PREFECTURES = 5
# A 0 kt prefecture in the Hagibis snapshot, ~1,000 km from the track
FAR_PREFECTURE = "Okinawa"


@pytest.fixture
def hagibis_feature_df(snapshot_dict):
    return snapshot_dict["WP202019"]["feature_df"].copy()


def test_zero_wind_capitals_predict_positive(hagibis_feature_df, model_dict):
    # Set the wind to 0 kt at the capitals furthest from the track, where f = 0 and log f is undefined
    zeroed_prefecture_lst = hagibis_feature_df.nlargest(NUM_ZEROED_PREFECTURES, "ge_distance_to_trajectory_km")["prefecture_eng"].tolist()
    hagibis_feature_df.loc[hagibis_feature_df["prefecture_eng"].isin(zeroed_prefecture_lst), "capital_max_wind_kt"] = 0

    # The 0 kt rows must take the near-miss path, never log(0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        prediction_df = model_dict["loss_cost"].predict_to_df(hagibis_feature_df).set_index("prefecture_eng")

    zeroed_claims = prediction_df.loc[zeroed_prefecture_lst, CLAIM_COLUMNS].to_numpy()
    assert np.isfinite(zeroed_claims).all() and (zeroed_claims > 0).all()


def test_near_miss_term_falls_with_distance(hagibis_feature_df, model_dict):
    # With every capital at 0 kt the storm's footprint is the same for all rows, so the claim per head depends on distance alone
    prediction_df = model_dict["loss_cost"].predict_to_df(hagibis_feature_df.assign(capital_max_wind_kt=0))
    population = prediction_df["prefecture_eng"].map(lambda prefecture_eng: PREFECTURE_META[prefecture_eng]["population"])
    prediction_df["claim_per_head"] = prediction_df["main_ym"] / population

    assert prediction_df.sort_values("ge_distance_to_trajectory_km")["claim_per_head"].is_monotonic_decreasing


def test_near_miss_term_rises_with_capitals_reached(hagibis_feature_df, model_dict):
    # Keep only two of the storm's windy capitals: the far 0 kt prefecture's own inputs are unchanged, only the footprint shrinks
    windy_prefecture_lst = hagibis_feature_df.loc[hagibis_feature_df["capital_max_wind_kt"] > 0, "prefecture_eng"].tolist()
    smaller_df = hagibis_feature_df.copy()
    smaller_df.loc[smaller_df["prefecture_eng"].isin(windy_prefecture_lst[2:]), "capital_max_wind_kt"] = 0

    full_claim = model_dict["loss_cost"].predict_to_df(hagibis_feature_df).set_index("prefecture_eng").loc[FAR_PREFECTURE, "main_ym"]
    smaller_claim = model_dict["loss_cost"].predict_to_df(smaller_df).set_index("prefecture_eng").loc[FAR_PREFECTURE, "main_ym"]

    assert full_claim > smaller_claim > 0


def test_all_zero_wind_storm_predicts_small_positive_total(hagibis_feature_df, model_dict):
    central_total_ym = model_dict["loss_cost"].predict_to_df(hagibis_feature_df)["main_ym"].sum()

    all_zero_total_ym = model_dict["loss_cost"].predict_to_df(hagibis_feature_df.assign(capital_max_wind_kt=0))["main_ym"].sum()

    # Nothing reached a capital, so only the near-miss term remains: positive but well under 1% of the storm's own estimate
    assert 0 < all_zero_total_ym < 0.01 * central_total_ym


def test_missing_distance_at_windy_capital_is_ignored(hagibis_feature_df, model_dict):
    # A windy row never reads its distance, so a missing one must not block or change the prediction
    windy_prefecture = hagibis_feature_df.loc[hagibis_feature_df["capital_max_wind_kt"] > 0, "prefecture_eng"].iloc[0]
    expected_ym = model_dict["loss_cost"].predict_to_df(hagibis_feature_df).set_index("prefecture_eng").loc[windy_prefecture, "main_ym"]
    hagibis_feature_df.loc[hagibis_feature_df["prefecture_eng"] == windy_prefecture, "ge_distance_to_trajectory_km"] = np.nan

    prediction_df = model_dict["loss_cost"].predict_to_df(hagibis_feature_df).set_index("prefecture_eng")

    assert prediction_df.loc[windy_prefecture, "main_ym"] == pytest.approx(expected_ym)


def test_incomplete_storm_frame_raises(hagibis_feature_df, model_dict):
    # The capitals-reached count needs every prefecture, so a frame missing one is rejected rather than undercounted
    with pytest.raises(ValueError, match="one row per prefecture"):
        model_dict["loss_cost"].predict_to_df(hagibis_feature_df.iloc[1:])
