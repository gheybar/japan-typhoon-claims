# tests/acceptance/test_predict_contract.py
"""T3 - both models honour the same ``predict_to_df`` contract, so they are interchangeable in the app."""
import pytest

pytestmark = pytest.mark.acceptance

CONTRACT_COLUMNS = [
    "prefecture_eng", "capital_max_wind_kt", "ge_distance_to_trajectory_km", "main_ym", "upper_ym", "lower_ym",
]


def test_predict_to_df_contract(estimation_method, snapshot_atcf_id, model_dict, snapshot_dict):
    prediction_df = model_dict[estimation_method].predict_to_df(snapshot_dict[snapshot_atcf_id]["feature_df"])

    assert list(prediction_df.columns) == CONTRACT_COLUMNS
    assert prediction_df["main_ym"].is_monotonic_decreasing
    # Ties in main_ym (e.g. the ¥0 rows) are broken alphabetically by prefecture
    for _, tied_df in prediction_df.groupby("main_ym", sort=False):
        assert tied_df["prefecture_eng"].is_monotonic_increasing
    assert (prediction_df["lower_ym"] <= prediction_df["main_ym"]).all()
    assert (prediction_df["main_ym"] <= prediction_df["upper_ym"]).all()
