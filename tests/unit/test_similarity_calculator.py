# tests/unit/test_similarity_calculator.py
"""Unit tests for ``SimilarityCalculator`` on a synthetic three-prefecture panel."""
import numpy as np
import pandas as pd
import pytest

from pipeline.calculators import SimilarityCalculator

TARGET_ATCF_ID = "WP012099"


@pytest.fixture
def calculator():
    # Compare over the target's two closest prefectures (A and B)
    return SimilarityCalculator(top_n_prefectures=2)


@pytest.fixture
def target_feature_df():
    return pd.DataFrame({
        "prefecture_eng": ["A", "B", "C"],
        "atcf_id": TARGET_ATCF_ID,
        "capital_max_wind_kt": [64, 50, 0],
        "ge_distance_to_trajectory_km": [10.0, 20.0, 500.0],
    })


def _typhoon_rows(atcf_id, typhoon_num, wind_lst, distance_lst):
    return pd.DataFrame({
        "atcf_id": atcf_id,
        "typhoon_num": typhoon_num,
        "typhoon_name": f"Storm-{typhoon_num}",
        "prefecture_eng": ["A", "B", "C"],
        "capital_max_wind_kt": wind_lst,
        "ge_distance_to_trajectory_km": distance_lst,
    })


@pytest.fixture
def history_panel():
    return pd.concat([
        # The target storm itself - must not rank as its own analogue
        _typhoon_rows(TARGET_ATCF_ID, 1, [64, 50, 0], [10.0, 20.0, 500.0]),
        # Identical to the target over A and B (C differs, but sits outside the comparison set)
        _typhoon_rows("WP022099", 2, [64, 50, 64], [10.0, 20.0, 5.0]),
        # Far weaker and further away - the worst match on both signals
        _typhoon_rows("WP032099", 3, [34, 0, 0], [100.0, 200.0, 300.0]),
        # Same wind as the target, but as far away as storm 3
        _typhoon_rows("WP042099", 4, [64, 50, 0], [100.0, 200.0, 300.0]),
        # No GeoEngine features - dropped before ranking
        _typhoon_rows("WP052099", 5, [np.nan] * 3, [np.nan] * 3),
    ], ignore_index=True)


def test_ranking_excludes_target_and_featureless_typhoons(calculator, target_feature_df, history_panel):
    similarity_df = calculator.compute(target_feature_df, history_panel, {"wind": 1, "distance": 1})
    assert set(similarity_df["atcf_id"]) == {"WP022099", "WP032099", "WP042099"}


def test_identical_storm_ranks_first_and_worst_scores_zero(calculator, target_feature_df, history_panel):
    similarity_df = calculator.compute(target_feature_df, history_panel, {"wind": 1, "distance": 1}).set_index("atcf_id")

    assert similarity_df.index[0] == "WP022099"
    assert similarity_df.loc["WP022099", "weighted_similarity_pct"] == pytest.approx(100)
    assert similarity_df.loc["WP032099", "weighted_similarity_pct"] == pytest.approx(0)
    # Storm 4 matches on wind only, so equal weights put it halfway
    assert similarity_df.loc["WP042099", "weighted_similarity_pct"] == pytest.approx(50)


def test_weights_shift_the_blend(calculator, target_feature_df, history_panel):
    similarity_df = calculator.compute(target_feature_df, history_panel, {"wind": 1, "distance": 0}).set_index("atcf_id")
    assert similarity_df.loc["WP042099", "weighted_similarity_pct"] == pytest.approx(100)


def test_zero_weights_fall_back_to_equal_weighting(calculator, target_feature_df, history_panel):
    zero_weight_df = calculator.compute(target_feature_df, history_panel, {"wind": 0, "distance": 0})
    equal_weight_df = calculator.compute(target_feature_df, history_panel, {"wind": 1, "distance": 1})
    pd.testing.assert_frame_equal(zero_weight_df, equal_weight_df)


def test_similarity_pct_with_no_gap_is_all_100(calculator):
    similarity_pct = calculator._similarity_pct(pd.Series([5.0, 5.0, 5.0]), target_mean=5.0)
    assert (similarity_pct == 100).all()
