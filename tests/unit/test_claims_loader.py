# tests/unit/test_claims_loader.py
"""Unit tests for ``ClaimsLoader``'s GIROJ -> GIAJ scaling and loss ratio, on hand-checked numbers."""
import logging

import pandas as pd
import pytest

from pipeline.io import ClaimsLoader


@pytest.fixture
def giroj_df():
    # Typhoon 1: two prefectures totalling 40; typhoon 2: one prefecture of 8 (no GIAJ row); typhoon 3: one of 20
    return pd.DataFrame({
        "typhoon_num": [1, 1, 2, 3],
        "prefecture_eng": ["Tokyo", "Chiba", "Tokyo", "Osaka"],
        "giroj_claim_value": [10.0, 30.0, 8.0, 20.0],
    })


@pytest.fixture
def giaj_path(tmp_path):
    path = tmp_path / "giaj_claims.csv"
    pd.DataFrame({"typhoon_num": [1, 3], "giaj_claim_value": [80.0, 100.0]}).to_csv(path, index=False)
    return path


def test_giaj_ratios_fall_back_to_the_matched_mean(giaj_path, giroj_df):
    ratio_df = ClaimsLoader().compute_giaj_ratios(giaj_path, giroj_df).set_index("typhoon_num")

    assert ratio_df.loc[1, "giroj_giaj_ratio"] == pytest.approx(40 / 80)
    assert ratio_df.loc[3, "giroj_giaj_ratio"] == pytest.approx(20 / 100)
    # Typhoon 2 has no GIAJ row, so it takes the mean of the matched ratios
    assert ratio_df.loc[2, "giroj_giaj_ratio"] == pytest.approx((0.5 + 0.2) / 2)
    assert ratio_df["ratio_is_fallback"].to_dict() == {1: False, 2: True, 3: False}


def test_scaling_divides_each_prefecture_claim_by_its_typhoon_ratio(giaj_path, giroj_df):
    loader = ClaimsLoader()
    ratio_df = loader.compute_giaj_ratios(giaj_path, giroj_df)

    claims_df = loader.apply_giaj_scaling(ratio_df, giroj_df)

    assert claims_df["scaled_claim_value"].tolist() == pytest.approx([20.0, 60.0, 8.0 / 0.35, 100.0])
    # The per-typhoon totals are dropped before the merge, so the per-prefecture column keeps its name
    assert "giaj_claim_value" not in claims_df.columns
    assert not any(column.endswith(("_x", "_y")) for column in claims_df.columns)


def test_loss_ratio_divides_claim_by_gdp_exposure():
    claims_df = pd.DataFrame({
        "typhoon_num": [201915, 201915],
        "prefecture_eng": ["Chiba", "Tokyo"],
        "scaled_claim_value": [23.7, 0.0],
        "gdp_fy2022_ym": [10000, 10000],
    })

    result_df = ClaimsLoader().compute_loss_ratio(claims_df)

    # An exposure of 10000 x 2.37% = 237
    assert result_df["exposure_ym"].tolist() == pytest.approx([237.0, 237.0])
    assert result_df["loss_ratio"].tolist() == pytest.approx([0.1, 0.0])
    assert not {"exposure_ym", "loss_ratio"} & set(claims_df.columns)


def test_loss_ratio_over_one_is_flagged(caplog):
    # A claim of 474 against an exposure of 237 gives a loss ratio of 2
    claims_df = pd.DataFrame({
        "typhoon_num": [201919], "prefecture_eng": ["Chiba"], "scaled_claim_value": [474.0], "gdp_fy2022_ym": [10000]
    })

    with caplog.at_level(logging.WARNING):
        ClaimsLoader().compute_loss_ratio(claims_df)

    # The warning names the typhoon, the prefecture and the loss ratio
    assert all(text in caplog.text for text in ("201919", "Chiba", "2.0000"))
