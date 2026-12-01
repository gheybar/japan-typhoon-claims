# tests/acceptance/test_legacy_model.py
"""Legacy model data checks - the GDP exposure, the loss ratios built on it, and the fitted curves."""
import pytest

from pipeline.io.claims_loader import GDP_PENETRATION_RATE
from pipeline.models.prefecture_model import VHALF_SHIFT_UPPER, VONSET
from pipeline.setup import PREFECTURE_META

pytestmark = pytest.mark.acceptance


def test_every_prefecture_has_a_gdp():
    assert len(PREFECTURE_META) == 47
    assert all(prefecture["gdp_fy2022_ym"] > 0 for prefecture in PREFECTURE_META.values())


def test_every_published_loss_ratio_is_below_one(history_panel):
    # PrefectureModel clips anything at or above 1 without warning, so an exposure below a claim would go unnoticed
    published_panel = history_panel[history_panel["has_giroj_row"]]
    assert published_panel["loss_ratio"].between(0, 1, inclusive="left").all()


def test_ceiling_equals_gdp_exposure(model_dict):
    for prefecture_eng, model in model_dict["legacy"].model_dict.items():
        exposure_ym = PREFECTURE_META[prefecture_eng]["gdp_fy2022_ym"] * GDP_PENETRATION_RATE
        assert model.exposure_ym == pytest.approx(exposure_ym)


def test_upper_band_never_inverts(model_dict):
    # The upper band shifts Vhalf down; at or below VONSET that curve would give 0 kt a loss and a windy capital none
    inverted_prefectures = [
        prefecture_eng for prefecture_eng, model in model_dict["legacy"].model_dict.items()
        if model.vhalf + VHALF_SHIFT_UPPER <= VONSET
    ]
    assert inverted_prefectures == []
