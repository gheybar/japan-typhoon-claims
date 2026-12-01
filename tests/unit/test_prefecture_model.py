# tests/unit/test_prefecture_model.py
"""Unit tests for the Legacy building block, ``PrefectureModel``, on synthetic inputs."""
import logging

import numpy as np
import pandas as pd
import pytest

from pipeline.models.prefecture_model import VHALF_SHIFT_UPPER, VONSET, PrefectureModel

POWER = 5
EXPOSURE_YM = 200.0


def make_prefecture_df(capital_max_wind_kt, loss_ratio):
    """One synthetic prefecture's training rows, with the columns ``PrefectureModel.train`` reads."""
    return pd.DataFrame({
        "prefecture_eng": "Testshire",
        "capital_max_wind_kt": capital_max_wind_kt,
        "loss_ratio": loss_ratio,
        "exposure_ym": EXPOSURE_YM,
        "has_giroj_row": np.asarray(loss_ratio) > 0,
    })


@pytest.fixture
def trained_model():
    model = PrefectureModel(power=POWER)
    model.train(make_prefecture_df([0, 34, 50, 64], [0.0, 0.05, 0.3, 0.7]))
    return model


def test_predict_rejects_unknown_prediction_type(trained_model):
    with pytest.raises(ValueError):
        trained_model.predict(50, prediction_type="median")


def test_prediction_saturates_at_the_exposure(trained_model):
    assert trained_model.exposure_ym == EXPOSURE_YM
    # A very high wind pushes the loss ratio to 1, so the claim approaches the whole exposure
    assert trained_model.predict(10_000) == pytest.approx(EXPOSURE_YM, rel=1e-6)


def test_objective_rejects_an_inverted_curve(trained_model):
    prefecture_df = make_prefecture_df([0, 34, 50, 64], [0.0, 0.05, 0.3, 0.7])
    args = (prefecture_df["capital_max_wind_kt"], prefecture_df["loss_ratio"])

    # At or below VONSET the curve inverts, so the search must never accept it
    assert trained_model._vhalf_objective(np.array([VONSET]), *args) == np.inf
    assert np.isfinite(trained_model._vhalf_objective(np.array([VONSET + 1]), *args))


def test_zero_wind_rows_do_not_move_a_valid_fit():
    windy_only = PrefectureModel(power=POWER)
    windy_only.train(make_prefecture_df([34, 50, 64], [0.05, 0.3, 0.7]))
    with_zero_rows = PrefectureModel(power=POWER)
    with_zero_rows.train(make_prefecture_df([0, 0, 0, 34, 50, 64], [0.0, 0.0, 0.0, 0.05, 0.3, 0.7]))

    # A valid curve is 0 at 0 kt, matching a zero claim, so those rows add a constant and leave the best Vhalf where it was
    assert with_zero_rows.vhalf == pytest.approx(windy_only.vhalf, abs=0.01)


def test_upper_band_inversion_is_warned(caplog):
    # High loss ratios at 34 kt fit a Vhalf so low that shifting it down for the upper band inverts that curve
    model = PrefectureModel(power=POWER)

    with caplog.at_level(logging.WARNING, logger="pipeline.models.prefecture_model"):
        model.train(make_prefecture_df([34, 34, 34], [0.2, 0.3, 0.4]))

    assert VONSET < model.vhalf <= VONSET - VHALF_SHIFT_UPPER
    assert "upper band" in caplog.text


def test_band_brackets_central_estimate(trained_model):
    capital_max_wind_kt = 50
    assert (
        trained_model.predict(capital_max_wind_kt, "lower")
        <= trained_model.predict(capital_max_wind_kt, "main")
        <= trained_model.predict(capital_max_wind_kt, "upper")
    )
