# tests/unit/test_curve_utils.py
"""Unit tests for the Emanuel damage curve shared by both models."""
import numpy as np
import pytest

from pipeline.utils import emanuel_curve

VONSET = 10
VHALF = 100
POWER = 3


def test_curve_is_zero_at_or_below_onset():
    assert (emanuel_curve(np.array([0.0, 5.0, VONSET]), VONSET, VHALF, POWER) == 0).all()


def test_curve_is_half_at_vhalf():
    assert emanuel_curve(VHALF, VONSET, VHALF, POWER) == pytest.approx(0.5)


def test_curve_rises_and_stays_below_one():
    damage_fraction = emanuel_curve(np.arange(VONSET, 300.0), VONSET, VHALF, POWER)
    assert (np.diff(damage_fraction) > 0).all()
    assert (damage_fraction < 1).all()


def test_onset_pivots_the_curve_around_vhalf():
    # A lower onset wind lifts the curve below Vhalf and lowers it above, leaving Vhalf itself at 0.5
    wind_speed = np.array([40.0, VHALF, 150.0])
    low_onset, high_onset = emanuel_curve(wind_speed, 5, VHALF, POWER), emanuel_curve(wind_speed, 30, VHALF, POWER)
    assert low_onset[0] > high_onset[0]
    assert low_onset[1] == pytest.approx(high_onset[1])
    assert low_onset[2] < high_onset[2]
