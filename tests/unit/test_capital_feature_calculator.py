# tests/unit/test_capital_feature_calculator.py
"""Unit tests for ``CapitalFeatureCalculator`` on a synthetic track and nested wind footprints."""
import pandas as pd
import pytest
from shapely.geometry import MultiPolygon, Point, box

from pipeline.calculators import CapitalFeatureCalculator

# Tokyo's capital sits at (35.68, 139.76); Niigata's at (37.92, 139.04), ~2.2 degrees of latitude further north


@pytest.fixture
def calculator():
    return CapitalFeatureCalculator()


def test_distance_is_zero_for_a_capital_on_the_track(calculator):
    # A due-east track along Tokyo's latitude, passing through its capital mid-segment
    df_interpolated = pd.DataFrame({"atcf_id": ["WP012099"] * 2, "geometry": [Point(139.0, 35.68), Point(140.5, 35.68)]})

    distance_df = calculator.compute_distance_to_track(df_interpolated).set_index("prefecture_eng")

    assert distance_df.loc["Tokyo", "ge_distance_to_trajectory_km"] == pytest.approx(0, abs=1e-6)
    # Niigata is ~2.2 degrees north of the track (~250 km), well clear of it
    assert 200 < distance_df.loc["Niigata", "ge_distance_to_trajectory_km"] < 300


@pytest.fixture
def nested_swath_row():
    """Nested square footprints in (lon, lat): 64 kt inside 50 kt inside 34 kt, all centred on (140, 35)."""
    return pd.Series({
        "atcf_id": "WP012099",
        "wind_swath_34": box(137, 32, 143, 38),
        "wind_swath_50": box(138, 33, 142, 37),
        "wind_swath_64": box(139, 34, 141, 36),
    })


@pytest.mark.parametrize(
    ("coords", "expected_kt"),
    [
        ((35.0, 140.0), 64),   # centre: inside every footprint
        ((36.5, 140.0), 50),   # inside 50 kt and 34 kt only
        ((37.5, 140.0), 34),   # inside 34 kt only
        ((40.0, 140.0), None), # outside every footprint
    ],
)
def test_highest_wind_swath_takes_the_strongest_containing_band(calculator, nested_swath_row, coords, expected_kt):
    assert calculator._highest_wind_swath(nested_swath_row, coords) == expected_kt


def test_highest_wind_swath_handles_disjoint_footprints(calculator):
    # The storm dropped below 34 kt and recovered, leaving two separate 34 kt footprints
    swath_row = pd.Series({"wind_swath_34": MultiPolygon([box(130, 30, 131, 31), box(140, 35, 141, 36)])})

    assert calculator._highest_wind_swath(swath_row, coords=(35.5, 140.5)) == 34
    assert calculator._highest_wind_swath(swath_row, coords=(33.0, 135.0)) is None
