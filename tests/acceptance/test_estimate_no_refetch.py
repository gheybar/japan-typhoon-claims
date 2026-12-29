# tests/acceptance/test_estimate_no_refetch.py
"""T4 - after "Retrieve Data", estimating on any track x method never calls GeoEngine again."""
from unittest import mock

import pytest

from pipeline.io import GeoEngineFetcher
from pipeline.orchestrators import estimate_storm
from pipeline.orchestrators.estimation_workflow import ESTIMATION_METHODS, TRACK_TYPES

pytestmark = pytest.mark.acceptance


def test_estimate_storm_never_calls_geoengine(snapshot_dict, model_dict, claims_panel):
    # Stub a retrieve_storm result: both tracks carry the Hagibis snapshot features (the map frames aren't needed)
    track_data = {"feature_df": snapshot_dict["WP202019"]["feature_df"], "df_interpolated": None, "merged_swath_df": None}
    target_storm_dict = {"atcf_id": "WP202019", "storm_name": "Hagibis", "year": 2019, "track_dict": dict.fromkeys(TRACK_TYPES, track_data)}

    with (
        mock.patch.object(GeoEngineFetcher, "load_best") as load_best,
        mock.patch.object(GeoEngineFetcher, "load_forecast") as load_forecast,
    ):
        # Run a for loop for each track x method combination, as repeated "Estimate Claims" clicks would
        for track_type in TRACK_TYPES:
            for estimation_method in ESTIMATION_METHODS:
                estimate_storm(target_storm_dict, track_type, model_dict[estimation_method], estimation_method, claims_panel)

    load_best.assert_not_called()
    load_forecast.assert_not_called()
