# tests/acceptance/test_loss_cost_skill.py
"""
T2 - Loss Cost held-out skill.

``holdout_df`` holds each typhoon's national total predicted by a model fitted without it. Band coverage and
log-correlation are diagnostics (coverage is ~80% by construction in-sample for the 10th-90th band), so they are not asserted.
"""
import pytest

pytestmark = pytest.mark.acceptance

AGGREGATE_BIAS_RANGE = (0.8, 1.25)
TOP_N_EVENTS = 15
MAX_TOP_N_MEDIAN_APE = 0.60


@pytest.fixture(scope="module")
def holdout_df(model_dict):
    return model_dict["loss_cost"].holdout_df.sort_values("actual_ym", ascending=False).reset_index(drop=True)


def test_aggregate_bias_within_range(holdout_df):
    aggregate_bias = holdout_df["predicted_ym"].sum() / holdout_df["actual_ym"].sum()
    assert AGGREGATE_BIAS_RANGE[0] <= aggregate_bias <= AGGREGATE_BIAS_RANGE[1]


def test_largest_events_median_error(holdout_df):
    # The largest events drive national totals and earnings, so they carry the skill threshold
    top_n_median_ape = (holdout_df.head(TOP_N_EVENTS)["ratio"] - 1).abs().median()
    assert top_n_median_ape <= MAX_TOP_N_MEDIAN_APE
