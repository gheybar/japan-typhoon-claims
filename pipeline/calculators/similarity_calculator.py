# pipeline/calculators/similarity_calculator.py
import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)

# Number of the target storm's closest prefectures (by distance to its path) that define the comparison set
# 5 is enough to describe where the storm struck, few enough to stay local to its path
# For instance, at 10 the set reaches 150-320 km inland for storms that only brush the coast, diluting the comparison
DEFAULT_TOP_N_PREFECTURES = 5

class SimilarityCalculator:
    """
    Rank historical typhoons by how closely they resemble the target storm, judged on the prefectures the
    target storm passes closest to.

    The **target storm** is whichever storm the user retrieved by ATCF ID — a live or past storm (possibly
    one of the historical typhoons being ranked), on whichever of its tracks the user chose: either can
    have a best track, a forecast track or both.

    The question is **"which past storms treated these prefectures the way the target storm does?"** The target
    storm's ``top_n_prefectures`` closest prefectures — by ``ge_distance_to_trajectory_km`` — form a fixed
    **comparison set**. Every historical typhoon is then described over that **same** set: how close its
    track passed to those capitals on average, and how strong its wind was there on average. Two signals
    come out of that, each a 0-100% score:

    - ``wind_similarity_pct`` — mean ``capital_max_wind_kt`` over the comparison set.
    - ``distance_similarity_pct`` — mean ``ge_distance_to_trajectory_km`` over the comparison set.

    The user's two slider weights then blend them into ``weighted_similarity_pct``, which ranks the analogues.

    Why the **same** prefectures on both sides: averaging the target storm over its closest prefectures but a
    historical storm over all of its prefectures would compare a near-miss average with a whole-country
    average. Every historical mean would be larger, and the ranking would collapse to "whichever storm
    passed closest to Japan overall" — the same analogues for every target storm. For the same reason the
    historical side needs **all 47 prefectures for every storm**: a storm with no claims in a prefecture
    still passed it with some wind, at some distance. ``ClaimsLoader`` supplies that full grid, and this class
    ranks only the typhoons with GeoEngine features — a typhoon GeoEngine returned no
    track for has nothing to compare (8 of 64 today: the five 2011 storms, Songda and Talas 2022, and Sepat
    2019, which has no ATCF ID).

    Caveat worth knowing: the percentages are **relative to the pool**, not absolute. 100% means an identical
    mean; 0% means the largest gap among the historical storms being ranked — so the worst match always
    scores 0%, and adding or removing a storm rescales every score. Read them as a ranking, not as "x% alike".

    Terminology follows ``CapitalFeatureCalculator``: both signals are **capital-point** features, measured at
    each prefecture's capital.

    Parameters
    ----------
    top_n_prefectures : int
        Size of the comparison set — the target storm's closest prefectures (default 5).

    Usage
    -----
    >>> calculator = SimilarityCalculator()
    >>> similarity_df = calculator.compute(feature_df, claims_panel, weight_dict={"wind": 5, "distance": 5})

    Workflow
    --------
    1. Drop the historical typhoons without GeoEngine features.
    2. Take the target storm's ``top_n_prefectures`` closest prefectures as the comparison set, and average its
       capital max wind and distance over them.
    3. Restrict the historical panel to the same prefectures (dropping the target storm itself, if it is
       one of them), and average each typhoon's capital max wind and distance over them.
    4. Score each signal 0-100% against the target storm's mean, relative to the largest gap in the pool.
    5. Blend the two scores with the user's weights and sort descending.

    Returns
    -------
    pd.DataFrame
        ``compute()`` returns one row per historical typhoon with ``typhoon_num``, ``typhoon_name``, the two
        comparison-set means, ``wind_similarity_pct``, ``distance_similarity_pct`` and
        ``weighted_similarity_pct``, sorted descending by the weighted score.
    """
    def __init__(self, top_n_prefectures=DEFAULT_TOP_N_PREFECTURES):
        self.top_n_prefectures = top_n_prefectures

    def compute(self, target_feature_df, claims_panel, weight_dict):
        """
        Rank the historical typhoons by similarity to the target storm over its closest prefectures.

        Parameters
        ----------
        target_feature_df : pd.DataFrame
            The target storm's per-prefecture ``feature_df`` from ``GeoEngineFeatureBuilder.build_features`` —
            47 rows with ``prefecture_eng``, ``atcf_id``, ``capital_max_wind_kt`` (0 where the capital sits outside
            every wind band threshold's lifetime footprint) and ``ge_distance_to_trajectory_km``.
        claims_panel : pd.DataFrame
            The full claims panel (``estimation_workflow.load_claims_panel``) — all 47 prefectures of every
            historical typhoon, with ``atcf_id``, ``typhoon_num``, ``typhoon_name``, ``prefecture_eng``,
            ``capital_max_wind_kt`` and ``ge_distance_to_trajectory_km`` (both NaN for typhoons GeoEngine returned
            no track for, which this method drops itself).
        weight_dict : dict
            ``{"wind": float, "distance": float}`` — relative weight of each signal (the app's two sliders).
            Both zero falls back to equal weighting.

        Returns
        -------
        pd.DataFrame
            One row per historical typhoon: ``atcf_id``, ``typhoon_num``, ``typhoon_name``,
            ``historical_mean_wind``, ``historical_mean_distance``, ``wind_similarity_pct``,
            ``distance_similarity_pct`` and ``weighted_similarity_pct``, sorted descending by the weighted score.
        """
        # Effectively keep only the historical typhoons with populated GeoEngine features
        # A typhoon GeoEngine returned no track for (e.g. the 2011 storms, or one without an ATCF ID) has NaN wind and
        # distance on every row (prefecture), so it has nothing to compare against
        # Recall that for a given typhoon, even prefecture capitals that lie outside every wind band threshold's lifetime footprint score 0 kt
        ranking_panel = claims_panel[claims_panel["capital_max_wind_kt"].notna()]

        # Identify the target storm's closest prefectures to its path - the comparison set every historical typhoon is judged on
        closest_prefectures_df = target_feature_df.nsmallest(self.top_n_prefectures, "ge_distance_to_trajectory_km")
        # Store the closest prefectures as a list
        closest_prefecture_lst = closest_prefectures_df["prefecture_eng"].tolist()
        # Average the highest wind band threshold and shortest distance relative to the target storm over the comparison set (its closest prefectures)
        target_mean_wind = closest_prefectures_df["capital_max_wind_kt"].mean()
        target_mean_distance = closest_prefectures_df["ge_distance_to_trajectory_km"].mean()

        # Restrict the historical panel to the comparison set, so both sides are averaged over the same prefecture capitals
        # If the target storm is itself in the historical panel (e.g. a past storm retrieved by its ATCF ID), drop it so it can't rank as its own analogue
        comparison_df = ranking_panel[
            ranking_panel["prefecture_eng"].isin(closest_prefecture_lst)
            & (ranking_panel["atcf_id"] != target_feature_df["atcf_id"].iloc[0])
        ]
        # For each historical typhoon, average the highest wind band threshold and shortest distance over the comparison set
        by_typhoon_df = (
            comparison_df.groupby("atcf_id")
            .agg(
                typhoon_num=("typhoon_num", "first"),
                typhoon_name=("typhoon_name", "first"),
                historical_mean_wind=("capital_max_wind_kt", "mean"),
                historical_mean_distance=("ge_distance_to_trajectory_km", "mean")
            )
            .reset_index()
        )

        # Score each signal 0-100% by how close each historical typhoon's mean sits to the target storm's mean
        by_typhoon_df["wind_similarity_pct"] = self._similarity_pct(
            historical_mean_series=by_typhoon_df["historical_mean_wind"],
            target_mean=target_mean_wind
        )
        by_typhoon_df["distance_similarity_pct"] = self._similarity_pct(
            historical_mean_series=by_typhoon_df["historical_mean_distance"],
            target_mean=target_mean_distance
        )

        weight_lst = [weight_dict["wind"], weight_dict["distance"]]
        # If the user sets both weights to zero, fall back to equal weighting rather than raising an error
        if not sum(weight_lst):
            weight_lst = [1, 1]
        # Otherwise, calculate the weighted similarity using the user's specified weights
        by_typhoon_df["weighted_similarity_pct"] = np.average(
            by_typhoon_df[["wind_similarity_pct", "distance_similarity_pct"]], weights=weight_lst, axis=1
        )

        # Rank the historical typhoons from most to least similar relative to the target storm
        similarity_df = by_typhoon_df.sort_values("weighted_similarity_pct", ascending=False).reset_index(drop=True)

        return similarity_df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _similarity_pct(self, historical_mean_series, target_mean):
        """
        Scale the gap between each historical typhoon's mean and the target storm's mean onto a 0-100% score.

        Called once per signal, so "mean" is always one of two capital-point averages over the comparison set
        (the target storm's closest prefectures):

        - **wind** — the average ``capital_max_wind_kt``: per capital, the highest wind band threshold whose lifetime
          footprint contains it (kt, 0 outside every band), averaged across the comparison set.
        - **distance** — the average ``ge_distance_to_trajectory_km``: per capital, the shortest distance to the
          storm's path (km), averaged across the comparison set.

        Dividing each gap by the largest gap in the pool is also what makes the two signals unit-free, so a
        kt-based and a km-based score can be blended by the user's weights.

        Parameters
        ----------
        historical_mean_series : pd.Series
            One comparison-set mean per historical typhoon — either ``historical_mean_wind`` or
            ``historical_mean_distance``.
        target_mean : float
            The target storm's mean of the same quantity over the same comparison set — ``target_mean_wind`` or
            ``target_mean_distance``.

        Returns
        -------
        pd.Series
            100% where the gap is zero, falling linearly to 0% at the largest gap in the pool. If every
            historical mean equals the target value (no gap anywhere), every typhoon scores 100%.
        """
        # Measure each historical typhoon's absolute gap to the target storm, and the largest gap in the pool
        gap = (historical_mean_series - target_mean).abs()
        max_gap = gap.max()
        # If there is no gap anywhere, every typhoon is an identical match (and dividing by zero would fail)
        if not max_gap:
            return pd.Series(100.0, index=gap.index)
        # Otherwise compute the similarity percentage based on the relative gap
        similarity_pct = 100 - (gap / max_gap * 100)

        return similarity_pct
