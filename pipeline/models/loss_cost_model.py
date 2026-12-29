# pipeline/models/loss_cost_model.py
import numpy as np
import pandas as pd
from scipy.special import xlogy
import itertools
import logging
from pipeline.setup import PREFECTURE_META
from pipeline.utils import emanuel_curve

logger = logging.getLogger(__name__)

# Shape of the Emanuel (2011) damage curve, whose value is the damage index f(v) = vn^p / (1 + vn^p), where vn = max((v - vonset) / (vhalf - vonset), 0)
# (see emanuel_curve): Damage index equals 0 at or below vonset, 0.5 at vhalf, rises towards 1 as the wind speed keeps rising

# Wind speed (kt) at or below which the damage curve is 0 by construction, and above which it becomes positive and rises towards 1
# The same value is used in the grid search over vhalf and to produce a damage index for a given capital_max_wind_kt

# vonset shapes the whole curve, pivoting it around a given vhalf (where the damage index is 0.5 whatever the onset wind)
# A lower onset wind band threshold raises the curve below vhalf (losses start building sooner) and lowers it above vhalf (losses climb more slowly)
# Vice versa for a higher onset wind band threshold

# Fixed at 0 so every prefecture capital a typhoon reached sits above it, whatever the lowest published wind band threshold is (34 kt today, but could be lower in the future)
# While it is 0, "at or below the onset wind" and "0 kt" are the same rows, so the rest of this file says 0 kt for them (zero_wind_panel included)
VONSET = 0

# Candidate values of vhalf (kt) for the grid search - vhalf is where the curve reaches 0.5
# A lower vhalf saturates sooner (higher claims); a higher vhalf saturates later (lower claims)
VHALF_GRID = list(range(50, 201, 10))

# Candidate values of p (the steepness exponent) for the grid search - p sets how sharply the curve rises around vhalf
# A higher p keeps the curve lower below vhalf and steeper through it; a lower p spreads the rise over a wider range of wind speeds
POWER_GRID = [1, 2, 3, 4, 5, 6, 7]

# Distance unit (km) of the near-miss term's distance-decay term, so κ is the change in the log expected claim per head per 100 km from the typhoon's track
DISTANCE_SCALE_KM = 100

# Percentiles of the held-out predicted/actual national-claims ratio that bound the band, per size group
# 10th-90th is an 80% interval: the upper bound divides the central estimate by the 10th percentile ratio, the lower bound by the 90th
BAND_QUANTILES = (0.10, 0.90)

# Convergence controls for the iteratively reweighted least squares (IRLS) solve of the Poisson pseudo-likelihood
PPML_MAX_ITER = 100
PPML_TOL = 1e-9

class LossCostModel:
    """
    National loss-cost model — one Emanuel (2011) damage curve, fitted to GIAJ-scaled
    claims with prefecture population as the exposure, plus a near-miss term for the
    prefectures no wind band reached.

    Models each prefecture's expected claim value with one log-linear equation::

        log E[claim / population] = α + β·W·log f(v) + δ·Z + κ·Z·d/100 + λ·Z·log(1 + n)

    so ``E[claim] = population × exp(right-hand side)``. ``v`` is the capital's maximum wind,
    ``d`` its distance to the track (km) and ``n`` the number of the storm's capitals a wind band
    reached. ``W`` is 1 where ``v`` is above the onset wind and 0 otherwise, and ``Z = 1 − W``, so
    each regressor applies only where its switch is on (``W·log f`` is taken as 0 where ``W`` is
    0, since ``f`` is 0 there). It reads as two parts:

    - a capital above the onset wind (``W = 1``) gets ``population × e^α · f(v)^β``, the wind
      curve scaled by population;
    - a capital at or below it (``Z = 1``) gets ``population × e^(α+δ) · e^(κ·d/100) · (1+n)^λ``,
      the near-miss term scaled by population.

    ``f`` is the saturating Emanuel damage curve, and its value — the **damage
    index**, between 0 and 1 — is a relative measure of the wind's damage potential: ``β`` and
    ``α`` turn it into a claim per head, so it isn't itself a share of value destroyed. That claim
    per head, ``e^α · f(v)^β``, is the **wind curve**: one national function of wind, scaled by each
    prefecture's population to give its expected claim value. The damage-curve shape (``vhalf``,
    ``p``) is chosen by grid search, with the onset wind ``vonset`` fixed at ``VONSET`` = 0 kt;
    the five coefficients are fitted together by **Poisson pseudo-maximum likelihood** (PPML)
    with ``log(population)`` as a fixed offset. One curve serves all 47 prefectures: on the
    Dec 2026 panel, per-prefecture effects did not improve on it out of sample.

    Why PPML rather than least squares on log claims: PPML estimates the conditional
    **mean** claim directly, so prefecture predictions can be summed to a national total
    without a retransformation factor. The log-OLS alternative needs Duan's smearing
    factor to convert back, and a single smearing factor is biased here because the
    log-scale error shrinks as wind rises (on the Dec 2026 panel it would be ~7.7 at 0 kt but
    ~2.1 at 50-63 kt).

    Same ``predict_to_df`` contract as ``JapanModel``, so the two are interchangeable at
    ``estimation_workflow.estimate_storm``.

    Two behaviours worth knowing:

    - **Near-miss term for 0 kt prefectures.** A capital outside every wind band still sees
      weaker wind, and often rain, that the wind bands don't record — near-track 0 kt capitals
      claim most of the time. Their expected claim value falls with distance from the track (the
      distance-decay term, ``κ·d/100``) and rises with the storm's footprint (the
      capitals-reached term, ``λ·log(1 + n)``), so a near miss by a large storm is predicted far
      above a distant brush with a weak one. Both inputs come from GeoEngine features built by
      the same code for a forecast track, so the near-miss term works for a live storm; ``n``
      depends only on the real 34 kt swaths GeoEngine publishes on forecasts. It cannot tell
      which 0 kt prefectures will claim, so it spreads the expected claim value across all of them.
      It applies to every prefecture at 0 kt, claimed or not: the unclaimed ones in the fit
      pull it down, so it is the expected claim value given distance and footprint, and across the
      training rows its predicted total matches the actual 0 kt claims. The near-miss columns
      are zero on the windy rows and ``log f(v)`` is zero on the 0 kt rows, so the two parts have
      separate score equations: the near-miss term leaves the wind curve's ``α``, ``β``,
      ``vhalf`` and ``p`` unchanged.
    - **The band is an out-of-sample interval, not a parameter sensitivity.** Each
      historical typhoon is held out in turn (damage-curve shape fixed from the full fit, the
      coefficients refitted), and its national expected claim value is predicted. The
      ``BAND_QUANTILES`` of predicted ÷ actual — taken separately for typhoons predicted below /
      above the median — set the national band for any new storm, including a live one. Prefecture
      rows share the national multipliers, so coverage is only meaningful nationally.

    Parameters
    ----------
    panel_df : pd.DataFrame
        Training panel from ``estimation_workflow.train_model``: one row per prefecture × typhoon with
        GeoEngine features, including the zero-claim rows GIROJ published nothing for, with
        ``prefecture_eng``, ``atcf_id``, ``typhoon_num``, ``typhoon_name``, ``capital_max_wind_kt``,
        ``ge_distance_to_trajectory_km``, ``claim_value`` (GIAJ-scaled, millions of yen) and
        ``population``. Every typhoon needs all 47 prefectures: the model fits every row (the wind
        curve on the rows a wind band reached, the near-miss term on the 0 kt rows) and counts each
        storm's capitals reached from them.

    Usage
    -----
    >>> model = LossCostModel(panel_df)
    >>> prediction_df = model.predict_to_df(target_feature_df)

    Workflow
    --------
    1. ``__init__`` — check every training row has an ATCF ID and every typhoon holds all 47
       prefectures, keep the windy rows for the model-fit chart and the 0 kt rows for the training
       log, then run steps 2–4 on every row.
    2. ``_fit_model()`` — grid-search the damage-curve shape (``vhalf``, ``p``): fit each candidate's
       five coefficients by PPML on every training row, then keep the candidate with the lowest
       Poisson deviance.
    3. ``_compute_holdout()`` — leave-one-typhoon-out national expected claim values vs national
       actual claim values, each typhoon predicted by ``_predict_claims()`` with coefficients
       refitted without it.
    4. ``_compute_band()`` — size-conditioned ``BAND_QUANTILES`` of the held-out predicted/actual
       ratios.
    5. ``predict_to_df()`` — each prefecture's central estimate (``_predict_claims()`` with the full
       fit) and band for a storm's feature frame.

    Returns
    -------
    pd.DataFrame
        ``predict_to_df()`` returns one row per prefecture with ``prefecture_eng``,
        ``capital_max_wind_kt``, ``ge_distance_to_trajectory_km``, ``main_ym`` (the central estimate:
        the expected claim value under the full fit) and ``upper_ym`` / ``lower_ym`` (the band), all
        ¥mn, sorted by ``main_ym`` descending, then ``prefecture_eng``.

    Raises
    ------
    ValueError
        If a training row has no ``atcf_id`` (named by its ``typhoon_num``), or a typhoon doesn't hold
        each of the 47 prefectures exactly once (named by its ATCF ID).
    """
    def __init__(self, panel_df):
        # Note that rows with NaN wind (and distance) are already excluded from the training panel in estimation_workflow.train_model
        # Those belong to historical typhoons without any populated GeoEngine features

        # groupby drops rows with a missing key, so a typhoon without an ATCF ID would escape the check below and the fit's grouping
        is_missing_atcf_id = panel_df["atcf_id"].isna()
        # If at least one prefecture-typhoon event row is missing an ATCF ID, raise a ValueError and name the list of typhoon numbers with missing ATCF IDs
        if is_missing_atcf_id.any():
            raise ValueError(
                f"LossCostModel needs an atcf_id for every training row; missing for {panel_df.loc[is_missing_atcf_id, 'typhoon_num'].unique().tolist()}"
            )

        # Split the prefecture-name series into one group per typhoon (identified by its ATCF ID), and check within each group
        # that the sorted list of prefecture names exactly matches the sorted list of all 47 prefectures from PREFECTURE_META
        # A missing, duplicate or unexpected prefecture name will fail the equality check for that typhoon and return False
        # Each typhoon's capitals-reached count is computed over its own rows, so every typhoon must hold each prefecture exactly once
        is_complete = panel_df.groupby("atcf_id")["prefecture_eng"].apply(lambda prefecture_eng: sorted(prefecture_eng) == sorted(PREFECTURE_META))
        # If at least one typhoon is incomplete and fails the equality check, raise a ValueError and name the list of incomplete typhoons by ATCF ID
        if not is_complete.all():
            incomplete_atcf_id_lst = is_complete.index[~is_complete].tolist()
            raise ValueError(
                f"LossCostModel needs every typhoon to hold each of the {len(PREFECTURE_META)} prefectures exactly once; "
                f"incomplete: {incomplete_atcf_id_lst}"
            )

        # Keep the prefecture-typhoon event rows with capital max wind above the onset wind speed, whose damage index is positive,
        # for the model-fit chart of the wind curve, and the rows at or below it (0 kt while VONSET is 0), whose damage index is 0
        # so log f(v) is undefined, for the training log's row count (a near-miss term chart is a possible future use)
        self.windy_panel = panel_df[panel_df["capital_max_wind_kt"] > VONSET]
        self.zero_wind_panel = panel_df[panel_df["capital_max_wind_kt"] <= VONSET]
        # Grid-search the damage-curve shape (vhalf, p): fit each candidate's five coefficients by PPML on every training row (the
        # wind curve on the windy rows, the near-miss term on the 0 kt rows), then keep the candidate with the lowest Poisson deviance
        self.vhalf, self.power, self.coef, self.deviance = self._fit_model(panel_df)
        # Predict each historical typhoon's national expected claim value from a model fitted without it, against its national
        # actual claim value; this runs after _fit_model, as it reuses the chosen damage-curve shape
        self.holdout_df = self._compute_holdout(panel_df)
        # Turn the held-out predicted/actual ratios into the size-conditioned band
        self.band_split_ym, self.band_ratio_quantiles = self._compute_band(self.holdout_df)

        # Unpack the five coefficients for the log expected claim per head (¥mn) equation
        alpha, beta, delta, kappa, lam = self.coef
        logger.info(
            f"Trained LossCostModel on {len(panel_df)} rows / {panel_df['atcf_id'].nunique()} typhoons "
            f"({len(self.windy_panel)} rows a wind band reached for the wind curve, "
            f"{len(self.zero_wind_panel)} rows at 0 kt for the near-miss term): "
            f"vonset={VONSET}, vhalf={self.vhalf}, p={self.power}, α={alpha:.3f}, β={beta:.3f}, "
            f"δ={delta:.3f}, κ={kappa:.3f}, λ={lam:.3f}, deviance={self.deviance:,.0f}"
        )

    def predict_to_df(self, target_feature_df):
        """
        Predict the target storm's prefecture-level claims, with the size-conditioned band from the held-out
        ratios (``_compute_band``).

        Parameters
        ----------
        target_feature_df : pd.DataFrame
            The target storm's per-prefecture ``feature_df`` from ``GeoEngineFeatureBuilder.build_features`` —
            47 rows with ``prefecture_eng``, ``atcf_id``, ``capital_max_wind_kt`` (0 where the capital sits outside
            every wind band threshold's lifetime footprint) and ``ge_distance_to_trajectory_km``.

        Returns
        -------
        pd.DataFrame
            One row per prefecture with ``prefecture_eng``, ``capital_max_wind_kt``, ``ge_distance_to_trajectory_km``
            and, all in ¥mn:

            - ``main_ym`` — the central estimate: the prefecture's expected claim value under the full fit;
            - ``upper_ym`` / ``lower_ym`` — the central estimate ÷ the size group's low / high ratio quantile.

            Summing the rows gives the storm's national central estimate and bounds. Sorted by ``main_ym``
            descending, then ``prefecture_eng``; the same columns as ``JapanModel.predict_to_df``.
        """
        # Retrieve the columns needed for prediction: atcf_id groups the storm's capitals-reached count and distance drives the
        # near-miss term; wind and distance are also shown in the results table
        prediction_df = target_feature_df[["prefecture_eng", "atcf_id", "capital_max_wind_kt", "ge_distance_to_trajectory_km"]].copy()
        # Make sure the distance is numeric, as in JapanModel: anything that isn't a number becomes NaN
        prediction_df["ge_distance_to_trajectory_km"] = pd.to_numeric(prediction_df["ge_distance_to_trajectory_km"], errors="coerce")
        # Each prefecture's central estimate: its expected claim value (¥mn) at the chosen candidate's damage-curve shape
        # (self.vhalf, self.power) and its full-panel fit (self.coef), both from all the training rows
        prediction_df["main_ym"] = self._predict_claims(prediction_df=prediction_df, coef=self.coef)

        # Pick the size group from the storm's national central estimate (its actual size is unknown)
        size_group = "large" if prediction_df["main_ym"].sum() >= self.band_split_ym else "small"
        # Retrieve the low/high ratio quantiles for that size group
        lower_ratio, upper_ratio = self.band_ratio_quantiles[size_group]
        # Divide every prefecture's central estimate by the group's ratio quantiles for its bounds (see _compute_band)
        prediction_df["upper_ym"] = prediction_df["main_ym"] / lower_ratio
        prediction_df["lower_ym"] = prediction_df["main_ym"] / upper_ratio

        # Sort by central estimate, largest first, breaking ties alphabetically so the order is deterministic
        prediction_df = prediction_df.sort_values(["main_ym", "prefecture_eng"], ascending=[False, True]).reset_index(drop=True)
        # Drop atcf_id so the output keeps the predict_to_df contract shared with JapanModel
        prediction_df = prediction_df.drop(columns="atcf_id")

        return prediction_df

    def curve(self, wind_range):
        """
        The wind curve — the expected claim per head (¥), ``e^α · f(v)^β`` — over ``wind_range``, for the model-fit
        chart.

        It is the class docstring's equation for a row a wind band reached: the 0 kt columns are 0 there, so ``δ``,
        ``κ`` and ``λ`` drop out and the log expected claim per head is ``α + β·log f(v)``, exponentiated here into
        the expected claim per head. The near-miss term depends on distance and the storm's capitals reached, not on
        wind, so it is not part of this curve.

        ``model_viz.generate_loss_cost_curve_plot`` draws it as a line over the rows a wind band reached, each
        plotted at its actual claim per head (¥, ``claim_value`` × 1e6 ÷ ``population``) against its
        ``capital_max_wind_kt``. The y-axis is logarithmic, so the line traces the log expected claim per head (shifted
        by the ¥mn → ¥ conversion), and the chart shows how the wind curve runs through the actual claims per head it
        was fitted to.

        Parameters
        ----------
        wind_range : np.ndarray
            Wind speeds (kt) to evaluate the wind curve at: the chart's x-axis grid (``model_viz`` uses 300 points
            from ``VONSET`` to 150 kt).

        Returns
        -------
        np.ndarray
            The wind curve's expected claim per head (¥) at each wind speed; NaN at or below the onset wind, where the
            wind curve doesn't apply. Rows there aren't predicted 0: the near-miss term gives them a positive expected
            claim, but it depends on distance and capitals reached, so it can't be drawn against wind.
        """
        # Mark the wind speeds above the onset wind speed, where the associated damage index is positive and log f(v) is defined,
        # as in _build_design_matrix
        is_windy = wind_range > VONSET
        # The log damage index at each wind speed, at the chosen candidate's damage curve (from full fit)
        # It stays 0 at wind speeds at or below the onset wind, where f(v) = 0 and log 0 is undefined, as in _build_design_matrix
        log_damage_index = np.zeros(len(wind_range))
        log_damage_index[is_windy] = np.log(emanuel_curve(v=wind_range[is_windy], vonset=VONSET, vhalf=self.vhalf, power=self.power))
        # Each wind speed's log expected claim per head (¥mn): α + β·log f(v), the class equation for a row a wind band reached
        # (at or below the onset wind speed this is just α, a placeholder that becomes NaN below, not a prediction)
        log_expected_claim_per_head = self.coef[0] + self.coef[1] * log_damage_index
        # Exponentiate into the expected claim per head and × 1e6 to turn ¥mn into ¥ per head, the unit of the chart's actual claims per head
        # At or below the onset wind speed the wind curve doesn't apply (those rows get the near-miss term, which isn't a function of wind),
        # so it's NaN there: undefined, not a prediction of zero claims, and left out of the line
        expected_claim_per_head = np.where(is_windy, np.exp(log_expected_claim_per_head) * 1e6, np.nan)

        return expected_claim_per_head

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _fit_model(self, panel_df):
        """
        Fit the model: for each candidate damage-curve shape (``vhalf``, ``p``), fit both regression
        parts by PPML — the wind curve on the windy rows and the near-miss term on the 0 kt rows — and
        keep the candidate whose fit has the lowest Poisson deviance. The onset wind stays fixed at
        ``VONSET``.

        A **candidate** is one (``vhalf``, ``p``) pair from ``VHALF_GRID`` × ``POWER_GRID`` — one
        damage-curve shape, 16 × 7 = 112 in all; each grid entry on its own is a **candidate value**.
        A candidate's **fit** is the five coefficients PPML fits with that shape on every row — ``α``
        and ``β`` turn the shape into a wind curve, ``δ``, ``κ`` and ``λ`` make up the near-miss term —
        scored by its Poisson deviance. The **chosen candidate** is the one whose fit has the lowest
        deviance; its coefficients become the model's. The Emanuel curve's two parameters are thus
        chosen by the grid search, not fitted by PPML.

        Every row (prefecture capital) a typhoon reached sits above the 0 kt onset wind, so ``log f(v)``
        is defined for all of them and every candidate's fit uses the same rows. The near-miss columns
        don't depend on the candidate, and their 0 kt indicator gives those rows their own intercept
        (``α + δ``), so the two parts don't interact despite the shared ``α``: the near-miss part of
        every candidate's fit, and its deviance, are the same. Choosing the lowest total deviance is
        therefore the same as choosing on the windy rows alone — the near-miss term never influences
        ``vhalf`` or ``p``.

        The onset wind isn't searched: nothing between 0 kt and the lowest wind band (34 kt today)
        is observed, so the data can't pin it down. On the Dec 2026 panel, a 0-30 kt grid picked 5 kt,
        within 0.03% of the deviance at 0 kt.

        The chosen candidate can land on the top candidate value of p. Below ``vhalf`` the damage curve
        is close to ``vn^p``, so ``log f(v) ≈ p·log vn`` and only ``β·p`` is pinned down; a larger ``p``
        only sharpens the bend at ``vhalf``, above which few rows sit. Widening the grid therefore moves
        ``p`` but barely the fit. On the Dec 2026 panel, the chosen candidate is ``vhalf`` 70 kt and ``p`` 7
        (the top of the grid), with ``β·p`` ≈ 7.0, and allowing ``p`` up to 30 improves the wind curve's
        Poisson deviance by 1.6% and raises the Hagibis estimate by 5%.

        Parameters
        ----------
        panel_df : pd.DataFrame
            Every training row, with ``atcf_id``, ``prefecture_eng``, ``capital_max_wind_kt``,
            ``ge_distance_to_trajectory_km``, ``claim_value`` and ``population``.

        Returns
        -------
        tuple[int, int, np.ndarray, float]
            ``(vhalf, power, coef, deviance)`` of the chosen candidate: ``vhalf`` (kt), ``p``, its fit's
            ``(α, β, δ, κ, λ)``, and its fit's Poisson deviance (the lowest across the candidates).

        Raises
        ------
        RuntimeError
            If PPML fails to converge for any candidate's fit (from ``_fit_ppml``); training stops
            rather than skipping it.
        """
        # Prepare what doesn't depend on the candidate once, before the grid search: each training row's regressor inputs, its
        # actual claim value (¥mn) and its log(population), the exposure offset
        capital_max_wind_kt, ge_distance_to_trajectory_km, capitals_reached = self._prepare_design_inputs(panel_df)
        actual_claim_value = panel_df["claim_value"].to_numpy()
        log_population = np.log(panel_df["population"].to_numpy())

        # Initialise best_fit to track the best candidate so far as (vhalf, power, coef, deviance); None until the first
        # candidate's fit is scored
        best_fit = None
        # Run a for loop for each candidate (vhalf, p) in VHALF_GRID × POWER_GRID, keeping the one whose fit has the lowest deviance
        for vhalf, power in itertools.product(VHALF_GRID, POWER_GRID):
            # Build the candidate's design matrix; only its W·log f(v) column changes between candidates
            design_matrix = self._build_design_matrix(capital_max_wind_kt, ge_distance_to_trajectory_km, capitals_reached, vhalf, power)
            # Fit the candidate's five coefficients (α, β, δ, κ, λ) by PPML
            coef = self._fit_ppml(design_matrix, actual_claim_value, log_population)
            # Each training row's expected claim value (¥mn) under the candidate's fit, scored against the actual claim values
            expected_claim_value = np.exp(log_population + design_matrix @ coef)
            deviance = self._poisson_deviance(actual_claim_value, expected_claim_value)
            # Keep the candidate if its fit has the lowest deviance so far; on an exact tie the earlier candidate in grid order stays
            if best_fit is None or deviance < best_fit[-1]:
                best_fit = (vhalf, power, coef, deviance)

        # Unpack the chosen candidate: its damage-curve shape (vhalf, p), its fit's five coefficients (α, β, δ, κ, λ) and
        # Poisson deviance (goodness-of-fit score)
        vhalf, power, coef, deviance = best_fit

        return vhalf, power, coef, deviance

    def _compute_holdout(self, panel_df):
        """
        Predict each historical typhoon's national expected claim value from a model fitted without it
        (leave-one-typhoon-out), to measure how well the model predicts a typhoon it hasn't seen.

        For each typhoon, the five coefficients are refitted by PPML on the other typhoons' rows, and its 47
        prefecture rows are predicted with them (``_predict_claims``) and summed to a national expected claim
        value. Its actual is the sum of all 47 rows' actual claim values, the 0 kt prefectures' included, since
        the near-miss term predicts those too.

        The held-out predictions are out-of-sample for the coefficients but not for the damage-curve shape: every
        fold keeps the chosen candidate's (``self.vhalf``, ``self.power``) from the full-panel grid search, which
        each held-out typhoon helped choose. Re-running the grid search per typhoon would multiply the PPML fits
        by the number of typhoons, and the shape barely moves the fit (see ``_fit_model``), so the shortcut is
        accepted.

        Parameters
        ----------
        panel_df : pd.DataFrame
            Every training row, as in ``_fit_model``, plus ``typhoon_name``.

        Returns
        -------
        pd.DataFrame
            One row per typhoon with ``atcf_id``, ``typhoon_name``, ``predicted_ym`` (its held-out national
            expected claim value, ¥mn), ``actual_ym`` (its national actual claim value, ¥mn) and ``ratio``
            (``predicted_ym`` ÷ ``actual_ym``).
        """
        # Prepare each training row's regressor inputs, its actual claim value (¥mn) and its log(population), the exposure offset
        capital_max_wind_kt, ge_distance_to_trajectory_km, capitals_reached = self._prepare_design_inputs(panel_df)
        actual_claim_value = panel_df["claim_value"].to_numpy()
        log_population = np.log(panel_df["population"].to_numpy())
        # Build the design matrix at the chosen candidate's damage-curve shape (self.vhalf, self.power) from the full-panel grid search
        design_matrix = self._build_design_matrix(capital_max_wind_kt, ge_distance_to_trajectory_km, capitals_reached, self.vhalf, self.power)
        # Each training row's ATCF ID, to select every row except the held-out typhoon's in each fold
        atcf_id_arr = panel_df["atcf_id"].to_numpy()

        # Initialise an empty list to hold each typhoon's held-out prediction dictionary
        holdout_dict_lst = []
        # Run a for loop for each historical typhoon, holding it out of the fit and predicting its national expected claim value
        for atcf_id, typhoon_df in panel_df.groupby("atcf_id"):
            # Create a boolean mask to select every training row except the held-out typhoon's 47 rows
            is_in_fold = atcf_id_arr != atcf_id
            # Refit the five coefficients (α, β, δ, κ, λ) by PPML on those rows only, keeping the chosen damage-curve shape
            fold_coef = self._fit_ppml(
                design_matrix=design_matrix[is_in_fold],
                actual_claim_value=actual_claim_value[is_in_fold],
                log_population=log_population[is_in_fold]
            )

            # Sum the held-out typhoon's prefecture-level expected claim values under the fold's coefficients, and also the actual claim values
            holdout_dict = {
                "atcf_id": atcf_id,
                "typhoon_name": typhoon_df["typhoon_name"].iloc[0],
                "predicted_ym": self._predict_claims(prediction_df=typhoon_df, coef=fold_coef).sum(),
                "actual_ym": typhoon_df["claim_value"].sum()
            }
            holdout_dict_lst.append(holdout_dict)

        holdout_df = pd.DataFrame(holdout_dict_lst)
        # Add a column of the held-out predicted ÷ actual national claim value ratio for each historical typhoon
        holdout_df["ratio"] = holdout_df["predicted_ym"] / holdout_df["actual_ym"]

        # Create a boolean mask for historical typhoons whose held-out predicted and actual national claim values
        # are both positive, then compute their log-correlation
        is_positive = (holdout_df["predicted_ym"] > 0) & (holdout_df["actual_ym"] > 0)
        log_corr = np.corrcoef(
            np.log(holdout_df.loc[is_positive, "predicted_ym"]), np.log(holdout_df.loc[is_positive, "actual_ym"])
        )[0, 1]
        # Total expected over total actual claim value across all typhoons: above 1 over-predicts overall
        aggregate_bias = holdout_df["predicted_ym"].sum() / holdout_df["actual_ym"].sum()
        logger.info(
            f"LossCostModel held-out national totals over {len(holdout_df)} typhoons: "
            f"log-correlation {log_corr:.3f}, aggregate predicted/actual {aggregate_bias:.2f}"
        )

        return holdout_df

    def _compute_band(self, holdout_df):
        """
        Size-conditioned ``BAND_QUANTILES`` of the held-out predicted/actual ratios: the range around a central
        estimate that a typhoon's actual national claim value has historically fallen in.

        The typhoons are split at the median held-out national expected claim value (``predicted_ym``) — never the
        actual, which a live typhoon's estimate cannot use — because the model over-predicts small typhoons far more
        than large ones, so one pooled pair of quantiles would be too wide for large typhoons. Each group holds half
        the typhoons, so its quantiles rest on few ratios (28 on the Dec 2026 panel) and the band is itself uncertain.

        A ratio is predicted ÷ actual, so a typhoon's actual = central estimate ÷ ratio: ``predict_to_df`` picks the
        group from the typhoon's national central estimate, then divides every prefecture's central estimate
        (``main_ym``) by the group's low ratio quantile for the upper bound and by its high one for the lower bound.
        The ratios are measured on national claim values, so the prefecture bounds are the national band scaled onto
        each prefecture and sum to the national bound.

        The band uses all the held-out ratios. ``BAND_QUANTILES`` is set wide to cover as many historical typhoons'
        actual national claim values as possible while staying plausible. On the Dec 2026 panel, scored strictly out
        of sample (each typhoon's band built from the other 55 typhoons' ratios), the 10th–90th band contained 42 of
        56, against 26 for a 25th–75th band.

        Parameters
        ----------
        holdout_df : pd.DataFrame
            ``_compute_holdout`` output.

        Returns
        -------
        tuple[float, dict]
            ``(band_split_ym, band_ratio_quantiles)``: the split point (¥mn, a held-out national expected claim
            value) and ``{"small": (lower_ratio, upper_ratio), "large": (lower_ratio, upper_ratio)}``.
        """
        # Split the historical typhoons at the median held-out national expected claim value (¥mn), never the actual
        band_split_ym = holdout_df["predicted_ym"].median()
        # Large typhoons sit at or above the split, the same rule predict_to_df uses to place a live typhoon
        is_large = holdout_df["predicted_ym"] >= band_split_ym

        # Initialise an empty dictionary to hold each size group's low/high ratio quantiles
        band_ratio_quantiles = {}
        # Run a for loop for each size group to store its ratio quantiles and log the band they give around the central estimate
        for size_group, group_df in [("small", holdout_df[~is_large]), ("large", holdout_df[is_large])]:
            lower_ratio, upper_ratio = np.quantile(group_df["ratio"], BAND_QUANTILES)
            band_ratio_quantiles[size_group] = (lower_ratio, upper_ratio)
            logger.info(
                f"LossCostModel {size_group}-event band ({len(group_df)} typhoons): "
                f"claims between {1 / upper_ratio:.2f}× and {1 / lower_ratio:.2f}× the central estimate"
            )

        return band_split_ym, band_ratio_quantiles

    def _predict_claims(self, prediction_df, coef):
        """
        Predict one storm's prefecture-level claims: the expected claim value (¥mn) for each of its 47
        prefecture rows, from the class docstring's equation with the given coefficients — the wind curve
        where the capital is above the onset wind, the near-miss term at or below it. The storm can be a
        live or chosen target storm (``predict_to_df``) or a held-out historical typhoon (``_compute_holdout``).

        Parameters
        ----------
        prediction_df : pd.DataFrame
            One storm's 47 prefecture rows with ``prefecture_eng``, ``atcf_id``, ``capital_max_wind_kt``
            and ``ge_distance_to_trajectory_km`` — ``predict_to_df``'s ``prediction_df`` for the target storm,
            or a held-out typhoon's rows in ``_compute_holdout``.
        coef : np.ndarray
            ``(α, β, δ, κ, λ)``: ``self.coef`` from the full fit on every training row (``predict_to_df``), or a
            held-out fold's, refitted without that typhoon (``_compute_holdout``). Either way the damage-curve
            shape is the chosen candidate's (``self.vhalf``, ``self.power``) from the full-panel grid search, so
            a held-out prediction is out-of-sample for the coefficients but not for the damage-curve's shape.

        Returns
        -------
        np.ndarray
            47 expected claim values (¥mn), one per prefecture, in the order of ``prediction_df``. Summing them
            gives the storm's national expected claim value, as ``_compute_holdout`` does; ``predict_to_df`` keeps
            them per prefecture.

        Raises
        ------
        ValueError
            If ``prediction_df`` doesn't hold each prefecture exactly once or doesn't carry one ATCF ID (the
            storm's capitals-reached count would be wrong).
        """
        # Check within the rows in prediction_df that the sorted list of prefecture names exactly matches the sorted list of all 47 prefectures from PREFECTURE_META
        # Raise a ValueError if there is any missing, duplicate or unexpected prefecture name
        if sorted(prediction_df["prefecture_eng"]) != sorted(PREFECTURE_META):
            raise ValueError("LossCostModel needs one row per prefecture to count the storm's capitals reached")
        # Check within the rows in prediction_df that they all carry one single ATCF ID
        # Raise a ValueError if any row is missing an ATCF ID or if there are multiple unique ATCF IDs
        if prediction_df["atcf_id"].isna().any() or prediction_df["atcf_id"].nunique() != 1:
            raise ValueError("LossCostModel needs the storm's rows to carry one ATCF ID to count its capitals reached")
        # The capitals-reached count is taken over the typhoon's own rows, grouped by ATCF ID, so they must be the full set of
        # prefectures, once each, all under one ATCF ID

        # Prepare the wind, distance and capitals-reached inputs exactly as the full fit and the held-out test do
        capital_max_wind_kt, ge_distance_to_trajectory_km, capitals_reached = self._prepare_design_inputs(panel_df=prediction_df)
        # Look up each prefecture's population from PREFECTURE_META (since a live storm's feature_df carries none), and take its log:
        # the exposure offset, as in the fit
        log_population = np.log(prediction_df["prefecture_eng"].map(
            lambda prefecture_eng: PREFECTURE_META[prefecture_eng]["population"]
        ).to_numpy())

        # Build the design matrix at the chosen candidate's damage-curve shape (self.vhalf, self.power), always from the full-panel
        # grid search; only coef differs between callers (the full fit, or a held-out fold's refit)
        design_matrix = self._build_design_matrix(capital_max_wind_kt, ge_distance_to_trajectory_km, capitals_reached, self.vhalf, self.power)
        # Each row's expected claim value (¥mn): log(population) plus its log expected claim per head, exponentiated
        expected_claim_value = np.exp(log_population + design_matrix @ coef)

        return expected_claim_value

    def _prepare_design_inputs(self, panel_df):
        """
        Prepare the wind, distance and capitals-reached arrays that ``_build_design_matrix`` turns into a
        candidate's design, for every row of one or more typhoons — the training panel, a held-out
        typhoon, or the target storm — so the fit, the held-out test and prediction build their
        inputs the same way. It relies on its callers for complete inputs:
        ``estimation_workflow.train_model`` drops rows without a wind, ``GeoEngineFeatureBuilder``
        fills a capital outside every footprint with 0 kt, and ``compute_distance_to_track`` measures
        every capital.

        Parameters
        ----------
        panel_df : pd.DataFrame
            Rows with ``atcf_id``, ``prefecture_eng``, ``capital_max_wind_kt`` and
            ``ge_distance_to_trajectory_km``.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            ``(capital_max_wind_kt, ge_distance_to_trajectory_km, capitals_reached)``, one value per row.
            ``ge_distance_to_trajectory_km`` is the distance (km), which windy rows don't use;
            ``capitals_reached`` is the row's typhoon's count of capitals a wind band reached
            (wind > 0).
        """
        capital_max_wind_kt = panel_df["capital_max_wind_kt"].to_numpy()
        ge_distance_to_trajectory_km = panel_df["ge_distance_to_trajectory_km"].to_numpy()

        # Count the number of prefecture capitals that each typhoon's weakest wind band threshold's lifetime footprint reached,
        # ie. rows with capital max wind > 0, lying inside the outermost, real 34 kt-footprint (for now)
        # Then broadcast the count to that typhoon's rows
        capitals_reached = (panel_df["capital_max_wind_kt"] > 0).groupby(panel_df["atcf_id"]).transform("sum").to_numpy()

        return capital_max_wind_kt, ge_distance_to_trajectory_km, capitals_reached

    def _build_design_matrix(self, capital_max_wind_kt, ge_distance_to_trajectory_km, capitals_reached, vhalf, power):
        """
        Build the design matrix for one candidate damage-curve shape (``vhalf``, ``p``): turn each
        prefecture × typhoon row's prepared values (from ``_prepare_design_inputs``) into the five
        regressors of the class docstring's equation, for PPML to fit (``_fit_model``) or for fitted
        coefficients to predict from (``_compute_holdout``, ``_predict_claims``, at the chosen
        candidate). It holds the regressors only: the claims and the ``log(population)`` offset go to
        ``_fit_ppml`` separately.

        Laid out as a table, it has one row per prefecture × typhoon and one column per coefficient,
        where each cell says how much of that coefficient applies to that row::

            column                1   2          3   4                                    5
            coefficient           α   β          δ   κ                                    λ
            windy row (W = 1)     1   log f(v)   0   0                                    0
            0 kt row (Z = 1)      1   0          1   ge_distance_to_trajectory_km / 100   log(1 + n)

        The 0s and 1s act as switches: a windy row only sees the wind curve (columns 1-2), a 0 kt row
        only the near-miss term (columns 1, 3-5), so one matrix carries both parts. A row times the
        coefficients is its log expected claim per head; adding ``log(population)`` (the offset) and
        taking ``exp`` gives its expected claim (¥mn).

        Built this way the model is linear in its coefficients on the log scale, so one PPML solve fits
        all five at once. ``log f(v)`` is set to 0 on the 0 kt rows rather than computed, since ``f`` is
        0 there and ``log 0`` is undefined. Only column 2 depends on the candidate, so ``_fit_model``
        rebuilds the matrix for each one while columns 1 and 3-5 stay the same.

        Parameters
        ----------
        capital_max_wind_kt : np.ndarray
            Capital max winds (kt).
        ge_distance_to_trajectory_km : np.ndarray
            Capital distance to the track (km); only read on the 0 kt rows.
        capitals_reached : np.ndarray
            The row's storm's count of capitals a wind band reached (wind > 0).
        vhalf : float
            Half-damage-index wind (kt) of the candidate.
        power : int
            Steepness exponent of the candidate.

        Returns
        -------
        np.ndarray
            ``(n_rows, 5)`` matrix — one row per input row (2,632 for the training panel, 47 for one
            storm) and one column per coefficient: ones (for ``α``), ``log f(v)`` (``β``), the 0 kt
            indicator (``δ``), its distance-decay term (``κ``) and its capitals-reached term (``λ``).
        """
        # The switches: W marks the rows with capital max wind above the onset wind speed (the wind curve's rows);
        # Z = 1 - W marks the rows at or below it (0 kt, the near-miss term's rows)
        is_windy = capital_max_wind_kt > VONSET
        is_zero_wind = ~is_windy

        # Column 1 (α): ones on every row, so α is the base level both parts share
        intercept_term = np.ones(len(capital_max_wind_kt))

        # Column 2 (β): the log damage index off this candidate's damage curve, on the windy rows only
        # It stays 0 on the 0 kt rows, where f(v) = 0 and log 0 is undefined, so β never touches them
        log_damage_index = np.zeros(len(capital_max_wind_kt))
        log_damage_index[is_windy] = np.log(emanuel_curve(v=capital_max_wind_kt[is_windy], vonset=VONSET, vhalf=vhalf, power=power))

        # Column 3 (δ): the 0 kt indicator Z as 1.0 / 0.0, giving the 0 kt rows their own intercept (α + δ)
        zero_wind_indicator = is_zero_wind.astype(float)

        # Columns 4 (κ) and 5 (λ): the near-miss term's distance-decay and capitals-reached terms, on the 0 kt rows only
        # np.where rather than multiplying by the indicator, so a NaN distance on a windy row (which doesn't use it) stays out
        distance_decay_term = np.where(is_zero_wind, ge_distance_to_trajectory_km / DISTANCE_SCALE_KM, 0.0)
        capitals_reached_term = np.where(is_zero_wind, np.log1p(capitals_reached), 0.0)

        # Stack the five columns in the order of the class docstring's equation
        design_matrix = np.column_stack([intercept_term, log_damage_index, zero_wind_indicator, distance_decay_term, capitals_reached_term])

        return design_matrix

    def _fit_ppml(self, design_matrix, actual_claim_value, log_population):
        """
        Poisson pseudo-maximum-likelihood coefficients by iteratively reweighted least squares.

        Only the mean specification ``E[actual_claim_value] = exp(log_population + design_matrix @ coef)``
        has to hold; the claims need not be Poisson (or integers) for the estimates to be consistent.

        Parameters
        ----------
        design_matrix : np.ndarray
            ``_build_design_matrix`` output.
        actual_claim_value : np.ndarray
            Actual claims (¥mn, GIAJ-scaled), one per training row.
        log_population : np.ndarray
            ``log(population)`` per row: the exposure offset, its coefficient fixed at 1.

        Returns
        -------
        np.ndarray
            The fitted ``(α, β, δ, κ, λ)``.

        Raises
        ------
        RuntimeError
            If IRLS fails to converge within ``PPML_MAX_ITER`` iterations.

        Notes
        -----
        **Start.** Every coefficient starts at 0 except the intercept, set to ``log(r)`` with ``r`` the pooled
        national claim per head (total actual claims ÷ total population), so the total expected claim value equals
        the total actual claim value. That matches the data in total only, not row by row, and the coefficients are
        still far from the fitted ones (IRLS re-solves all five, α included), but it is a data-scaled start where
        ``exp`` neither overflows nor vanishes.

        **Each round** takes the current coefficients (``coef``) and each row's expected claim value under them,
        builds a target for every row from those, the **working response**, and re-solves the five coefficients
        against those targets by weighted least squares.

        The natural target would be the log actual claim per head, ``log(actual_claim_value / population)``, but it
        can't be used: zero claims have ``log 0 = −∞``, and least squares on log claims fits the mean of the log
        claims rather than the log of the mean claim, so the expected claim values wouldn't add up to the actual
        totals. The working response instead linearises the log actual claim per head around the current
        coefficients. On the claim-value scale, ``log(actual_claim_value) ≈ log(expected_claim_value) +
        (actual_claim_value − expected_claim_value) / expected_claim_value``; subtracting ``log_population`` from both
        sides gives the per-head version, because the relative miss doesn't depend on population::

            working_response = design_matrix @ coef + (actual_claim_value − expected_claim_value) / expected_claim_value

        That is the current log expected claim per head plus the relative miss. A row that matches keeps its current
        value as its target, an under-predicted row raises it, and a zero-claim row lowers it by 1 (to e⁻¹ ≈ 37% of
        its expected claim value) rather than to −∞. The linearisation is only accurate near the current
        coefficients, so the loop rebuilds the targets around each new set of coefficients.

        **Weights.** Not every target is equally reliable: a row expected at ¥1mn can easily claim ¥0 or ¥3mn (a
        relative miss of −1 or +2), while one expected at ¥10bn lands proportionally close. Under the Poisson
        assumption a claim's variance equals its expected value, so the relative miss has variance
        ``1 / expected_claim_value``; weighting each row by its expected claim value (inverse-variance weighting) lets
        the reliable targets count more. The estimates stay consistent even if that variance assumption is wrong.

        **The regression.** The dependent variable is ``working_response`` and the independent variables are the five
        columns of ``design_matrix``, both per head, so ``log_population`` doesn't enter. Both the targets and the
        weights are computed from the current ``coef``, so within a round they are fixed numbers and the weighted sum
        of squares is a bowl-shaped quadratic in ``new_coef``::

            S(new_coef) = Σ rows  expected_claim_value × (working_response − design_matrix @ new_coef)²

        Its minimum is where the derivative with respect to every coefficient ``j`` is zero. By the chain rule (the
        derivative of row ``i``'s log expected claim per head under ``new_coef`` with respect to coefficient ``j`` is
        ``design_matrix[i, j]``), that gives
        one equation per coefficient, the normal equations ``Xᵀ W X · new_coef = Xᵀ W z``::

            Σ rows  w × design_matrix[:, j] × working_response  =  Σ rows  w × design_matrix[:, j] × (design_matrix @ new_coef)

        with ``w = expected_claim_value``: the weighted misses balance out against each regressor. These five linear
        equations are solved exactly by one ``np.linalg.solve``; each round is one Newton step on the Poisson
        likelihood.

        **Convergence.** At the fixed point ``new_coef = coef``, so the misses in the normal equations are the relative
        misses, the weights cancel, and the equations reduce to
        ``Σ design_matrix[:, j] × (actual_claim_value − expected_claim_value) = 0`` for every column ``j``: the PPML
        balance conditions, under which expected and actual claim values balance column by column. That is what
        makes the result the PPML estimate.
        """
        # Start every coefficient at 0: the damage index, the 0 kt indicator, the distance and the capitals reached have no
        # effect yet, so every training row starts from the same log claim per head
        coef = np.zeros(design_matrix.shape[1])
        # Set that common log claim per head (the intercept α) to log(r), where r = total actual claims ÷ total population over
        # all training rows, ie. the pooled national claim per head
        # Each row's first log expected claim per head is then log(r); adding its log(population) and taking exp gives population × r,
        # so the total expected claim value equals the total actual claim value by construction (a data-scaled start; see Notes)
        coef[0] = np.log(actual_claim_value.sum() / np.exp(log_population).sum())

        # Run the IRLS loop until the coefficients stop changing (or until PPML_MAX_ITER); each round is explained in Notes
        for _ in range(PPML_MAX_ITER):
            # Each training row's log expected claim value, and the expected claim value itself (¥mn), at the current coefficients
            # Recall in _build_design_matrix that a row times the coefficients is its log expected claim per head, so adding log(population) gives its log expected claim value
            log_expected_claim_value = log_population + design_matrix @ coef
            expected_claim_value = np.exp(log_expected_claim_value)
            # Each training row's target: its log expected claim per head under the current coefficients plus its relative miss,
            # which linearises its log actual claim per head so that even a row with zero actual claim has a finite target (see Notes)
            working_response = design_matrix @ coef + (actual_claim_value - expected_claim_value) / expected_claim_value
            # Weight each training row's regressor values by its expected claim value (inverse-variance weighting; see Notes):
            # scaling each row's column of the transposed design matrix gives Xᵀ W (5 × n_rows) without building the diagonal W
            weighted_design_matrix_t = design_matrix.T * expected_claim_value
            # Weighted least-square regressions of the working response (dependent) on the design matrix's five columns (independent):
            # solve the normal equations Xᵀ W X · new_coef = Xᵀ W z, re-solving all five coefficients, α included (see Notes)
            new_coef = np.linalg.solve(weighted_design_matrix_t @ design_matrix, weighted_design_matrix_t @ working_response)
            # Once the coefficients stop moving, the PPML balance conditions hold (see Notes)
            if np.max(np.abs(new_coef - coef)) < PPML_TOL:
                return new_coef
            # Otherwise, keep iterating with the new coefficients
            coef = new_coef

        raise RuntimeError(f"LossCostModel PPML failed to converge within {PPML_MAX_ITER} iterations")

    def _poisson_deviance(self, actual_claim_value, expected_claim_value):
        """
        Poisson deviance between actual and expected claim values — the objective PPML minimises, used in
        ``_fit_model`` to compare candidates' fits.

        ``deviance = 2 × Σ rows [actual_claim_value × log(actual_claim_value / expected_claim_value)
        − (actual_claim_value − expected_claim_value)]``

        Parameters
        ----------
        actual_claim_value : np.ndarray
            Actual claims (¥mn, GIAJ-scaled), one per training row.
        expected_claim_value : np.ndarray
            Expected claim values (¥mn) under a candidate's fit, one per training row; positive, as ``exp(...)``.

        Returns
        -------
        float
            The deviance: 0 only when every expected claim value equals its actual claim value, and lower is better.
            It is in ¥mn and grows with the number of rows, so it only compares fits on the same training rows.

        Notes
        -----
        Each row's term is never negative. For a small miss it is ≈ ``(actual − expected)² / expected``, the squared
        miss scaled by the expected claim value, so the same ¥ miss costs less on a large row: the inverse-variance
        logic of ``_fit_ppml``'s weights. A zero actual claim contributes ``2 × expected_claim_value`` (``xlogy``
        treats ``0 · log 0`` as 0). Its derivative with respect to coefficient ``j`` is
        ``−2 × Σ design_matrix[:, j] × (actual_claim_value − expected_claim_value)``, so its minimum is where the PPML
        balance conditions hold: the coefficients ``_fit_ppml`` returns minimise it within a candidate, which is why it
        also compares candidates.
        """
        # Sum each training row's deviance term; xlogy makes a zero actual claim's log term 0 rather than NaN
        deviance = 2 * np.sum(
            xlogy(actual_claim_value, actual_claim_value / expected_claim_value) - (actual_claim_value - expected_claim_value)
        )

        return deviance
