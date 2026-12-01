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
# The same value is used to fit vhalf nationally and to produce a damage index for a given capital_max_wind_kt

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

# Distance unit (km) of the near-miss term's distance-decay term, so κ is the change in log claim per 100 km from the typhoon's track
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

    Models each prefecture's expected claim with one log-linear equation::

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
    prefecture's population to give its expected claim. The damage-curve shape (``vhalf``,
    ``p``) is chosen by grid search, with the onset wind ``vonset`` fixed at ``VONSET`` = 0 kt;
    the five coefficients are fitted together by **Poisson pseudo-maximum likelihood** (PPML)
    with ``log(population)`` as a fixed offset. One curve serves all 47 prefectures — out of
    sample, per-prefecture effects did not improve on it.

    Why PPML rather than least squares on log claims: PPML estimates the conditional
    **mean** claim directly, so prefecture predictions can be summed to a national total
    without a retransformation factor. The log-OLS alternative needs Duan's smearing
    factor to convert back, and a single smearing factor is biased here because the
    log-scale error shrinks as wind rises (it would be ~7.7 at 0 kt but ~2.1 at 50-63 kt).

    Same ``predict_to_df`` contract as ``JapanModel``, so the two are interchangeable at
    ``estimation_workflow.rescore_target_storm``.

    Two behaviours worth knowing:
    - **Near-miss term for 0 kt prefectures.** A capital outside every wind band still sees
      weaker wind, and often rain, that the wind bands don't record — near-track 0 kt capitals
      claim most of the time. Their expected claim falls with distance from the track (the
      distance-decay term, ``κ·d/100``) and rises with the storm's footprint (the
      capitals-reached term, ``λ·log(1 + n)``), so a near miss by a large storm is predicted far
      above a distant brush with a weak one. Both inputs come from GeoEngine features built by
      the same code for a forecast track, so the near-miss term works for a live storm; ``n``
      depends only on the real 34 kt swaths GeoEngine publishes on forecasts. It cannot tell
      which 0 kt prefectures will claim, so it spreads the expected claim across all of them.
      It applies to every prefecture at 0 kt, claimed or not: the unclaimed ones in the fit
      pull it down, so it is the expected claim given distance and footprint, and across the
      training rows its predicted total matches the actual 0 kt claims. The near-miss columns
      are zero on the windy rows and ``log f(v)`` is zero on the 0 kt rows, so the two parts have
      separate score equations: the near-miss term leaves the wind curve's ``α``, ``β``,
      ``vhalf`` and ``p`` unchanged.
    - **The band is an out-of-sample interval, not a parameter sensitivity.** Each
      historical typhoon is held out in turn (damage-curve shape fixed from the full fit, the
      coefficients refitted), and its national total is predicted. The 10th/90th percentiles
      of predicted ÷ actual — taken separately for events predicted below / above the
      median — set the national band for any new storm, including a live one. Prefecture
      rows share the national multipliers, so coverage is only meaningful nationally.

    Parameters
    ----------
    panel_df : pd.DataFrame
        Training panel from ``estimation_workflow.train_model``: one row per prefecture × typhoon with
        GeoEngine features, including the zero-claim rows GIROJ published nothing for, with
        ``prefecture_eng``, ``atcf_id``, ``typhoon_name``, ``capital_max_wind_kt``,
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
    1. ``__init__`` — check every typhoon holds all 47 prefectures, keep the windy and 0 kt rows
       for the model-fit charts, then run steps 2–4 on every row.
    2. ``_fit_model()`` — for each candidate damage-curve shape (``vhalf``, ``p``), fit both
       regression parts by PPML and keep the candidate whose fit has the lowest Poisson deviance.
    3. ``_compute_holdout()`` — leave-one-typhoon-out national predictions vs actuals.
    4. ``_compute_band()`` — size-conditioned 10th/90th percentiles of the held-out
       predicted/actual ratios.
    5. ``predict_to_df()`` — per-prefecture claims and band for a storm's feature frame.

    Returns
    -------
    pd.DataFrame
        ``predict_to_df()`` returns one row per prefecture with ``prefecture_eng``,
        ``capital_max_wind_kt``, ``ge_distance_to_trajectory_km``, ``main_ym``, ``upper_ym`` and
        ``lower_ym`` (all ¥mn), sorted by ``main_ym`` descending, then ``prefecture_eng``.
    """

    def __init__(self, panel_df):
        # Note that rows with NaN wind (and distance) are already excluded from the training panel in estimation_workflow.train_model
        # Those belong to historical typhoons without any populated GeoEngine features

        # groupby drops rows with a missing key, so a typhoon without an ATCF ID would escape the check below and the fit's grouping
        missing_atcf_id = panel_df["atcf_id"].isna()
        if missing_atcf_id.any():
            raise ValueError(
                f"LossCostModel needs an atcf_id for every training row; missing for {panel_df.loc[missing_atcf_id, 'typhoon_name'].unique().tolist()}"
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
        # so log f(v) is undefined, for the near-miss term's chart
        self.windy_panel = panel_df[panel_df["capital_max_wind_kt"] > VONSET]
        self.zero_wind_panel = panel_df[panel_df["capital_max_wind_kt"] <= VONSET]
        # Fit vhalf, p and the five coefficients on every row - the wind curve on the windy rows, the near-miss term on the 0 kt rows
        self.vhalf, self.power, self.coef = self._fit_model(panel_df)
        # Predict each historical typhoon's national total with it held out of the fit, against every row's claim
        self.holdout_df = self._compute_holdout(panel_df)
        # Turn the held-out predicted/actual ratios into the size-conditioned band
        self.band_split_ym, self.band_ratio_quantiles = self._compute_band(self.holdout_df)

        alpha, beta, delta, kappa, lam = self.coef
        logger.info(
            f"Trained LossCostModel on {len(panel_df)} rows / {panel_df['atcf_id'].nunique()} typhoons "
            f"({len(self.windy_panel)} rows a wind band reached for the wind curve, "
            f"{len(self.zero_wind_panel)} rows at 0 kt for the near-miss term): "
            f"vonset={VONSET}, vhalf={self.vhalf}, p={self.power}, α={alpha:.3f}, β={beta:.3f}, "
            f"δ={delta:.3f}, κ={kappa:.3f}, λ={lam:.3f}"
        )

    def predict_to_df(self, target_feature_df):
        """
        Predict per-prefecture claims (with the held-out band) for the target storm's feature frame.

        Parameters
        ----------
        target_feature_df : pd.DataFrame
            The target storm's per-prefecture ``feature_df`` from ``GeoEngineFeatureBuilder.build_features`` —
            47 rows with ``prefecture_eng``, ``atcf_id``, ``capital_max_wind_kt`` (0 where the capital sits outside
            every wind band threshold's lifetime footprint) and ``ge_distance_to_trajectory_km``.

        Returns
        -------
        pd.DataFrame
            One row per prefecture with ``prefecture_eng``, ``capital_max_wind_kt``,
            ``ge_distance_to_trajectory_km``, ``main_ym``, ``upper_ym`` and ``lower_ym`` (all ¥mn),
            sorted by ``main_ym`` descending, then ``prefecture_eng``.
        """
        # Retrieve the columns needed for prediction: atcf_id groups the storm's capitals-reached count, and distance drives the
        # near-miss term (and is also used for downstream sorting and joining)
        prediction_df = target_feature_df[["prefecture_eng", "atcf_id", "capital_max_wind_kt", "ge_distance_to_trajectory_km"]].copy()
        # Make sure the distance is numeric, as in JapanModel: anything that isn't a number becomes NaN
        prediction_df["ge_distance_to_trajectory_km"] = pd.to_numeric(prediction_df["ge_distance_to_trajectory_km"], errors="coerce")
        # Predict each prefecture's claim off the national model, scaled by its population
        prediction_df["main_ym"] = self._predict_claims(prediction_df, self.coef)

        # Pick the band from the size group the storm's own predicted national total falls in (its actual size is unknown)
        size_group = "large" if prediction_df["main_ym"].sum() >= self.band_split_ym else "small"
        lower_ratio, upper_ratio = self.band_ratio_quantiles[size_group]
        # The ratio is predicted ÷ actual, so actual = predicted ÷ ratio: the high ratio quantile bounds the claim from below
        prediction_df["upper_ym"] = prediction_df["main_ym"] / lower_ratio
        prediction_df["lower_ym"] = prediction_df["main_ym"] / upper_ratio

        # Sort by predicted claim, largest first, breaking ties alphabetically so the order is deterministic
        prediction_df = prediction_df.sort_values(["main_ym", "prefecture_eng"], ascending=[False, True]).reset_index(drop=True)
        # Drop atcf_id so the output keeps the predict_to_df contract shared with JapanModel
        prediction_df = prediction_df.drop(columns="atcf_id")

        return prediction_df

    def curve(self, wind_range):
        """
        Fitted mean loss cost (¥ per head) of the wind curve over ``wind_range``, for the model-fit chart.

        The near-miss term is a function of distance and the storm's footprint, not of wind,
        so it is not part of this curve.

        Parameters
        ----------
        wind_range : np.ndarray
            Wind speeds (knots).

        Returns
        -------
        np.ndarray
            Mean claim per head of population (¥); 0 where the curve is 0.
        """
        damage_index = emanuel_curve(wind_range, VONSET, self.vhalf, self.power)
        loss_cost = np.zeros_like(damage_index, dtype=float)
        # Evaluate the log-link only above the onset wind, as in _build_design_matrix (the curve is 0 at or below it and log 0 is undefined)
        is_windy = wind_range > VONSET
        loss_cost[is_windy] = np.exp(self.coef[0] + self.coef[1] * np.log(damage_index[is_windy])) * 1e6

        return loss_cost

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
        is observed, so the data can't pin it down — a 0-30 kt grid picked 5 kt, within 0.03% of
        the deviance at 0 kt.

        The chosen candidate lands on the top candidate value of p (7). Below ``vhalf`` the damage curve
        is close to ``vn^p``, so ``log f(v) ≈ p·log vn`` and only ``β·p`` (≈ 7.0) is pinned down; a larger ``p``
        only sharpens the bend at ``vhalf`` (70 kt), above which few rows sit. Widening the grid therefore
        moves ``p`` but barely the fit: allowing ``p`` up to 30 improves the wind curve's Poisson deviance
        by 1.6% and raises the Hagibis estimate by 5%.

        Parameters
        ----------
        panel_df : pd.DataFrame
            Every training row, with ``atcf_id``, ``prefecture_eng``, ``capital_max_wind_kt``,
            ``ge_distance_to_trajectory_km``, ``claim_value`` and ``population``.

        Returns
        -------
        tuple[int, int, np.ndarray]
            ``(vhalf, power, coef)`` of the chosen candidate: ``vhalf`` (kt), ``p``, and its fit's
            ``(α, β, δ, κ, λ)``.

        Raises
        ------
        RuntimeError
            If PPML fails to converge for any candidate's fit (from ``_fit_ppml``); training stops
            rather than skipping it.
        """
        capital_max_wind_kt, ge_distance_to_trajectory_km, capitals_reached = self._prepare_design_inputs(panel_df)
        claim = panel_df["claim_value"].to_numpy()
        offset = np.log(panel_df["population"].to_numpy())

        best_fit = None
        # Run a for loop for each of the 112 candidates (vhalf, p), keeping the one whose fit has the lowest deviance
        for vhalf, power in itertools.product(VHALF_GRID, POWER_GRID):
            design_matrix = self._build_design_matrix(capital_max_wind_kt, ge_distance_to_trajectory_km, capitals_reached, vhalf, power)
            coef = self._fit_ppml(design_matrix, claim, offset)
            deviance = self._poisson_deviance(claim, np.exp(design_matrix @ coef + offset))
            if best_fit is None or deviance < best_fit[0]:
                best_fit = (deviance, vhalf, power, coef)

        _, vhalf, power, coef = best_fit

        return vhalf, power, coef

    def _compute_holdout(self, panel_df):
        """
        Predict each historical typhoon's national total from a model fitted without it.

        The chosen damage-curve shape stays fixed at the full-panel choice; only the five coefficients are
        refitted per fold. Actuals sum **every** prefecture's claim for the typhoon, the 0 kt
        prefectures' included, which the near-miss term now predicts too.

        Parameters
        ----------
        panel_df : pd.DataFrame
            Every training row, as in ``_fit_model``, plus ``typhoon_name``.

        Returns
        -------
        pd.DataFrame
            One row per typhoon with ``atcf_id``, ``typhoon_name``, ``predicted_ym``,
            ``actual_ym`` and ``ratio`` (predicted ÷ actual).
        """
        capital_max_wind_kt, ge_distance_to_trajectory_km, capitals_reached = self._prepare_design_inputs(panel_df)
        design_matrix = self._build_design_matrix(capital_max_wind_kt, ge_distance_to_trajectory_km, capitals_reached, self.vhalf, self.power)
        claim = panel_df["claim_value"].to_numpy()
        offset = np.log(panel_df["population"].to_numpy())
        atcf_id_arr = panel_df["atcf_id"].to_numpy()

        holdout_dict_lst = []
        # Run a for loop for each historical typhoon, holding it out of the fit and predicting its national total
        for atcf_id, typhoon_df in panel_df.groupby("atcf_id"):
            in_fold = atcf_id_arr != atcf_id
            fold_coef = self._fit_ppml(design_matrix[in_fold], claim[in_fold], offset[in_fold])

            holdout_dict = {
                "atcf_id": atcf_id,
                "typhoon_name": typhoon_df["typhoon_name"].iloc[0],
                "predicted_ym": self._predict_claims(typhoon_df, fold_coef).sum(),
                "actual_ym": typhoon_df["claim_value"].sum(),
            }
            holdout_dict_lst.append(holdout_dict)

        holdout_df = pd.DataFrame(holdout_dict_lst)
        holdout_df["ratio"] = holdout_df["predicted_ym"] / holdout_df["actual_ym"]

        # Log the out-of-sample skill on national totals (internal diagnostics, not shown in the app)
        # The log-correlation skips any typhoon with a ¥0 prediction or actual, whose log is undefined
        positive = (holdout_df["predicted_ym"] > 0) & (holdout_df["actual_ym"] > 0)
        log_corr = np.corrcoef(
            np.log(holdout_df.loc[positive, "predicted_ym"]), np.log(holdout_df.loc[positive, "actual_ym"])
        )[0, 1]
        # Total predicted over total actual across all typhoons: above 1 over-predicts overall
        aggregate_bias = holdout_df["predicted_ym"].sum() / holdout_df["actual_ym"].sum()
        logger.info(
            f"LossCostModel held-out national totals over {len(holdout_df)} typhoons: "
            f"log-correlation {log_corr:.3f}, aggregate predicted/actual {aggregate_bias:.2f}"
        )

        return holdout_df

    def _compute_band(self, holdout_df):
        """
        Size-conditioned ``BAND_QUANTILES`` of the held-out predicted/actual ratios.

        Events are split at the median held-out *predicted* national total — never the
        actual, which the target storm's estimate cannot use — because the model over-predicts small
        events far more than large ones, so one pooled pair would be too wide for big storms.

        ``BAND_QUANTILES`` is 10th–90th to cover as many historical storms as possible while
        staying plausible. Scored strictly out of sample, with each storm's band built from the
        other 55 storms' ratios, it contained 42 of 56 storms' actual national totals, against 26
        for the previous 25th–75th band.

        Parameters
        ----------
        holdout_df : pd.DataFrame
            ``_compute_holdout`` output.

        Returns
        -------
        tuple[float, dict]
            ``(band_split_ym, band_ratio_quantiles)`` — the split point (¥mn) and
            ``{"small": (low, high), "large": (low, high)}`` ratio quantiles.
        """
        band_split_ym = holdout_df["predicted_ym"].median()
        is_large = holdout_df["predicted_ym"] >= band_split_ym

        band_ratio_quantiles = {}
        # Run a for loop for each size group to take its ratio quantiles and log the band they give around the central estimate
        for size_group, group_df in [("small", holdout_df[~is_large]), ("large", holdout_df[is_large])]:
            lower_ratio, upper_ratio = np.quantile(group_df["ratio"], BAND_QUANTILES)
            band_ratio_quantiles[size_group] = (lower_ratio, upper_ratio)
            logger.info(
                f"LossCostModel {size_group}-event band ({len(group_df)} typhoons): "
                f"claims between {1 / upper_ratio:.2f}× and {1 / lower_ratio:.2f}× the central estimate"
            )

        return band_split_ym, band_ratio_quantiles

    def _predict_claims(self, storm_df, coef):
        """
        Expected claim (¥mn) for each of one storm's prefecture rows, from the class docstring's
        equation with the given coefficients: the wind curve where the capital is above the onset
        wind, the near-miss term at or below it.

        Parameters
        ----------
        storm_df : pd.DataFrame
            One storm's 47 prefecture rows with ``prefecture_eng``, ``atcf_id``, ``capital_max_wind_kt``
            and ``ge_distance_to_trajectory_km`` — the target storm's ``prediction_df`` in ``predict_to_df``,
            or a held-out typhoon's rows in ``_compute_holdout``.
        coef : np.ndarray
            ``(α, β, δ, κ, λ)``, from the full fit or a held-out fold.

        Returns
        -------
        np.ndarray
            One expected claim per row, in the order of ``storm_df``.

        Raises
        ------
        ValueError
            If ``storm_df`` doesn't hold each prefecture exactly once or doesn't carry one ATCF ID (the
            storm's capitals-reached count would be wrong).
        """
        # The capitals-reached count is taken over the storm's own rows, grouped by ATCF ID, so they must be the full set of
        # prefectures, once each, all under one ATCF ID
        if sorted(storm_df["prefecture_eng"]) != sorted(PREFECTURE_META):
            raise ValueError("LossCostModel needs one row per prefecture to count the storm's capitals reached")
        if storm_df["atcf_id"].isna().any() or storm_df["atcf_id"].nunique() != 1:
            raise ValueError("LossCostModel needs the storm's rows to carry one ATCF ID to count its capitals reached")

        # Build the wind, distance and capitals-reached inputs exactly as the fit and the held-out test do
        capital_max_wind_kt, ge_distance_to_trajectory_km, capitals_reached = self._prepare_design_inputs(storm_df)
        population = storm_df["prefecture_eng"].map(
            lambda prefecture_eng: PREFECTURE_META[prefecture_eng]["population"]
        ).to_numpy()

        design_matrix = self._build_design_matrix(capital_max_wind_kt, ge_distance_to_trajectory_km, capitals_reached, self.vhalf, self.power)
        claims = population * np.exp(design_matrix @ coef)

        return claims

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

    def _fit_ppml(self, design_matrix, claim, offset):
        """
        Poisson pseudo-maximum-likelihood coefficients by iteratively reweighted least squares.

        Only the mean specification ``E[claim] = exp(design_matrix @ coef + offset)`` has to hold; the
        claims need not be Poisson (or integers) for the estimates to be consistent.

        Parameters
        ----------
        design_matrix : np.ndarray
            ``_build_design_matrix`` output.
        claim : np.ndarray
            Claims (¥mn), one per row.
        offset : np.ndarray
            ``log(population)`` per row — the fixed exposure offset.

        Returns
        -------
        np.ndarray
            The fitted ``(α, β, δ, κ, λ)``.

        Raises
        ------
        RuntimeError
            If IRLS fails to converge within ``PPML_MAX_ITER`` iterations.
        """
        coef = np.zeros(design_matrix.shape[1])
        # Start the intercept at the pooled claim rate so the first iteration begins near the data
        coef[0] = np.log(claim.sum() / np.exp(offset).sum())

        for _ in range(PPML_MAX_ITER):
            linear_predictor = design_matrix @ coef + offset
            mean_claim = np.exp(linear_predictor)
            working_response = linear_predictor - offset + (claim - mean_claim) / mean_claim
            weighted_design_matrix_t = design_matrix.T * mean_claim
            new_coef = np.linalg.solve(weighted_design_matrix_t @ design_matrix, weighted_design_matrix_t @ working_response)
            if np.max(np.abs(new_coef - coef)) < PPML_TOL:
                return new_coef
            coef = new_coef

        raise RuntimeError(f"LossCostModel PPML failed to converge within {PPML_MAX_ITER} iterations")

    @staticmethod
    def _poisson_deviance(claim, mean_claim):
        """
        Poisson deviance — the PPML objective used to compare candidates' fits in ``_fit_model``.

        Parameters
        ----------
        claim : np.ndarray
            Actual claims (¥mn).
        mean_claim : np.ndarray
            Fitted expected claims (¥mn), one per claim.

        Returns
        -------
        float
            The deviance: 0 only at a perfect fit, and lower is better. A zero claim contributes
            ``2 × mean_claim`` (``xlogy`` treats ``0 · log 0`` as 0).
        """
        return 2 * np.sum(xlogy(claim, claim / mean_claim) - (claim - mean_claim))
