# pipeline/orchestrators/estimation_workflow.py
import pandas as pd
import logging
from pipeline.setup import INSURER_PARAMS, RETENTION_RATE, TAX_RATE
from pipeline.io import ClaimsLoader
from pipeline.calculators import GeoEngineFeatureBuilder, SimilarityCalculator
from pipeline.models import JapanModel, LossCostModel

logger = logging.getLogger(__name__)

MODEL_POWER = 5
DEFAULT_SIMILARITY_WEIGHTS = {"wind": 1, "distance": 1}

# The two interchangeable claims models behind the app's method toggle; both honour the same predict_to_df contract
ESTIMATION_METHODS = ("loss_cost", "legacy")
# The two GeoEngine storm sources behind the app's track toggle: best-track (observed, matches the training
# features) and forecast-track (the latest model run, for a storm still active)
TRACK_TYPES = ("best", "forecast")

# The columns of ClaimsLoader's full claims_df that the app and both models actually use - the one history panel
# serves the historical sections, the similarity ranking and both models' training, so a column is added here only
# when a consumer needs it. atcf_id lets the similarity ranking drop the target storm from its own pool;
# has_giroj_row separates the rows GIROJ published claims for from the zero-claim rows ClaimsLoader adds so every event covers
# all 47 prefectures; exposure_ym and loss_ratio (the GDP-based target) are read by the Legacy model only, and population
# (Loss Cost's exposure) by the Loss Cost model only
PANEL_COLUMNS = [
    "prefecture_eng", "prefecture_jpn", "prefecture_num",
    "typhoon_num", "typhoon_name", "atcf_id", "has_giroj_row",
    "scaled_claim_value", "capital_max_wind_kt",
    "ge_distance_to_trajectory_km", "exposure_ym", "loss_ratio", "population",
]

def load_claims_panel():
    """
    Assemble the historical claims panel once, for the historical sections, similarity and training.

    Builds ClaimsLoader's full ``claims_df`` and keeps only ``PANEL_COLUMNS``, with
    ``scaled_claim_value`` renamed to ``claim_value`` (the GIAJ-scaled claim every consumer
    reads). The panel keeps every typhoon (no ``loss_ratio`` filter) and all 47 prefectures
    per typhoon, so the historical analyser, choropleth and similarity ranking see the whole
    record whichever method is selected. Consumers that need a subset apply it themselves:
    the historical analyser filters on ``has_giroj_row``, and the similarity ranking and both
    models' training drop typhoons without GeoEngine features.

    Parameters
    ----------
    None

    Returns
    -------
    pd.DataFrame
        ``history_panel`` — one row per prefecture × typhoon (47 per event) with
        ``PANEL_COLUMNS`` (``claim_value`` in place of ``scaled_claim_value``).
    """
    claims_df = ClaimsLoader().build_and_enrich_claims_panel()
    history_panel = claims_df[PANEL_COLUMNS].rename(columns={"scaled_claim_value": "claim_value"})

    logger.info(f"Loaded history panel with {len(history_panel)} rows and {history_panel['typhoon_num'].nunique()} typhoons")

    return history_panel

def train_model(estimation_method, history_panel, power=MODEL_POWER):
    """
    Fit one estimation method's model on the historical panel.

    Parameters
    ----------
    estimation_method : str
        ``"loss_cost"`` (``LossCostModel``) or ``"legacy"`` (``JapanModel``).
    history_panel : pd.DataFrame
        The history panel (from ``load_claims_panel``).
    power : int
        Curve steepness exponent passed to ``JapanModel`` (Legacy only).

    Returns
    -------
    JapanModel or LossCostModel
        The trained model.

    Notes
    -----
    - **Legacy** keeps every row with a wind feature, including the zero-claim rows
      ``ClaimsLoader`` adds where GIROJ published nothing for a prefecture, and fits GeoEngine
      ``capital_max_wind_kt`` to the GDP-based ``loss_ratio`` (from
      ``ClaimsLoader.compute_loss_ratio``). Those rows are evidence that a storm's wind brought
      no claims; leaving them out would fit only the storms that did, and lets a prefecture with
      claims mostly at 0 kt (Hokkaido) fit an inverted curve. Leave-one-typhoon-out, they leave
      the national metrics unchanged and cut the over-prediction in Iwate and Aomori by about half.
      It keeps the legacy tracker's per-prefecture curves, not its target: the tracker's
      hand-curated loss ratios are no longer used.
    - **Loss cost** gets the same rows and fits all of them: its wind curve on the rows a wind band
      reached, where the unpublished rows show that a windy capital can bring no claims, and a
      near-miss term on the 0 kt rows that falls with distance to the track and rises with the number
      of capitals the storm reached. Its held-out check therefore predicts every prefecture a live
      storm would, not only the ones GIROJ went on to publish.
    """
    if estimation_method == "legacy":
        # A prefecture GIROJ published nothing for has a claim and loss ratio of 0, so it stays in as a zero-claim observation
        # Only a missing wind is dropped: the typhoons GeoEngine returned no features for
        training_panel = history_panel.dropna(subset=["capital_max_wind_kt"])
        model = JapanModel(training_panel, power=power)
    elif estimation_method == "loss_cost":
        # Same rows as Legacy: LossCostModel fits its wind curve on the rows a wind band reached and its near-miss term on the 0 kt rows
        training_panel = history_panel.dropna(subset=["capital_max_wind_kt"])
        model = LossCostModel(training_panel)
    else:
        raise ValueError(f"estimation_method must be one of {ESTIMATION_METHODS}, got {estimation_method!r}")

    logger.info(
        "Trained %s model on %d rows, %d typhoons",
        estimation_method, len(training_panel), training_panel["typhoon_num"].nunique()
    )

    return model


def retrieve_storm(atcf_id, geoengine_fetcher):
    """
    Fetch the target storm's best- and forecast-track data from GeoEngine and build features for each.

    The **target storm** is whichever storm the user retrieves by ATCF ID — a live storm (usually
    forecast track only) or a past storm (best track, possibly one of the historical typhoons).

    The only GeoEngine step of an estimate: everything downstream (``estimate_storm``)
    works off this result, so switching track or method never re-fetches. Either track
    may be empty — a storm still active usually has no best track yet — and is then
    recorded as ``None``; only a storm with no data on either track is an error.

    Parameters
    ----------
    atcf_id : str
        ATCF identifier used to query GeoEngine (e.g. ``"WP202019"``); its last four
        characters are the storm's year.
    geoengine_fetcher : GeoEngineFetcher
        An already-authenticated fetcher. Passed in rather than created here, because
        constructing one runs GeoEngine's interactive login — the app creates exactly one,
        from its "Initialise GeoEngine" button, and reuses it for every retrieval.

    Returns
    -------
    dict
        ``atcf_id``, ``storm_name``, ``year``, and ``tracks`` — ``{track_type: None or
        {"feature_df", "df_interpolated", "merged_swath_df"}}`` for each of ``TRACK_TYPES``.

    Raises
    ------
    ValueError
        If GeoEngine returns no rows for the storm on either track.
    """
    load_method_dict = {"best": geoengine_fetcher.load_best, "forecast": geoengine_fetcher.load_forecast}
    feature_builder = GeoEngineFeatureBuilder()

    # Initialise empty dictionaries to hold each track's features and its raw frame (for the storm name)
    track_dict = {}
    assembled_df_dict = {}
    # Run a for loop for each track type, fetching it and building its per-prefecture features if GeoEngine has any rows
    for track_type in TRACK_TYPES:
        assembled_df = load_method_dict[track_type](atcf_id)
        if assembled_df.empty:
            track_dict[track_type] = None
            continue

        feature_df, df_interpolated, merged_swath_df = feature_builder.build_features(assembled_df)
        track_dict[track_type] = {
            "feature_df": feature_df,
            "df_interpolated": df_interpolated,
            "merged_swath_df": merged_swath_df,
        }
        assembled_df_dict[track_type] = assembled_df

    if not assembled_df_dict:
        raise ValueError(f"GeoEngine has no best- or forecast-track data for {atcf_id}")

    # GeoEngine upper-cases storm names (YUN-YEUNG); capitalise to claims_df's typhoon_name convention (Yun-yeung).
    # Prefer the best track, and take its latest row's name, so a storm named mid-life shows its final name rather
    # than a pre-naming placeholder
    name_source_df = assembled_df_dict.get("best", assembled_df_dict.get("forecast"))
    storm_name = name_source_df["storm_name"].dropna().iloc[-1].strip().capitalize()

    storm_data = {
        "atcf_id": atcf_id,
        "storm_name": storm_name,
        "year": int(atcf_id[-4:]),
        "tracks": track_dict,
    }
    logger.info(
        "Retrieved %s (%s): %s",
        storm_name, atcf_id,
        ", ".join(f"{track_type}={'yes' if track_dict[track_type] else 'no'}" for track_type in TRACK_TYPES)
    )

    return storm_data


def estimate_storm(storm_data, track_type, model, estimation_method, history_panel, weights=None):
    """
    Estimate the target storm's claims on one track with one model — no GeoEngine call.

    Ranks historical analogues on the chosen track's features, then scores the target storm via
    ``rescore_target_storm``.

    Parameters
    ----------
    storm_data : dict
        The target storm's ``retrieve_storm`` result.
    track_type : str
        ``"best"`` or ``"forecast"``; must be a track ``retrieve_storm`` found data for.
    model : JapanModel or LossCostModel
        Trained model (from ``train_model``).
    estimation_method : str
        The model's method key, carried into the result.
    history_panel : pd.DataFrame
        The full history panel (from ``load_claims_panel``), used for similarity ranking —
        ``SimilarityCalculator`` drops the typhoons without GeoEngine features itself.
    weights : dict, optional
        ``{"wind": float, "distance": float}``; defaults to equal weighting.

    Returns
    -------
    dict
        ``storm_name``, ``year``, ``atcf_id``, ``track_type``, ``df_interpolated`` (track
        points, for trajectory plots), ``merged_swath_df`` (lifetime footprint, for swath
        plots), ``feature_df``, ``similarity_df``, plus ``rescore_target_storm``'s
        ``estimation_method``, ``prediction_df`` and ``sensitivity_df``.

    Raises
    ------
    ValueError
        If the storm has no data on ``track_type``.
    """
    weights = weights or DEFAULT_SIMILARITY_WEIGHTS

    track_data = storm_data["tracks"][track_type]
    if track_data is None:
        raise ValueError(f"GeoEngine has no {track_type}-track data for {storm_data['atcf_id']}")

    # Rank the historical analogues on the chosen track's features (the calculator itself drops typhoons without GeoEngine features)
    similarity_calculator = SimilarityCalculator()
    similarity_df = similarity_calculator.compute(track_data["feature_df"], history_panel, weights)

    estimate_result = {
        "storm_name": storm_data["storm_name"],
        "year": storm_data["year"],
        "atcf_id": storm_data["atcf_id"],
        "track_type": track_type,
        "df_interpolated": track_data["df_interpolated"],
        "merged_swath_df": track_data["merged_swath_df"],
        "feature_df": track_data["feature_df"],
        "similarity_df": similarity_df,
    }

    return rescore_target_storm(estimate_result, model, estimation_method)


def rescore_target_storm(estimate_result, model, estimation_method):
    """
    Score the target storm's cached features with a model — no GeoEngine call.

    The single scoring step behind every estimate (``estimate_storm``), kept separate so
    the target storm can be re-scored under any model without re-running the similarity ranking.

    Parameters
    ----------
    estimate_result : dict
        An ``estimate_storm`` result (at least ``storm_name``, ``year`` and ``feature_df``).
    model : JapanModel or LossCostModel
        Trained model (from ``train_model``).
    estimation_method : str
        The model's method key.

    Returns
    -------
    dict
        ``estimate_result`` with ``estimation_method``, ``prediction_df`` and
        ``sensitivity_df`` set.
    """
    prediction_df = model.predict_to_df(estimate_result["feature_df"])
    sensitivity_df = _compute_earnings_sensitivity(prediction_df)

    logger.info(
        "Scored %s (%d) with %s: national predicted claims ¥%.0fmn",
        estimate_result["storm_name"], estimate_result["year"], estimation_method, prediction_df["main_ym"].sum()
    )

    return {
        **estimate_result,
        "estimation_method": estimation_method,
        "prediction_df": prediction_df,
        "sensitivity_df": sensitivity_df,
    }


def _compute_earnings_sensitivity(prediction_df):
    """
    Per-insurer earnings-impact scenarios for a national claims prediction.

    Spans a 6-point gross-claims range from the model's national upper bound
    down to its lower bound, then for every insurer in ``INSURER_PARAMS``
    applies a market-share -> retention -> post-tax earnings-impact chain,
    and separately a retention -> market-share -> domestic-catastrophe-budget
    chain.

    Parameters
    ----------
    prediction_df : pd.DataFrame
        A model's ``predict_to_df`` output (``main_ym``,
        ``upper_ym``, ``lower_ym``, all ¥mn).

    Returns
    -------
    pd.DataFrame
        One row per gross-claims scenario, with ``gross_claims_bn`` and, per
        insurer, ``{insurer}_earnings_impact_pct`` and ``{insurer}_budget_pct``,
        plus ``average_earnings_impact_pct`` across insurers.
    """
    main_claims_ym = prediction_df["main_ym"].sum()
    # The national band is the sum of the prefecture bands; what the band means depends on the method
    # (Legacy: a Vhalf-shift stress scenario; loss cost: a held-out 10th-90th percentile interval)
    high_claims_ym = prediction_df["upper_ym"].sum()
    low_claims_ym = prediction_df["lower_ym"].sum()

    # Six scenarios spanning the range, skewed toward the main estimate on each side
    gross_claims_ym = [
        high_claims_ym,
        (high_claims_ym + main_claims_ym) / 2,
        main_claims_ym,
        main_claims_ym - (main_claims_ym - low_claims_ym) / 4,
        (main_claims_ym + low_claims_ym) / 2,
        low_claims_ym,
    ]
    sensitivity_df = pd.DataFrame(
        {"gross_claims_bn": [claims_ym / 1000 for claims_ym in gross_claims_ym]}
    )

    for insurer, params in INSURER_PARAMS.items():
        slug = _slugify_insurer(insurer)
        sensitivity_df[f"{slug}_earnings_impact_pct"] = (
            sensitivity_df["gross_claims_bn"] * params["market_share"]
            * RETENTION_RATE * (1 - TAX_RATE) / params["adjusted_profit"]
        )
        sensitivity_df[f"{slug}_budget_pct"] = (
            sensitivity_df["gross_claims_bn"] * RETENTION_RATE * params["market_share"]
            / params["domestic_budget"]
        )

    earnings_impact_cols = [f"{_slugify_insurer(insurer)}_earnings_impact_pct" for insurer in INSURER_PARAMS]
    sensitivity_df["average_earnings_impact_pct"] = sensitivity_df[earnings_impact_cols].mean(axis=1)

    return sensitivity_df


def _slugify_insurer(insurer_name):
    """Snake-case-ish column key for an ``INSURER_PARAMS`` name (e.g. 'MS&AD' -> 'msad')."""
    return insurer_name.lower().replace("&", "").replace(" ", "_")
