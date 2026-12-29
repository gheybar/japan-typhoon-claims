# pipeline/orchestrators/estimation_workflow.py
import pandas as pd
import logging
from pipeline.setup import RETENTION_RATE, TAX_RATE, INSURER_PARAMS
from pipeline.io import ClaimsLoader
from pipeline.calculators import GeoEngineFeatureBuilder, SimilarityCalculator
from pipeline.models import JapanModel, LossCostModel

logger = logging.getLogger(__name__)

DEFAULT_SIMILARITY_WEIGHTS = {"wind": 1, "distance": 1}

# The two interchangeable claims models behind the app's method radio; both honour the same predict_to_df contract
ESTIMATION_METHODS = ("loss_cost", "legacy")
# The two GeoEngine storm sources behind the app's track radio: best-track (observed, the same source as the training
# features) and forecast-track (the latest model run). A live or past storm can have either or both; for a live storm
# the forecast track is usually the more useful, as its best track is partial and not yet finalised
TRACK_TYPES = ("best", "forecast")

# The columns of ClaimsLoader's full claims_df that the app and both models actually use - the one claims panel serves
# the historical sections, the similarity ranking and both models' training, so a column is added here only when a
# consumer needs it:
# - atcf_id: the similarity ranking drops the target storm from its own pool, and LossCostModel groups each typhoon's
#   rows by it (its capitals-reached count and completeness check)
# - has_giroj_row: separates the rows GIROJ published claims for from the zero-claim rows ClaimsLoader adds so every
#   event covers all 47 prefectures; read by the historical analyser and by PrefectureModel (its published-row count)
# - exposure_ym and loss_ratio (the GDP-based target): read by the Legacy model only
# - population (Loss Cost's exposure): read by LossCostModel, and by model_viz for the model-fit chart's actual claims per head
# - year: the typhoon's year, shown in model_viz's hover labels on the Loss Cost model-fit chart
PANEL_COLUMNS = [
    "prefecture_eng",
    "typhoon_num", "typhoon_name", "year", "atcf_id", "has_giroj_row",
    "scaled_claim_value", "capital_max_wind_kt",
    "ge_distance_to_trajectory_km", "exposure_ym", "loss_ratio", "population",
]

def load_claims_panel():
    """
    Assemble the historical claims panel once, for the historical sections, similarity and training.

    Builds ClaimsLoader's full ``claims_df`` and keeps only ``PANEL_COLUMNS``, with
    ``scaled_claim_value`` renamed to ``claim_value`` (the GIAJ-scaled claim every consumer
    reads). The panel keeps every typhoon, including any whose loss ratio exceeds 1 somewhere
    (``ClaimsLoader`` only warns about those), and all 47 prefectures per typhoon, so the
    historical analyser, choropleth and similarity ranking see the whole record whichever
    estimation method (Loss Cost or Legacy) is selected. Consumers that need a subset apply it
    themselves: the historical analyser filters on ``has_giroj_row``, and the similarity ranking
    and both models' training drop typhoons without GeoEngine features.

    Parameters
    ----------
    None

    Returns
    -------
    pd.DataFrame
        ``claims_panel`` — one row per prefecture × typhoon (47 per event) with
        ``PANEL_COLUMNS`` (``claim_value`` in place of ``scaled_claim_value``).
    """
    claims_df = ClaimsLoader().build_and_enrich_claims_panel()
    # Keep only the columns the app and both models actually use, and rename the scaled claim column to match the model contract
    claims_panel = claims_df[PANEL_COLUMNS].rename(columns={"scaled_claim_value": "claim_value"})

    logger.info(f"Loaded claims panel with {len(claims_panel)} rows and {claims_panel['typhoon_num'].nunique()} typhoons")

    return claims_panel

def train_model(estimation_method, claims_panel):
    """
    Train one estimation method's model on the claims panel.

    Parameters
    ----------
    estimation_method : str
        ``"loss_cost"`` (``LossCostModel``) or ``"legacy"`` (``JapanModel``).
    claims_panel : pd.DataFrame
        The claims panel (from ``load_claims_panel``).

    Returns
    -------
    JapanModel or LossCostModel
        The trained model.

    Raises
    ------
    ValueError
        If ``estimation_method`` isn't one of ``ESTIMATION_METHODS``.

    Notes
    -----
    Both methods train on the same rows: every row with GeoEngine features (wind and distance),
    including the zero-claim rows ``ClaimsLoader`` adds where GIROJ published nothing for a
    prefecture. Those rows are evidence that a storm brought no claims there; leaving them out
    would fit only the storms that did. Only rows without them (the typhoons GeoEngine returned no
    features for) are dropped. How each model uses the zero-claim and 0 kt rows is described in
    ``JapanModel`` and ``LossCostModel``.
    """
    # Raise a ValueError for an unknown method before reading any column
    if estimation_method not in ESTIMATION_METHODS:
        raise ValueError(f"estimation_method must be one of {ESTIMATION_METHODS}, got {estimation_method!r}")

    # Keep every row with GeoEngine features, the zero-claim rows included (see Notes)
    panel_df = claims_panel.dropna(subset=["capital_max_wind_kt", "ge_distance_to_trajectory_km"])
    # Train the chosen model on the panel, which is one row per prefecture × typhoon with GeoEngine features
    if estimation_method == "legacy":
        model = JapanModel(panel_df)
    elif estimation_method == "loss_cost":
        model = LossCostModel(panel_df)

    return model

def retrieve_storm(atcf_id, geoengine_fetcher):
    """
    Fetch the target storm's best- and forecast-track data from GeoEngine and build features for each.

    The **target storm** is whichever storm the user retrieves by ATCF ID — a live storm or a past
    storm (possibly one of the historical typhoons). Either can have a best track, a forecast track,
    or both, and their quality varies: for a live storm the forecast track is usually the more
    useful, and its best track, covering only the storm's life so far and not yet finalised, is
    expected to be weaker; for a past storm the best track is the observed, final record.

    The only GeoEngine step of an estimate: features are built for both tracks up front, and
    everything downstream (``estimate_storm``) works off this result, so switching track type or
    estimation method never re-fetches or rebuilds. Either track may be empty, and is then recorded
    as ``None``; only a storm with no data on both track types is an error.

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
        ``atcf_id``, ``storm_name`` (the latest GeoEngine name, capitalised, or the ATCF ID if the
        storm isn't named yet), ``year``, and ``track_dict`` — ``{track_type: None or
        {"feature_df", "df_interpolated", "merged_swath_df"}}`` for each of ``TRACK_TYPES``.

    Raises
    ------
    ValueError
        If both the best and the forecast track come back empty (GeoEngine has no wind swaths or no
        track points for the storm on either).
    """
    # Fetch through the caller's fetcher rather than creating one here: constructing a GeoEngineFetcher runs GeoEngine's
    # interactive login and imports its licence-gated client, so the app creates one and reuses it for every retrieval
    load_method_dict = {"best": geoengine_fetcher.load_best, "forecast": geoengine_fetcher.load_forecast}
    # The feature builder, by contrast, is plain geometry with no login or client, so it's cheap to create per retrieval
    feature_builder = GeoEngineFeatureBuilder()

    # Initialise an empty dictionary to store each track type's feature DataFrame, interpolated track points and merged swath footprint
    track_dict = {}
    # Initialise an empty DataFrame to read the storm name from
    name_source_df = None
    # Run a for loop for each track type, fetching it and building its per-prefecture features if GeoEngine has any rows;
    # both tracks are built up front, so switching track type or estimation method later in the app never re-fetches or rebuilds
    for track_type in TRACK_TYPES:
        assembled_df = load_method_dict[track_type](atcf_id)
        # If GeoEngine returned an empty DataFrame for this ATCF ID on this track type, record None and continue to the next track type
        # This happens when GeoEngine has no wind swaths or no track points (or both) for the corresponding storm
        if assembled_df.empty:
            track_data = None
            track_dict[track_type] = track_data
            continue

        # TRACK_TYPES lists the best track first, so the name comes from it whenever it has data; if not, the forecast track's name is used instead
        if name_source_df is None:
            name_source_df = assembled_df

        feature_df, df_interpolated, merged_swath_df = feature_builder.build_features(assembled_df)
        track_data = {
            "feature_df": feature_df,
            "df_interpolated": df_interpolated,
            "merged_swath_df": merged_swath_df}
        track_dict[track_type] = track_data

    # Raise a ValueError if both track types came back empty: nothing to estimate from
    if all(track_data is None for track_data in track_dict.values()):
        raise ValueError(f"No best- or forecast-track data returned via GeoEngine for {atcf_id}")

    # Retrieve the storm name series and drop any NaN rows
    storm_name_series = name_source_df["storm_name"].dropna()
    # If the storm name series is entirely empty, log a warning and use the ATCF ID as the storm name
    if storm_name_series.empty:
        logger.warning(f"GeoEngine has no storm name for {atcf_id}; showing its ATCF ID instead")
        storm_name = atcf_id
    # Otherwise, GeoEngine's storm name for the latest named row is capitalised to match GIROJ's typhoon_name spelling
    # in the claims panel (Yun-yeung, not Yun-Yeung or YUN-YEUNG)
    # This also ensures that a storm named mid life shows its latest name rather than a pre-naming placeholder
    else:
        storm_name = storm_name_series.iloc[-1].strip().capitalize()

    target_storm_dict = {
        "atcf_id": atcf_id,
        "storm_name": storm_name,
        "year": int(atcf_id[-4:]), # The year is the ATCF ID's last four characters (WPnnYYYY, e.g. WP202019 is 2019)
        "track_dict": track_dict
    }
    # Log which track types GeoEngine returned data for
    track_summary = ", ".join(f"{track_type}={'yes' if track_dict[track_type] else 'no'}" for track_type in TRACK_TYPES)
    logger.info(f"Retrieved {storm_name} ({atcf_id}) via GeoEngine: {track_summary}")

    return target_storm_dict

def estimate_storm(target_storm_dict, track_type, model, estimation_method, claims_panel, weight_dict=None):
    """
    Estimate the target storm's claims on one track with one model, and rank its historical
    analogues; no GeoEngine call.

    Ranks the historical analogues on the chosen track's features, predicts each prefecture's
    central estimate and band with the model (``predict_to_df``), and turns the national central
    estimate and band into each insurer's earnings sensitivity.

    Parameters
    ----------
    target_storm_dict : dict
        The target storm's ``retrieve_storm`` result.
    track_type : str
        ``"best"`` or ``"forecast"``; must be a track ``retrieve_storm`` found data for.
    model : JapanModel or LossCostModel
        Trained model for ``estimation_method``, as ``train_model`` returns it; the two must match, as
        the result is labelled with ``estimation_method``.
    estimation_method : str
        The model's method key, carried into the result.
    claims_panel : pd.DataFrame
        The full claims panel (from ``load_claims_panel``), used for similarity ranking —
        ``SimilarityCalculator`` drops the typhoons without GeoEngine features itself.
    weight_dict : dict, optional
        ``{"wind": float, "distance": float}``; ``None`` (the default) means equal weighting.

    Returns
    -------
    dict
        ``storm_name``, ``year``, ``track_type``, ``df_interpolated`` (track
        points, for trajectory plots), ``merged_swath_df`` (lifetime footprint, for swath
        plots), ``feature_df``, ``similarity_df``, ``estimation_method``, ``prediction_df``
        (the model's ``predict_to_df`` output) and ``sensitivity_df``.

    Raises
    ------
    ValueError
        If the storm has no data on ``track_type``.
    """
    # Default to equal weighting when the caller passes no weights
    if weight_dict is None:
        weight_dict = DEFAULT_SIMILARITY_WEIGHTS

    # Retrieve the chosen track type's DataFrames from the target storm's dictionary
    track_data = target_storm_dict["track_dict"][track_type]
    # Raise a ValueError if GeoEngine returned no data for the storm on the chosen track type
    if track_data is None:
        raise ValueError(f"GeoEngine has no {track_type}-track data for {target_storm_dict['atcf_id']} to carry out an estimate on")

    # Rank the historical analogues on the chosen track type's features, from most to least similar relative to the target storm
    # Note that the calculator itself drops typhoons without GeoEngine features
    similarity_calculator = SimilarityCalculator()
    similarity_df = similarity_calculator.compute(
        target_feature_df=track_data["feature_df"],
        claims_panel=claims_panel,
        weight_dict=weight_dict
    )

    # Predict the target storm's claims (¥mn) with the chosen model: each prefecture's central estimate and band, then each
    # insurer's earnings impact and budget use across seven national claim-value scenarios spanning that band
    prediction_df = model.predict_to_df(target_feature_df=track_data["feature_df"])
    sensitivity_df = _compute_earnings_sensitivity(prediction_df)

    # Log the national central estimate for the target storm on the chosen track type with the chosen estimation model
    logger.info(
        f"Estimated {target_storm_dict['storm_name']} ({target_storm_dict['atcf_id']}) on the {track_type} track with "
        f"{estimation_method}: national central estimate ¥{prediction_df['main_ym'].sum():.0f}mn"
    )

    estimate_result_dict = {
        "atcf_id": target_storm_dict["atcf_id"],
        "storm_name": target_storm_dict["storm_name"],
        "year": target_storm_dict["year"],
        "track_type": track_type,
        "feature_df": track_data["feature_df"],
        "df_interpolated": track_data["df_interpolated"],
        "merged_swath_df": track_data["merged_swath_df"],
        "similarity_df": similarity_df,
        "estimation_method": estimation_method,
        "prediction_df": prediction_df,
        "sensitivity_df": sensitivity_df
    }

    return estimate_result_dict

# ------------------------------------------------------------------
# Private helpers
# ------------------------------------------------------------------
def _compute_earnings_sensitivity(prediction_df):
    """
    Per-insurer earnings-impact and catastrophe-budget scenarios for the national central estimate and band.

    Spans a 7-point range of national claim values, from the national upper bound down to the
    national lower bound and symmetric about the national central estimate: the sum of the
    prefectures' central estimates, which for Loss Cost are their expected claim values. For every
    insurer in ``INSURER_PARAMS``, its share of each scenario's national claim value, kept after
    reinsurance (``RETENTION_RATE``), is its **net retained claim value**; set against its
    after-tax adjusted profit, that gives the earnings impact, and against its domestic
    catastrophe budget, the budget use.

    ``adjusted_profit`` and ``domestic_budget`` are in ¥bn, like ``national_claim_value_yb``. One
    ``RETENTION_RATE`` serves every insurer and the average weights the insurers equally, so the
    figures are indicative.

    Parameters
    ----------
    prediction_df : pd.DataFrame
        A model's ``predict_to_df`` output (``main_ym``,
        ``upper_ym``, ``lower_ym``, all ¥mn).

    Returns
    -------
    pd.DataFrame
        One row per scenario, with ``scenario`` (the row's place in the range, e.g.
        ``"Central estimate"``), ``national_claim_value_yb`` (its national claim value, ¥bn) and, per insurer,
        ``{insurer}_earnings_impact_share`` and ``{insurer}_budget_share``, plus
        ``average_earnings_impact_share`` across insurers. The shares are fractions (0.01 = 1%).
    """
    # Sum the prefecture-level central estimates and bounds to national claim values, in ¥bn like the insurers' profit and budget
    national_main_claim_value_yb = prediction_df["main_ym"].sum() / 1000
    # The national band is the sum of the prefecture bands, and what it means depends on the method:
    # - Legacy: one curve per prefecture, each with its own fitted vhalf, shifted by the same VHALF_SHIFT_UPPER / VHALF_SHIFT_LOWER
    #   for every prefecture at once (a stress scenario)
    # - Loss Cost: one national equation (the wind curve and the near-miss term) for every prefecture, whose central estimates
    #   are divided by the held-out BAND_QUANTILES ratios of the typhoon's size group (an empirical interval)
    national_upper_claim_value_yb = prediction_df["upper_ym"].sum() / 1000
    national_lower_claim_value_yb = prediction_df["lower_ym"].sum() / 1000

    # Seven scenarios, symmetric about the central estimate: each bound, and a quarter and half of the way to it on each side,
    # each labelled by its place in the range so the table reads without working out which row is which
    upper_gap_yb = national_upper_claim_value_yb - national_main_claim_value_yb
    lower_gap_yb = national_main_claim_value_yb - national_lower_claim_value_yb
    scenario_lst = [
        ("Upper bound", national_upper_claim_value_yb),
        ("Half way to upper", national_main_claim_value_yb + upper_gap_yb / 2),
        ("Quarter way to upper", national_main_claim_value_yb + upper_gap_yb / 4),
        ("Central estimate", national_main_claim_value_yb),
        ("Quarter way to lower", national_main_claim_value_yb - lower_gap_yb / 4),
        ("Half way to lower", national_main_claim_value_yb - lower_gap_yb / 2),
        ("Lower bound", national_lower_claim_value_yb)
    ]
    # Create a DataFrame with one row per scenario, with its national claim value in ¥bn
    sensitivity_df = pd.DataFrame({
        "scenario": [scenario for scenario, _ in scenario_lst],
        "national_claim_value_yb": [claim_value_yb for _, claim_value_yb in scenario_lst]
    })

    # Initialise an empty list to store the earnings impact column names for averaging later
    earnings_impact_col_lst = []
    # Run a for loop for each insurer: its share of the national claim value, kept after reinsurance, is the net retained claim value, which
    # is set against its after-tax adjusted profit (earnings impact) and its domestic catastrophe budget (budget use)
    for insurer, params in INSURER_PARAMS.items():
        # Snake-case column key for the insurer (e.g. "MS&AD" -> "msad", "Tokio Marine" -> "tokio_marine")
        insurer_name = insurer.lower().replace("&", "").replace(" ", "_")
        net_retained_claim_value_yb = sensitivity_df["national_claim_value_yb"] * params["market_share"] * RETENTION_RATE
        earnings_impact_col = f"{insurer_name}_earnings_impact_share"
        sensitivity_df[earnings_impact_col] = net_retained_claim_value_yb * (1 - TAX_RATE) / params["adjusted_profit"]
        sensitivity_df[f"{insurer_name}_budget_share"] = net_retained_claim_value_yb / params["domestic_budget"]
        earnings_impact_col_lst.append(earnings_impact_col)

    # Average the insurers' earnings impact shares across the scenarios, as a simple mean
    sensitivity_df["average_earnings_impact_share"] = sensitivity_df[earnings_impact_col_lst].mean(axis=1)

    return sensitivity_df
