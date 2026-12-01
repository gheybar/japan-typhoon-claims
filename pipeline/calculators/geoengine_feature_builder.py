# pipeline/calculators/geoengine_feature_builder.py
import pandas as pd
import logging
from pipeline.calculators import IsotachInterpolator, SwathMerger, CapitalFeatureCalculator

logger = logging.getLogger(__name__)

class GeoEngineFeatureBuilder:
    """
    Turn a GeoEngine-sourced storm frame (``assembled_df``) into the per-prefecture
    feature frame the loss model consumes.

    Composes the leaf geometry calculators: ``IsotachInterpolator`` (fill
    intermediate wind-swath polygons) -> ``SwathMerger`` (union to a lifetime footprint)
    -> ``CapitalFeatureCalculator`` (``capital_max_wind_kt`` and ``ge_distance_to_trajectory_km``
    per capital). This is the single feature builder behind three call patterns: the **live**
    path calls ``build_features`` on one forecast-track storm from ``GeoEngineFetcher.load_forecast``;
    an **ad-hoc historical** lookup calls ``build_features`` directly on one best-track storm from
    ``GeoEngineFetcher.load_best``; and the **historical refresh** calls ``build_geoengine_features``
    over a batch of best-track storms from ``GeoEngineFetcher.load_all_best`` (exporting the panel to
    ``geoengine_features.csv``).

    The input is always GeoEngine-sourced (from ``GeoEngineFetcher``); this class
    stays purely in geometry space and never touches the JMA ``typhoon_num``.

    Parameters
    ----------
    None

    Usage
    -----
    >>> builder = GeoEngineFeatureBuilder()
    >>> fetcher = GeoEngineFetcher()
    >>> feature_df, df_interpolated, merged_swath_df = builder.build_features(fetcher.load_forecast(atcf_id)) # One live typhoon
    >>> feature_df, df_interpolated, merged_swath_df = builder.build_features(fetcher.load_best(atcf_id)) # One historical typhoon
    >>> ge_feature_df = builder.build_geoengine_features(df_best_by_atcf, export=True) # Historical batch
    """
    def __init__(self):
        self.isotach_interpolator = IsotachInterpolator()
        self.swath_merger = SwathMerger()
        self.capital_feature_calculator = CapitalFeatureCalculator()

    def build_features(self, assembled_df):
        """
        Build the per-prefecture GeoEngine feature frame for one storm.

        Parameters
        ----------
        assembled_df : pd.DataFrame
            One storm's assembled track-point + wind-swath frame (``geometry`` as WKT,
            ``wind_swath_34/50/64``, ``rad_mx_wnd``, ``max_wind_speed``) — from
            ``GeoEngineFetcher.load_forecast`` (one live storm), or ``load_best``
            (one historical storm). Deliberately source-agnostic; see
            ``IsotachInterpolator.interpolate``'s ``assembled_df`` for the full contract.

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
            ``(feature_df, df_interpolated, merged_swath_df)``:
            - ``feature_df`` — one row per prefecture with ``prefecture_eng``,
              ``atcf_id``, ``capital_max_wind_kt`` and ``ge_distance_to_trajectory_km``
              (NaN winds filled to 0), sorted by distance ascending.
            - ``df_interpolated`` — track points, for trajectory plots (wind-swath
              interpolation unused here).
            - ``merged_swath_df`` — the lifetime footprints, for swath plots.
        """
        # Fill the intermediate wind-swath polygons for each track point via interpolation
        df_interpolated, wind_speed_bins = self.isotach_interpolator.interpolate(assembled_df)
        # Merge the per-track-point swaths into one lifetime footprint per wind band threshold
        merged_swath_df = self.swath_merger.merge(df_interpolated, wind_speed_bins)

        # Compute the highest wind band threshold whose lifetime footprint contains each prefecture capital
        capital_wind_df = self.capital_feature_calculator.compute_max_wind(merged_swath_df)
        # Compute the shortest distance from each prefecture capital to the storm's path
        capital_distance_df = self.capital_feature_calculator.compute_distance_to_track(df_interpolated)

        # Assemble the per-prefecture feature DataFrame
        feature_df = capital_wind_df.merge(capital_distance_df, on="prefecture_eng", how="left")
        # Prefecture capitals outside every wind band threshold's lifetime footprint score 0 kt - a numeric floor for downstream modelling
        feature_df["capital_max_wind_kt"] = feature_df["capital_max_wind_kt"].fillna(0)
        # Sort by proximity to the storm's path (ascending)
        feature_df = feature_df.sort_values("ge_distance_to_trajectory_km").reset_index(drop=True)
        # Tag each row with the storm's ATCF ID
        feature_df["atcf_id"] = assembled_df["atcf_id"].iloc[0]

        return feature_df, df_interpolated, merged_swath_df

    def build_geoengine_features(self,
                                 df_best_by_atcf,
                                 export=False,
                                 output_path="pipeline/io/geoengine_features.csv"):
        """
        Build the historical per-prefecture GeoEngine feature frame over a batch of storms.

        Runs ``build_features`` for each storm's ``df_best``, each row already carrying its
        ``atcf_id`` (its native GeoEngine identifier — this class never sees the JMA
        ``typhoon_num``). The resulting frame is keyed by ``(prefecture_eng, atcf_id)``;
        ``ClaimsLoader`` joins it onto ``claims_df`` via ``atcf_id`` (which ``claims_df``
        already carries from ``enrich_with_atcf_id``).

        This loop is the batch boundary: one storm's failure is caught, logged and skipped
        rather than failing the whole refresh, matching ``GeoEngineFetcher.load_all_best``'s
        own skip-and-continue precedent for a storm it has no data for.

        Parameters
        ----------
        df_best_by_atcf : dict[str, pd.DataFrame]
            ``{atcf_id: df_best}`` (from ``GeoEngineFetcher.load_all_best``).
        export : bool
            If True, write the frame to ``output_path`` (historical refresh). Live
            storms never export — they use ``build_features`` directly.
        output_path : str
            Destination CSV when ``export`` is True.

        Returns
        -------
        pd.DataFrame
            One row per (``atcf_id``, ``prefecture_eng``): ``capital_max_wind_kt``,
            ``ge_distance_to_trajectory_km``.
        """
        # Initialise empty lists to hold each typhoon's per-prefecture feature DataFrame and any ATCF IDs that failed feature building
        feature_df_lst = []
        failed_atcf_id_lst = []
        # Run a for loop for each typhoon's assembled best-track DataFrame and build its per-prefecture feature DataFrame
        for atcf_id, df_best in df_best_by_atcf.items():
            # Isolate one typhoon's failure from the rest of the batch
            try:
                # Recall that each resulting feature_df will contain the typhoon's ATCF ID as a column
                feature_df, _, _ = self.build_features(df_best)
            except Exception as e:
                logger.warning(f"Failed to build per-prefecture GeoEngine features: atcf_id={atcf_id} — {e}")
                failed_atcf_id_lst.append(atcf_id)
                continue
            feature_df_lst.append(feature_df)
        # Concatenate the DataFrames into a single historical panel keyed by (prefecture_eng, atcf_id)
        ge_feature_df = pd.concat(feature_df_lst, ignore_index=True)

        # Export the historical panel to CSV if requested
        if export:
            ge_feature_df.to_csv(output_path, index=False, encoding="utf-8-sig")
            logger.info(f"Exported GeoEngine features file to {output_path}")

        # Log a warning message with the count and list of typhoons that failed feature building, if any
        if failed_atcf_id_lst:
            logger.warning(
                f"Failed to build per-prefecture GeoEngine features for {len(failed_atcf_id_lst)}/{len(df_best_by_atcf)} "
                f"typhoons: {failed_atcf_id_lst}"
            )
        # Log the number of typhoons that succeeded feature building, out of the total number of typhoons processed
        logger.info(f"Successfully built per-prefecture GeoEngine features for {len(feature_df_lst)}/{len(df_best_by_atcf)} typhoons")

        return ge_feature_df
