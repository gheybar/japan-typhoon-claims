# pipeline/io/claims_loader.py
import json
from pathlib import Path
import pandas as pd
import logging
from pipeline.setup import PREFECTURE_META, PREFECTURE_ENG_TO_JPN, PREFECTURE_NUMBER_MAP
from pipeline.utils import compute_dt_closest_approach

logger = logging.getLogger(__name__)

# Turns a prefecture's GDP into the exposure behind loss_ratio: inherited from the legacy tracker's "GDP × 2.37% penetration" step
# Its derivation isn't on record, and it exceeds Japan's non-life premiums of ~1.6% of GDP (2019-20)
GDP_PENETRATION_RATE = 0.0237

class ClaimsLoader:
    """
    Assemble the per-prefecture × typhoon claims panel (``claims_df``) from the refactored scraper outputs.

    Consumes ``giroj_claims.csv`` (per-prefecture combined fire+auto claims), ``giaj_claims.csv`` (per-typhoon
    industry totals), the Digital Typhoon trajectory GeoJSONs in ``pipeline/io/trajectory_files/``,
    ``atcf_id_map.csv`` (per-typhoon ATCF IDs), and ``geoengine_features.csv`` (GeoEngine capital wind + track
    distance). Filters to single-typhoon events, scales the GIROJ claims up to GIAJ industry level, expands every
    event to all 47 prefectures (zero claims where GIROJ published none, flagged by ``has_giroj_row``), enriches
    each prefecture with static metadata, computes distance/wind features from the storm track, attaches the
    canonical ATCF ID and GeoEngine features, and computes ``loss_ratio`` from the prefecture's GDP. Emits the full
    ``claims_df`` in modern snake_case.

    Parameters
    ----------
    None
        This class requires no constructor arguments. The input paths — ``giroj_path``, ``giaj_path``,
        ``atcf_path``, ``trajectory_dir`` (the directory of per-typhoon trajectory GeoJSON files named
        ``{typhoon_num}.json``, produced by ``TrajectoryFetcher``), and ``ge_feature_path`` — are parameters of
        ``build_and_enrich_claims_panel``, each with a sensible default.

    Usage
    -----
    >>> loader = ClaimsLoader()
    >>> claims_df = loader.build_and_enrich_claims_panel()

    Workflow
    --------
    1. ``load_giroj_claims()`` — read ``giroj_claims.csv``, keep single-typhoon rows, carry the combined
       ``giroj_claim_value`` and fire peril buckets.
    2. ``compute_giaj_ratios()`` / ``apply_giaj_scaling()`` — per-typhoon GIROJ÷GIAJ ratio (combined basis, mean
       fallback for typhoons absent from GIAJ), then scale each prefecture's claim to industry level.
    3. ``enrich_with_atcf_id()`` — attach each typhoon's canonical ATCF ID from ``atcf_id_map.csv``.
    4. ``enrich_with_prefecture_metadata()`` — expand every event to all 47 prefectures (zero claims +
       ``has_giroj_row=False`` on the added rows), then add capital coords, region, population, area, density, GDP
       and ISO.
    5. ``enrich_with_trajectory_features()`` — per typhoon, read its trajectory GeoJSON once and compute
       distance-to-trajectory, wind/pressure at the closest point for each prefecture-typhoon row.
    6. ``enrich_with_geoengine_features()`` — merge GeoEngine ``capital_max_wind_kt`` and
       ``ge_distance_to_trajectory_km`` from ``geoengine_features.csv``.
    7. ``compute_loss_ratio()`` — add each prefecture's GDP-based ``exposure_ym`` and divide each claim by it.
    8. ``build_and_enrich_claims_panel()`` — orchestrate steps 1–7.

    Returns
    -------
    pd.DataFrame
        ``build_and_enrich_claims_panel()`` returns the full ``claims_df`` — one row per prefecture × typhoon (47 per
        event), with identity, ``has_giroj_row``, prefecture metadata, trajectory features, ATCF ID, GeoEngine
        features, ``exposure_ym``, ``loss_ratio``, and raw + GIAJ-scaled claim values.
    """
    def __init__(self):
        pass

    def load_giroj_claims(self, giroj_path):
        """
        Read the compiled GIROJ claims and keep the single-typhoon rows.

        Parameters
        ----------
        giroj_path : str
            Path to ``giroj_claims.csv`` (from ``GirojScraper``).

        Returns
        -------
        pd.DataFrame
            One row per prefecture × typhoon event, carrying the combined
            ``giroj_claim_value`` plus the fire wind/flood breakdown. Non-typhoon
            events (blank ``typhoon_num``) are dropped.
        """
        logger.info(f"Loading GIROJ claims file from {giroj_path}")

        # Read the compiled GIROJ claims file
        # dtype="Int64" normalises typhoon_num to a decimal-free nullable integer
        giroj_df = pd.read_csv(giroj_path, dtype={"typhoon_num": "Int64"})
        # Recall that the GIROJ claims file contains all events with reported fire/auto insurance claims
        # Keep only typhoon events as the downstream models are typhoon-based
        # Non-typhoon events (rain/hail/other) have a blank typhoon_num
        giroj_df = giroj_df[giroj_df["typhoon_num"].notna()].copy().reset_index(drop=True)

        logger.info(f"Retained {len(giroj_df)} prefecture-typhoon event rows")

        return giroj_df

    def compute_giaj_ratios(self, giaj_path, giroj_df):
        """
        Compute the per-typhoon GIROJ→GIAJ scaling ratio (combined basis).

        The ratio is the summed per-prefecture GIROJ combined claim
        (``giroj_claim_value``, fire+auto) over the GIAJ combined industry total
        (``giaj_claim_value``) — both on the same combined basis.

        Parameters
        ----------
        giaj_path : str
            Path to ``giaj_claims.csv`` (from ``GiajScraper``).
        giroj_df : pd.DataFrame
            The per-prefecture claims frame (source of the GIROJ totals).

        Returns
        -------
        pd.DataFrame
            One row per GIROJ typhoon, with ``typhoon_num``, ``giroj_claim_value``
            (the per-typhoon GIROJ total), ``giaj_claim_value`` (the GIAJ industry
            total; NaN for typhoons with no GIAJ match), ``giroj_giaj_ratio`` (the
            real ratio where GIAJ matched, else the mean of the matched ratios),
            and ``ratio_is_fallback`` (True for the mean-filled typhoons). The two
            claim-total columns are intermediates — ``giroj_claim_value`` shares its
            name with the per-prefecture column, so ``apply_giaj_scaling`` drops
            both before merging.
        """
        logger.info(f"Loading GIAJ claims file from {giaj_path}")

        # Read the compiled GIAJ claims file (post human validation; only contains clean single-typhoon events)
        # dtype="Int64" normalises typhoon_num to a decimal-free nullable integer
        # Note that every typhoon in the GIAJ claims file should have matching entries in the GIROJ claims file, but not vice versa
        giaj_df = pd.read_csv(giaj_path, dtype={"typhoon_num": "Int64"})
        # Sum the per-prefecture GIROJ claim payment to a per-typhoon total
        giroj_total_df = (
            giroj_df.groupby("typhoon_num")["giroj_claim_value"].sum().reset_index()
        )
        # Left-join GIAJ's per-typhoon totals so every GIROJ typhoon is kept
        # GIROJ typhoons without a matching GIAJ row will have NaNs for giaj_claim_value and giroj_giaj_ratio
        ratio_df = giroj_total_df.merge(
            giaj_df[["typhoon_num", "giaj_claim_value"]], on="typhoon_num", how="left"
        )
        ratio_df["giroj_giaj_ratio"] = (
            ratio_df["giroj_claim_value"] / ratio_df["giaj_claim_value"]
        )

        # Flag the GIROJ typhoons without a matching GIAJ row, then fall their ratio back to the mean of the matched ones
        ratio_df["ratio_is_fallback"] = ratio_df["giroj_giaj_ratio"].isna()
        mean_ratio = ratio_df["giroj_giaj_ratio"].mean() # Mean over matched typhoons only (NaN skipped)
        ratio_df["giroj_giaj_ratio"] = ratio_df["giroj_giaj_ratio"].fillna(mean_ratio)

        # Log the number of typhoons (essentially from the GIROJ claims file) and how many used the mean fallback ratio
        logger.info(
            f"Computed GIROJ/GIAJ ratios for {len(ratio_df)} typhoons "
            f"({int(ratio_df['ratio_is_fallback'].sum())} using the mean fallback ratio {mean_ratio:.4f})"
        )

        # Filter for any typhoons whose GIROJ combined claim payment exceeds the GIAJ industry total (ie. ratio > 1)
        # This should not happen if GIROJ's data is genuinely a subset of GIAJ's data — worth a manual look
        ratio_over_one_df = ratio_df.loc[ratio_df["giroj_giaj_ratio"] > 1, ["typhoon_num", "giroj_giaj_ratio"]]
        # If such typhoons exist, log a warning with their typhoon numbers and ratios
        if not ratio_over_one_df.empty:
            ratio_over_one_pairs = ", ".join(
                f"{int(row.typhoon_num)} = {row.giroj_giaj_ratio:.4f}"
                for row in ratio_over_one_df.itertuples()
            )
            logger.warning(
                f"{len(ratio_over_one_df)} typhoon(s) with GIROJ/GIAJ ratio > 1: {ratio_over_one_pairs}"
            )

        return ratio_df

    def apply_giaj_scaling(self, ratio_df, giroj_df):
        """
        Scale each prefecture's GIROJ claim up to GIAJ industry level.

        Parameters
        ----------
        ratio_df : pd.DataFrame
            Output of ``compute_giaj_ratios`` (a ratio for every typhoon — real where
            GIAJ matched, else the mean fallback). Its ``giroj_claim_value`` /
            ``giaj_claim_value`` claim-total intermediates are dropped here before
            the merge.
        giroj_df : pd.DataFrame
            Per-prefecture claims frame with ``giroj_claim_value``.

        Returns
        -------
        pd.DataFrame
            ``giroj_df`` with ``giroj_giaj_ratio``, ``ratio_is_fallback`` and
            ``scaled_claim_value`` added.
        """
        logger.info("Scaling each prefecture's GIROJ claim payment up to GIAJ industry level")

        # Drop the per-typhoon claim totals from both sources
        # giroj_claim_value would collide with the per-prefecture column on merge (-> giroj_claim_value_x/_y)
        # giaj_claim_value isn't needed downstream
        ratio_df = ratio_df.drop(columns=["giroj_claim_value", "giaj_claim_value"])

        # Attach the per-typhoon GIROJ/GIAJ ratio to each prefecture-typhoon event row in giroj_df
        claims_df = giroj_df.merge(ratio_df, on="typhoon_num", how="left")

        # Scale the per-prefecture GIROJ claim payment up to GIAJ industry level using the per-typhoon (event) ratio
        # Ultimately becomes claim_value in estimation_workflow.load_claims_panel; keep the _claim_value suffix here, enrich_with_prefecture_metadata matches on it
        claims_df["scaled_claim_value"] = (
            claims_df["giroj_claim_value"] / claims_df["giroj_giaj_ratio"]
        )

        return claims_df

    def enrich_with_atcf_id(self, atcf_path, claims_df):
        """
        Add each typhoon's canonical ATCF ID from the ATCF ID map (via NCICS).

        Left-merges ``atcf_id`` onto every prefecture-typhoon row by ``typhoon_num``.
        A typhoon IBTrACS records no ATCF ID for (e.g. Sepat 2019) or one absent from
        the map gets ``NaN`` — consistent with the resolver's blank-on-unresolved policy.

        Parameters
        ----------
        atcf_path : str
            Path to ``atcf_id_map.csv`` (from ``AtcfResolver``).
        claims_df : pd.DataFrame
            Claims frame with a ``typhoon_num`` column.

        Returns
        -------
        pd.DataFrame
            ``claims_df`` with ``atcf_id`` added.
        """
        logger.info(f"Enriching each prefecture-typhoon event row with its ATCF ID from {atcf_path}")

        # Read the ATCF ID mapping file
        # dtype="Int64" normalises typhoon_num to a decimal-free nullable integer
        atcf_df = pd.read_csv(atcf_path, dtype={"typhoon_num": "Int64"})
        # Left-join on typhoon_num to enrich every prefecture-typhoon event row with its canonical ATCF ID
        claims_df = claims_df.merge(atcf_df[["typhoon_num", "atcf_id"]], on="typhoon_num", how="left")

        return claims_df

    def enrich_with_prefecture_metadata(self, claims_df):
        """
        Expand every typhoon event to all 47 prefectures, then add static per-prefecture
        metadata from ``PREFECTURE_META``.

        GIROJ only publishes the prefectures that **received** claim payments for an event
        (a median of ~20 of 47 per typhoon), so a prefecture missing from an event means
        no claims were reported there — not missing data. This step makes that explicit:
        every event gets one row per prefecture, and the added rows carry zero in every
        claim column. ``has_giroj_row`` records which rows GIROJ actually published, so
        consumers that should only see filed claims (both models' training panels, the
        historical claims analyser) filter on it, while consumers that need every
        prefecture of every storm (the similarity ranking) see the full grid.

        The expansion has to happen **before** the trajectory and GeoEngine enrichments and
        the loss-ratio calculation, so the added rows receive their features too. Event-level
        columns (year, event name/type, URLs, ATCF ID, GIROJ/GIAJ ratio) are copied onto the
        added rows; ``prefecture_jpn`` / ``prefecture_num`` come from ``PREFECTURE_ENG_TO_JPN`` /
        ``PREFECTURE_NUMBER_MAP`` (which match GIROJ's own values for all 47 prefectures).
        The metadata then appended to every row is capital, capital coordinates (needed for
        the trajectory distance), region, population, area, density, GDP (``gdp_fy2022_ym``,
        needed for ``compute_loss_ratio``), and ISO.

        Parameters
        ----------
        claims_df : pd.DataFrame
            Scaled claims frame (``apply_giaj_scaling``, then ``enrich_with_atcf_id``) —
            one row per GIROJ-published prefecture × typhoon, with ``typhoon_num``,
            ``prefecture_eng`` / ``prefecture_jpn`` / ``prefecture_num``, the
            ``*_claim_value`` / ``*_claim_count`` columns, and event-level columns.

        Returns
        -------
        pd.DataFrame
            One row per prefecture × typhoon event (47 per event), with ``has_giroj_row``
            and the prefecture metadata added; every claim column is zero on the added rows.
        """
        logger.info("Expanding each typhoon event to all 47 prefectures and enriching with prefecture-level metadata")

        # Split the columns into three types: prefecture identity, per-prefecture claim values and counts, and event-level (constant within an event)
        prefecture_col_lst = ["prefecture_jpn", "prefecture_eng", "prefecture_num"]
        claim_col_lst = [col for col in claims_df.columns if col.endswith(("_claim_value", "_claim_count"))]
        event_col_lst = [col for col in claims_df.columns if col not in prefecture_col_lst + claim_col_lst]

        # Extract the rows for each unique typhoon event, keeping only the event-level columns
        event_df = claims_df[event_col_lst].drop_duplicates(subset="typhoon_num")
        # Create a DataFrame containing all prefectures (English names)
        prefecture_df = pd.DataFrame({"prefecture_eng": list(PREFECTURE_META)})
        # Cross-join the event-level and prefecture-level DataFrames to create the full grid
        # This gives us one row per typhoon event for each of the 47 prefectures
        grid_df = event_df.merge(prefecture_df, how="cross")

        # Left-join on typhoon_num and prefecture_eng to bring the published claims onto the full grid
        # Prefectures that GIROJ did not publish claims data for a given typhoon event will have NaN in the claims-related columns
        claims_df = grid_df.merge(
            claims_df[["typhoon_num", "prefecture_eng"] + claim_col_lst], on=["typhoon_num", "prefecture_eng"], how="left"
        )
        # Flag the prefectures that GIROJ actually published claims data for an event, before the fill below erases the difference
        claims_df["has_giroj_row"] = claims_df["giroj_claim_value"].notna()
        # A prefecture GIROJ didn't publish for an event received no claim payments, so its claims-related columns are zero rather than missing
        claims_df[claim_col_lst] = claims_df[claim_col_lst].fillna(0)
        # Map the English prefecture names to their corresponding Japanese names and numeric codes
        claims_df["prefecture_jpn"] = claims_df["prefecture_eng"].map(PREFECTURE_ENG_TO_JPN)
        claims_df["prefecture_num"] = claims_df["prefecture_eng"].map(PREFECTURE_NUMBER_MAP)

        # Build a lookup DataFrame from PREFECTURE_META and reset the index (English prefecture names) as a column
        meta_df = (
            pd.DataFrame.from_dict(PREFECTURE_META, orient="index")
            .rename_axis("prefecture_eng")
            .reset_index()
        )
        # Left-join on prefecture_eng to enrich every prefecture-typhoon event row with its prefecture-level metadata
        # Note that the capital coordinates are stored as tuples of (lat, lon)
        # gdp_fy2022_ym arrives here too, as every key in PREFECTURE_META is merged; compute_loss_ratio uses it later on
        claims_df = claims_df.merge(meta_df, on="prefecture_eng", how="left")

        return claims_df

    def enrich_with_trajectory_features(self, trajectory_dir, claims_df):
        """
        Compute distance/wind/pressure features from each typhoon's trajectory.

        Each typhoon's trajectory GeoJSON (Digital Typhoon) is parsed once (many
        prefectures share a typhoon), then per prefecture the shortest distance to the
        trajectory and the wind / pressure at the closest point are computed.

        Unlike the other enrichers (which merge a precomputed CSV), this one computes
        geometry **inline** via ``compute_dt_closest_approach``: the Digital Typhoon
        trajectory JSONs are local and the math is cheap, so there is no offline/online-split
        need to precompute them — in contrast to the GeoEngine features, which require the
        (network-bound, heavy) GeoEngine pipeline and are therefore cached to
        ``geoengine_features.csv`` and merged in ``enrich_with_geoengine_features``.

        Parameters
        ----------
        trajectory_dir : str
            Directory of per-typhoon trajectory GeoJSON files named
            ``{typhoon_num}.json`` (from ``TrajectoryFetcher``).
        claims_df : pd.DataFrame
            Enriched claims frame with ``typhoon_num`` and ``capital_coordinates``.

        Returns
        -------
        pd.DataFrame
            ``claims_df`` with ``closest_point_on_trajectory``, ``dt_distance_to_trajectory_km``,
            ``wind_at_closest_point`` and ``pressure_at_closest_point`` added.
        """
        logger.info("Enriching each prefecture-typhoon event row with trajectory features from Digital Typhoon")

        # Parse each unique typhoon's trajectory JSON file once and store its metadata in a dictionary
        trajectory_metadata_dict = {
            int(num): self._load_single_trajectory(trajectory_dir, int(num))
            for num in claims_df["typhoon_num"].unique()
        }

        # Per prefecture-typhoon row, compute the prefecture's distance/wind/pressure features against the corresponding typhoon's path
        # Each returned 4-tuple is unpacked into 4 columns in a DataFrame
        closest_df = claims_df.apply(
            lambda row: self._compute_dt_closest_approach(
                trajectory_metadata=trajectory_metadata_dict[int(row["typhoon_num"])],
                coords=row["capital_coordinates"]
            ),
            axis=1,
            result_type="expand"
        )
        # Rename columns to match the 4-tuple returned by _compute_dt_closest_approach
        closest_df.columns = [
            "closest_point_on_trajectory",
            "dt_distance_to_trajectory_km",
            "wind_at_closest_point",
            "pressure_at_closest_point",
        ]
        # Append the 4 new columns as a new DataFrame, leaving the caller's claims_df unmodified
        claims_df = pd.concat([claims_df, closest_df], axis=1)

        return claims_df

    def enrich_with_geoengine_features(self, ge_feature_path, claims_df):
        """
        Add the GeoEngine-derived per-prefecture features.

        Left-merges ``capital_max_wind_kt`` and ``ge_distance_to_trajectory_km`` onto
        every prefecture-typhoon row by ``(prefecture_eng, atcf_id)``. The GeoEngine
        panel is keyed by ``atcf_id`` (its native identifier — ``GeoEngineFetcher`` /
        ``GeoEngineFeatureBuilder`` never see the JMA ``typhoon_num``), and
        ``claims_df`` already carries ``atcf_id`` from ``enrich_with_atcf_id``, so the
        join needs no ``typhoon_num``. The ``ge_`` prefix distinguishes this distance
        from ``claims_df``'s own Digital-Typhoon ``dt_distance_to_trajectory_km`` (from
        ``enrich_with_trajectory_features``) — the two measure the same concept from
        different sources.

        Ordering dependency: must run **after** ``enrich_with_atcf_id`` (which puts
        ``atcf_id`` on ``claims_df``); otherwise the merge raises ``KeyError``.
        Unresolved typhoons (NaN ``atcf_id``, e.g. Sepat 2019) match nothing → NaN
        features (the panel has no NaN-``atcf_id`` rows, so there is no fan-out).

        Parameters
        ----------
        ge_feature_path : str
            Path to ``geoengine_features.csv`` (from ``GeoEngineFeatureBuilder.build_geoengine_features``).
        claims_df : pd.DataFrame
            Claims frame with ``atcf_id`` and ``prefecture_eng`` columns.

        Returns
        -------
        pd.DataFrame
            ``claims_df`` with ``capital_max_wind_kt`` and
            ``ge_distance_to_trajectory_km`` added.
        """
        logger.info(f"Enriching each prefecture-typhoon event row with GeoEngine features from {ge_feature_path}")

        # Read the GeoEngine features file
        ge_feature_df = pd.read_csv(ge_feature_path)
        # Left-join on prefecture_eng and atcf_id to enrich every prefecture-typhoon event row with its GeoEngine features
        claims_df = claims_df.merge(ge_feature_df, on=["prefecture_eng", "atcf_id"], how="left")

        return claims_df

    def compute_loss_ratio(self, claims_df):
        """
        Compute the per-prefecture-typhoon ``loss_ratio``, the legacy model's training target.

        Adds the prefecture's exposure, ``exposure_ym`` = ``gdp_fy2022_ym`` × ``GDP_PENETRATION_RATE``,
        and divides each GIAJ-scaled claim by it. The scaled claim is the numerator so that
        multiplying a predicted loss ratio by ``exposure_ym`` returns GIAJ-scaled yen, as
        ``PrefectureModel`` does. Rows with no published claim get a ``loss_ratio`` of 0.

        Parameters
        ----------
        claims_df : pd.DataFrame
            Claims frame with ``scaled_claim_value`` and ``gdp_fy2022_ym`` columns, both in
            millions of yen.

        Returns
        -------
        pd.DataFrame
            ``claims_df`` with ``exposure_ym`` and ``loss_ratio`` added.
        """
        logger.info("Computing each prefecture-typhoon event row's loss ratio from its prefecture's GDP")

        claims_df = claims_df.copy()
        # Add the prefecture's GDP-based exposure, then divide each GIAJ-scaled claim by it
        claims_df["exposure_ym"] = claims_df["gdp_fy2022_ym"] * GDP_PENETRATION_RATE
        claims_df["loss_ratio"] = claims_df["scaled_claim_value"] / claims_df["exposure_ym"]

        # Filter for any typhoons whose GIAJ-scaled claim payment exceeds its corresponding prefecture's GDP-based exposure (ie. ratio > 1)
        # This should not happen if the prefecture exposure is correctly estimated — worth a manual look
        ratio_over_one_df = claims_df.loc[claims_df["loss_ratio"] > 1, ["typhoon_num", "prefecture_eng", "loss_ratio"]]
        # If such typhoons exist, log a warning with their typhoon numbers, prefecture names and ratios
        if not ratio_over_one_df.empty:
            ratio_over_one_pairs = ", ".join(
                f"{int(row.typhoon_num)} ({row.prefecture_eng}) = {row.loss_ratio:.4f}"
                for row in ratio_over_one_df.itertuples()
            )
            logger.warning(
                f"{len(ratio_over_one_df)} typhoon(s) with loss ratio > 1: {ratio_over_one_pairs}"
            )

        return claims_df

    def build_and_enrich_claims_panel(self,
                                      giroj_path="pipeline/io/giroj_claims.csv",
                                      giaj_path="pipeline/io/giaj_claims.csv",
                                      atcf_path="pipeline/io/atcf_id_map.csv",
                                      trajectory_dir="pipeline/io/trajectory_files",
                                      ge_feature_path="pipeline/io/geoengine_features.csv"):
        """
        Run the full claims pipeline: load → scale → enrich into the complete panel.

        This is the single entry point for the panel, and the single home of the
        input-path defaults; each is threaded down to the step that reads it.
        Override any of them at this call to point the pipeline at alternative
        inputs. All enrichments are left-merges, so ``claims_df`` is the full panel
        with NaN where a source has no matching row.

        Parameters
        ----------
        giroj_path : str
            Path to ``giroj_claims.csv`` (from ``GirojScraper``).
        giaj_path : str
            Path to ``giaj_claims.csv`` (from ``GiajScraper``).
        atcf_path : str
            Path to ``atcf_id_map.csv`` (from ``AtcfResolver``).
        trajectory_dir : str
            Directory of per-typhoon trajectory GeoJSON files named
            ``{typhoon_num}.json`` (from ``TrajectoryFetcher``).
        ge_feature_path : str
            Path to ``geoengine_features.csv`` (from ``GeoEngineFeatureBuilder.build_geoengine_features``).

        Returns
        -------
        pd.DataFrame
            The full ``claims_df`` (one row per prefecture × typhoon, 47 per event).
        """
        # Read the compiled GIROJ claims file and keep only the typhoon rows
        giroj_df = self.load_giroj_claims(giroj_path)

        # Read the compiled GIAJ claims file and compute the per-typhoon GIROJ/GIAJ ratio
        ratio_df = self.compute_giaj_ratios(giaj_path, giroj_df)
        # Scale each prefecture's GIROJ claim up to GIAJ industry level
        claims_df = self.apply_giaj_scaling(ratio_df, giroj_df)

        # Enrich each prefecture-typhoon row with its ATCF ID, expand every event to all 47 prefectures with static
        # prefecture metadata, then add Digital Typhoon trajectory features and GeoEngine features
        # The expansion must precede the feature enrichments so the added zero-claim rows receive features too
        claims_df = self.enrich_with_atcf_id(atcf_path, claims_df)
        claims_df = self.enrich_with_prefecture_metadata(claims_df)
        claims_df = self.enrich_with_trajectory_features(trajectory_dir, claims_df)
        claims_df = self.enrich_with_geoengine_features(ge_feature_path, claims_df)

        # Compute each prefecture-typhoon row's loss ratio from the event's GIAJ-scaled claim and the prefecture's GDP-based exposure
        claims_df = self.compute_loss_ratio(claims_df)

        logger.info(f"Built full claims_df: {len(claims_df)} rows, {len(claims_df.columns)} columns")

        return claims_df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _load_single_trajectory(self, trajectory_dir, typhoon_num):
        """
        Parse a single typhoon's trajectory GeoJSON from Digital Typhoon into
        trajectory coordinates (track/path points) + wind/pressure.

        Parameters
        ----------
        trajectory_dir : str
            Directory holding the ``{typhoon_num}.json`` trajectory files.
        typhoon_num : int
            Padded JMA typhoon number (e.g. 202410).

        Returns
        -------
        dict or None
            ``{"trajectory_coords", "wind_dict", "pressure_dict"}``, or None if the
            trajectory file is absent (logged and skipped, not fatal).
        """
        # Ensure that the trajectory JSON file exists for this typhoon; if not, log a warning and return None
        file_path = Path(trajectory_dir) / f"{typhoon_num}.json"
        if not file_path.exists():
            logger.warning(f"No trajectory JSON for typhoon {typhoon_num} at {file_path}")
            return None

        # Load the file with Digital Typhoon's native schema
        with open(file_path, encoding="utf-8") as f:
            typhoon_data = json.load(f)

        # Initialise an empty list to store the typhoon's trajectory coordinates stored as tuples of (lon, lat)
        trajectory_coords = []
        # Initialise empty dictionaries to store wind and pressure values keyed by coordinate
        wind_dict = {}
        pressure_dict = {}
        # Run a for loop for each time-stamped feature in the typhoon's trajectory, explicitly sorted by time
        # This ensures that the trajectory coordinates are in chronological order
        for feature in sorted(typhoon_data["features"], key=lambda f: f["properties"]["time"]):
            coord = tuple(feature["geometry"]["coordinates"])
            trajectory_coords.append(coord)
            wind_dict[coord] = feature["properties"]["wind"]
            pressure_dict[coord] = feature["properties"]["pressure"]

        # Create a dictionary with the trajectory's metadata
        trajectory_metadata = {
            "trajectory_coords": trajectory_coords,
            "wind_dict": wind_dict,
            "pressure_dict": pressure_dict
        }

        return trajectory_metadata

    def _compute_dt_closest_approach(self, trajectory_metadata, coords):
        """
        Apply the missing-trajectory policy, then delegate the geometry to
        ``compute_dt_closest_approach`` in ``pipeline/utils/geo_utils`` (``dt`` = Digital Typhoon,
        the source of the trajectory GeoJSON this operates on).

        When the typhoon has no trajectory file (``trajectory_metadata is None``),
        return NaN/None values so the prefecture-typhoon row survives; otherwise
        the pure geometry util (which assumes a real trajectory) computes them.

        Parameters
        ----------
        trajectory_metadata : dict or None
            Parsed Digital Typhoon trajectory from ``ClaimsLoader._load_single_trajectory``
            (None if the file is missing).
        coords : tuple
            The prefecture capital's (lat, lon) coordinates.

        Returns
        -------
        tuple
            ``(closest_point, dt_distance_to_trajectory_km, wind_at_closest_point, pressure_at_closest_point)``;
            all NaN/None when ``trajectory_metadata`` is None.
        """
        # If the trajectory JSON file for a prefecture-typhoon row is absent, return NaN/Nones
        if trajectory_metadata is None:
            return None, float("nan"), float("nan"), float("nan")

        # Otherwise delegate the geometry computation
        (
            closest_point_on_trajectory, dt_distance_to_trajectory_km, wind_at_closest_point, pressure_at_closest_point
        ) = compute_dt_closest_approach(trajectory_metadata, coords)

        return closest_point_on_trajectory, dt_distance_to_trajectory_km, wind_at_closest_point, pressure_at_closest_point
