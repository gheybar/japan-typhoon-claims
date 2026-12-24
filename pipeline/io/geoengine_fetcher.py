# pipeline/io/geoengine_fetcher.py
import pandas as pd
import logging

logger = logging.getLogger(__name__)

# The Bloomberg GeoEngine client (bloomberg-geo-api) is licence-gated and not on public PyPI
# It is imported lazily in GeoEngineFetcher.__init__ so the rest of the pipeline (cached features, models, app
# history sections, tests) imports and runs without it
VENDOR_INSTALL_HINT = (
    "Live storm retrieval needs the Bloomberg GeoEngine client (bloomberg-geo-api), which is licence-gated "
    "and not on public PyPI. Install it from your licensed package index if you have access; otherwise the "
    "app runs on the cached historical GeoEngine features."
)

# GeoEngine timestamps — a SWATH row is a 6-h wind band [observed_start_time, observed_end_time]; a TRACK row is the instantaneous on-path point
# The raw columns:
#  - reference_time = when the row was produced (best-track: file receipt time = the band END; forecast-track: the model RUN)
#  - observed_start_time = the band START (wind-swath) / the instant (track-point)
#  - observed_end_time = the band END (only applicable to wind-swath; pullable for forecast-track, NOT for best-track)
BEST_SWATH_COLUMNS = [
    "atcf_id", "basin", "geometry", "max_wind_speed", "model",
    "observed_start_time", "reference_time", "storm_name", "wind_speed"
]
BEST_TRACK_COLUMNS = [
    "acquisition_time", "atcf_id", "basin", "depth", "geometry",
    "max_wind_speed", "min_press", "model", "observed_start_time", "otr_press",
    "rad_mx_wnd", "rad_otrpres", "reference_time", "storm_name", "storm_spd"
]
# We assemble everything on ONE key, observed_end_time, so deduplication/pivot/merge are uniform across wind-swath vs track-point and best-track vs forecast-track
# It means "the band end for swaths, the instant for tracks", so the merge always pairs the point at T with the band ENDING at T (the trailing 6-h band)
# Each fetch supplies it (see the fetch_* methods): forecast swath natively pulls it; best swath copies reference_time (its band end);
# both tracks copy observed_start_time (a synthetic join key = the instant, not a real interval end)
FORECAST_SWATH_COLUMNS = BEST_SWATH_COLUMNS + ["observed_end_time"]
FORECAST_TRACK_COLUMNS = BEST_TRACK_COLUMNS

# Default query window (2011 = earliest GIROJ typhoon, through far-future forecasts)
# Used ONLY by the forecast/live path (fetch_forecast_*), which passes no time range into the query builder
# The best/historical path derives a tight per-ATCF-ID-year window instead (see _time_range_for_atcf_ids)
DEFAULT_TIME_RANGE = {"start": "2011-01-01", "end": "2099-09-30"}

class GeoEngineFetcher:
    """
    Fetch cyclone wind-swath + track-point data from the Bloomberg GeoEngine API and
    assemble it into the per-track-point frame the feature builder expects.

    Owns *all* GeoEngine IO. Two kinds of data are served: **best** (historical)
    and **forecast** (live). The public ``load_*`` methods return a ready-to-use
    assembled frame — ``df_best`` (historical) / ``df_forecast`` (live) — (``geometry`` WKT,
    ``wind_swath_XX`` columns, ``rad_mx_wnd``, ``max_wind_speed``); the raw ``fetch_*``
    methods return the unshaped query results.

    Parameters
    ----------
    None
        Uses ``bloomberg.geo.api.EngineClient`` which auto-discovers the GeoEngine
        endpoint. Raises ``ImportError`` with install guidance if that package is not
        installed (it is imported lazily, see ``VENDOR_INSTALL_HINT``).

    Usage
    -----
    >>> fetcher = GeoEngineFetcher()
    >>> df_forecast = fetcher.load_forecast("WP082026") # One live typhoon
    >>> df_best = fetcher.load_best("WP062024") # One historical typhoon
    >>> df_best_by_atcf = fetcher.load_all_best() # All historical typhoons in atcf_id_map.csv
    >>> df_best_by_atcf = fetcher.load_all_best(atcf_id_lst=["WP192019", ...]) # Ad-hoc list of ATCF IDs

    Workflow
    --------
    1. ``_build_query()`` builds the JSON query dictionary; ``fetch_*`` methods execute it.
    2. ``_assemble()`` pivots swaths into ``wind_swath_XX`` columns and merges them onto the track,
       pairing each point with the band ending at its time (the trailing 6-h band).
    3. ``load_forecast`` / ``load_best`` / ``load_all_best`` compose fetch + assemble
       (plus forecast-only latest-run dedup) into ``df_best`` (historical) / ``df_forecast`` (live).
    """
    def __init__(self):
        # Import the Bloomberg GeoEngine client only when a live session is actually requested (see VENDOR_INSTALL_HINT)
        try:
            from bloomberg.geo.api import EngineClient
        except ImportError as e:
            raise ImportError(VENDOR_INSTALL_HINT) from e
        # Initialise the GeoEngine client with SSL certification download enabled
        # This then prompts us to authenticate via https://bsso.blpprofessional.com/as/user_authz.oauth2
        self.client = EngineClient(download_ssl_cert=True)

    # ------------------------------------------------------------------
    # Public fetch methods (via GeoEngine API)
    # ------------------------------------------------------------------
    def fetch_best_swath(self, atcf_id_lst):
        """
        Fetch **best-track wind-swath** rows for the given ATCF IDs (dataset ``best_cyclones``).

        "Best" data is the post-season, quality-controlled reconstruction of a storm's
        actual life (``model="BEST"``, a single run per observation) — the historical
        training signal, as opposed to the live ``forecast_cyclones``. Each row is one
        **wind-threshold polygon** per 6-h band interval: the enclosed area experiencing
        sustained winds with speed ≥ a given band threshold.

        The time window is derived from the IDs themselves (the year is embedded in
        each), so it always matches the storms being fetched and never clips.

        Key columns (see ``BEST_SWATH_COLUMNS``)
            - ``geometry`` : POLYGON footprint of the wind band, as WKT in (lon, lat) order; ``_assemble``
              pivots it into the ``wind_swath_XX`` columns from which ``CapitalFeatureCalculator`` derives
              ``capital_max_wind_kt`` (the model's wind feature) by point-in-polygon.
            - ``wind_speed`` : the band **threshold** in knot (34/50/64) that defines each
              polygon — the wind a location *on the edge* just reaches; drives the
              nested-swath logic (higher bands sit inside lower ones).
            - ``max_wind_speed`` : the storm's peak sustained wind at its **centre**
              (storm-level metadata, not the per-location feature — contrast ``wind_speed``).
            - ``reference_time`` : the file's **receipt time** from the source, and is also the
              band END; copied to ``observed_end_time`` (the uniform assembly key).
            - ``observed_start_time`` : the band START (band end − 6h).
            - ``atcf_id`` : storm key used to slice/join batched results.

        Parameters
        ----------
        atcf_id_lst : list[str]
            ATCF identifiers to filter by.

        Returns
        -------
        pd.DataFrame
            Long by ``(observed_end_time, wind_speed)`` — one wind-threshold polygon per row.
        """
        time_range = self._time_range_for_atcf_ids(atcf_id_lst)
        logger.info(f"Fetching best-track wind swaths: atcf_id={atcf_id_lst} ({time_range})")
        query = self._build_query(dataset="best_cyclones",
                                  columns=BEST_SWATH_COLUMNS,
                                  filter_column="atcf_id",
                                  filter_values=atcf_id_lst,
                                  time_range=time_range)
        swath_df = self._execute(query)
        # best_cyclones does not return observed_end_time, but its reference_time IS the band end, so we simply make a copy
        swath_df["observed_end_time"] = swath_df["reference_time"]
        # Sort within each ATCF ID by band end (observed_end_time) and wind band threshold
        swath_df = swath_df.sort_values(by=["atcf_id", "observed_end_time", "wind_speed"]).reset_index(drop=True)

        return swath_df

    def fetch_best_track(self, atcf_id_lst):
        """
        Fetch **best-track track-point** rows for the given ATCF IDs (dataset
        ``best_cyclones_track``).

        The track companion to ``fetch_best_swath``: one row per observation time giving
        the storm **centre** — its position plus core intensity attributes. Where the swath
        describes *area* (how far each wind band reaches), the track describes the
        *centreline* the storm followed. ``_assemble`` needs both — the swath supplies the
        wind bands, the track supplies the point each band is anchored to.

        GeoEngine returns the track as a mix of per-observation-time POINT rows and redundant
        summary LINESTRING rows; the latter are dropped here so the frame is homogeneous POINT
        centres (the grain ``_assemble`` and the feature builder expect).

        The time window is derived from the IDs themselves (the year is embedded in
        each), so it always matches the storms being fetched and never clips.

        Key columns (see ``BEST_TRACK_COLUMNS``)
            - ``geometry`` : POINT storm centre, as WKT in (lon, lat) order; the ordered sequence forms
              the track LineString from which ``ge_distance_to_trajectory_km`` (a capital's distance to
              the nearest track point — model feature + similarity input) is computed.
            - ``max_wind_speed`` : centre peak sustained wind at that point (storm intensity).
            - ``min_press`` (central pressure), ``rad_mx_wnd`` (radius of maximum wind),
              ``storm_spd`` (translation speed) : descriptive intensity/size context.
            - ``observed_start_time`` : the instant of this point (best-track: == ``reference_time``);
              copied to ``observed_end_time`` (the uniform assembly key) so the point pairs with the swath
              band ending at this instant.
            - ``reference_time`` : the file's **receipt time** from the source, also the observation time
              (best-track has one run, so == the instant).
            - ``atcf_id`` : storm key used to slice/join batched results.

        Parameters
        ----------
        atcf_id_lst : list[str]
            ATCF identifiers to filter by.

        Returns
        -------
        pd.DataFrame
            One row per observation time (storm-centre POINT + intensity attributes);
            the redundant summary LINESTRING rows are dropped.
        """
        time_range = self._time_range_for_atcf_ids(atcf_id_lst)
        logger.info(f"Fetching best-track track points: atcf_id={atcf_id_lst} ({time_range})")
        query = self._build_query(dataset="best_cyclones_track",
                                  columns=BEST_TRACK_COLUMNS,
                                  filter_column="atcf_id",
                                  filter_values=atcf_id_lst,
                                  time_range=time_range)
        track_df = self._execute(query)
        # Keep only the per-observation-time POINT centres, dropping redundant summary LINESTRING rows
        track_df = track_df[~track_df["geometry"].str.contains("LINESTRING")]
        # best_cyclone_tracks does not return observed_end_time, but its observed_start_time IS the instant, so we simply make a copy
        # Note that a track-point is instantaneous (no interval) unlike a wind-swath band,
        # so we ultimately want to merge the former to the latter ending at the same instant with a uniform key
        track_df["observed_end_time"] = track_df["observed_start_time"]
        # Sort within each ATCF ID by the instant (observed_end_time)
        track_df = track_df.sort_values(by=["atcf_id", "observed_end_time"]).reset_index(drop=True)

        return track_df

    def fetch_forecast_swath(self, atcf_id_lst):
        """
        Fetch **forecast-track wind-swath** rows for the given ATCF IDs (dataset ``forecast_cyclones``).

        The live counterpart to ``fetch_best_swath``: the forecast-track dataset holds **many runs**
        (see the time-column note at the top of the module), so ``load_forecast`` deduplicates to the
        latest model run per ``observed_end_time`` before assembly. Same polygon-per-wind-threshold shape
        as the best-track swath.

        No year is embedded to bound the query, so it falls back to ``DEFAULT_TIME_RANGE``.

        Key columns (see ``FORECAST_SWATH_COLUMNS``)
            - ``geometry`` / ``wind_speed`` / ``max_wind_speed`` : as in ``fetch_best_swath``
              (threshold polygon, band threshold in kt, storm-centre peak) — feed the same
              ``capital_max_wind_kt`` feature for the live estimate.
            - ``observed_start_time`` : the band **start**.
            - ``observed_end_time`` : the band **end** — the uniform key ``load_forecast`` deduplicates on and
              ``_assemble`` pivots/merges on, matching it to the track point at that instant (trailing band).
            - ``reference_time`` : the **run**; many runs per ``observed_end_time``, so ``load_forecast``
              keeps only the latest run.
            - ``atcf_id`` : storm key.

        Parameters
        ----------
        atcf_id_lst : list[str]
            ATCF identifiers to filter by.

        Returns
        -------
        pd.DataFrame
            Long by ``(observed_end_time, reference_time, wind_speed)`` before dedup —
            several runs per ``observed_end_time``.
        """
        logger.info(f"Fetching forecast-track wind swaths: atcf_id={atcf_id_lst} ({DEFAULT_TIME_RANGE})")
        query = self._build_query(dataset="forecast_cyclones",
                                  columns=FORECAST_SWATH_COLUMNS,
                                  filter_column="atcf_id",
                                  filter_values=atcf_id_lst)
        swath_df = self._execute(query)
        # Sort within each ATCF ID by band end (observed_end_time), run (reference_time) and wind band threshold
        swath_df = swath_df.sort_values(by=["atcf_id", "observed_end_time", "reference_time", "wind_speed"]).reset_index(drop=True)

        return swath_df

    def fetch_forecast_track(self, atcf_id_lst):
        """
        Fetch **forecast-track track-point** rows for the given ATCF IDs (dataset
        ``forecast_cyclones_track``).

        The live counterpart to ``fetch_best_track`` and the track companion to
        ``fetch_forecast_swath``: storm-centre points projected by many runs rather than a single
        observed reconstruction (see the time-column note at the top of the module). The redundant
        summary LINESTRING rows GeoEngine returns alongside the points are dropped here (as in the
        best-track); the multiple runs are left for ``load_forecast`` to deduplicate to the
        latest model run per ``observed_end_time``.

        No year is embedded to bound the query, so it falls back to ``DEFAULT_TIME_RANGE``.

        Key columns (see ``FORECAST_TRACK_COLUMNS``)
            - ``geometry`` : POINT storm centre, as WKT in (lon, lat) order → track LineString
            → ``ge_distance_to_trajectory_km``.
            - ``max_wind_speed`` / ``min_press`` / ``rad_mx_wnd`` / ``storm_spd`` : centre
              intensity and size attributes, as in the best track.
            - ``observed_start_time`` : the band **start** — the instant being forecast; copied to
              ``observed_end_time`` (the uniform assembly key) so the point pairs with the band ending there.
            - ``reference_time`` : the **run**; many runs per ``observed_end_time``, so ``load_forecast``
              keeps only the latest run.
            - ``atcf_id`` : storm key.

        Parameters
        ----------
        atcf_id_lst : list[str]
            ATCF identifiers to filter by.

        Returns
        -------
        pd.DataFrame
            One row per (instant × run) (storm-centre POINT + intensity attributes) before dedup;
            the redundant summary LINESTRING rows are dropped.
        """
        logger.info(f"Fetching forecast-track track points: atcf_id={atcf_id_lst} ({DEFAULT_TIME_RANGE})")
        query = self._build_query(dataset="forecast_cyclones_track",
                                  columns=FORECAST_TRACK_COLUMNS,
                                  filter_column="atcf_id",
                                  filter_values=atcf_id_lst)
        track_df = self._execute(query)
        # Keep only the per-instant POINT centres, dropping redundant summary LINESTRING rows
        # The multi-run duplication per observed_end_time is left for load_forecast to deduplicate to the latest run
        track_df = track_df[~track_df["geometry"].str.contains("LINESTRING")]
        # forecast_cyclones_track does not return observed_end_time, but its observed_start_time IS the instant, so we simply make a copy
        # Note that a track-point is instantaneous (no interval) unlike a wind-swath band,
        # so we ultimately want to merge the former to the latter ending at the same instant with a uniform key
        track_df["observed_end_time"] = track_df["observed_start_time"]
        # Sort within each ATCF ID by the instant (observed_end_time) and run (reference_time)
        track_df = track_df.sort_values(by=["atcf_id", "observed_end_time", "reference_time"]).reset_index(drop=True)

        return track_df

    # ------------------------------------------------------------------
    # Public load methods (fetch + assemble)
    # ------------------------------------------------------------------
    def load_forecast(self, atcf_id):
        """
        Fetch + assemble one live storm's ``df_forecast`` from GeoEngine.

        The forecast holds many runs of the same forecast steps (see the time-column note at the top of the
        module), so this dedups to one row per ``observed_end_time``: for each, we keep the **latest run as
        a whole** (all rows whose ``reference_time`` equals the max for that ``observed_end_time``), so the
        swath takes *all* of that run's wind bands together — never mixing a stale higher band from a
        superseded run — and the track takes that run's single centre point.

        Deduplication and assembly both key on ``observed_end_time`` (the uniform key — the band end on the swath,
        the instant on the track), so each track-point at instant T pairs with the wind band **ending** at
        T (the trailing 6-h band), matching the best path.

        Note: because dedup keeps the latest run per valid *entity*, a track-point (latest run for its
        instant) and its trailing wind-swath band (latest run for that band) may come from different runs —
        both are the latest available forecast, so this is not staleness, just a cross-run pairing.

        Parameters
        ----------
        atcf_id : str
            ATCF identifier for the live/forecast storm (e.g. ``"WP082026"``).

        Returns
        -------
        pd.DataFrame
            ``df_forecast`` (``geometry`` WKT, ``wind_swath_34/50/64``, ``rad_mx_wnd``,
            ``max_wind_speed``).
        """
        # Wrap the single ATCF ID into a 1-element list for the list-based filtering
        swath_df = self.fetch_forecast_swath([atcf_id])
        track_df = self.fetch_forecast_track([atcf_id])
        # If GeoEngine returned no rows for this ATCF ID, log a warning and return an empty DataFrame
        if swath_df.empty or track_df.empty:
            logger.warning(f"No forecast-track data returned via GeoEngine: atcf_id={atcf_id}")
            return pd.DataFrame()

        # Deduplicate the many-run forecast to the latest run per observed_end_time (see the module time-column note)
        # Note that since this method is specifically single-storm, we intentionally make the deduplication **not** atcf_id-aware

        # Wind swath: Broadcast each observed_end_time's latest run back onto its rows, then keep only that run's rows
        # Deduplicating the whole run (not per wind band threshold) stops an observed_end_time carrying a stale higher
        # wind band threshold that an older run emitted, and leaves (observed_end_time, wind_speed) unique for the pivot in _assemble
        latest_run = swath_df.groupby("observed_end_time")["reference_time"].transform("max")
        swath_df = swath_df[swath_df["reference_time"] == latest_run]
        # Track point: One POINT centre per (instant × run), so idxmax picks that latest-run point directly
        track_df = track_df.loc[
            track_df.groupby("observed_end_time")["reference_time"].idxmax()
        ]

        df_forecast = self._assemble(swath_df, track_df)
        logger.info(f"Assembled forecast-track DataFrame: atcf_id={atcf_id} ({len(df_forecast)} track points)")

        return df_forecast

    def load_best(self, atcf_id):
        """
        Fetch + assemble one historical storm's ``df_best`` from GeoEngine.

        Ad-hoc single-storm lookup by ATCF ID. For the historical batch, use
        ``load_all_best``.

        Parameters
        ----------
        atcf_id : str

        Returns
        -------
        pd.DataFrame
            ``df_best`` for the storm.
        """
        # Wrap the single ATCF ID into a 1-element list for the list-based filtering
        swath_df = self.fetch_best_swath([atcf_id])
        track_df = self.fetch_best_track([atcf_id])
        # If GeoEngine returned no rows for this ATCF ID, log a warning and return an empty DataFrame
        if swath_df.empty or track_df.empty:
            logger.warning(f"No best-track data returned via GeoEngine: atcf_id={atcf_id}")
            return pd.DataFrame()
        df_best = self._assemble(swath_df, track_df)
        logger.info(f"Assembled best-track DataFrame: atcf_id={atcf_id} ({len(df_best)} track points)")

        return df_best

    def load_all_best(self,
                      atcf_path="pipeline/io/atcf_id_map.csv",
                      atcf_id_lst=None):
        """
        Fetch + assemble every historical storm's ``df_best`` from GeoEngine, keyed by ATCF ID,
        for every ATCF ID in ``atcf_id_map.csv`` (or an explicit list).

        Groups the ATCF IDs by the year embedded in each (``atcf_id[-4:]``) and issues
        one **tight per-year** batched query (a wide time window is much slower to scan,
        even under an atcf_id filter). Each year's frames are then sliced per ATCF ID and
        assembled. A storm GeoEngine has no rows for is logged and omitted (not fatal).

        Parameters
        ----------
        atcf_path : str
            Path to the ATCF ID mapping CSV (the source of ATCF IDs when ``atcf_id_lst`` is not provided).
        atcf_id_lst : list[str], optional
            Explicit ATCF identifiers to fetch (ad-hoc / spot checks, e.g. ``["WP142019"]``).
            If None (default), the ``atcf_id`` column of ``atcf_path`` is used
            (``dropna().unique()`` — the full historical refresh).

        Returns
        -------
        dict[str, pd.DataFrame]
            ``{atcf_id: df_best}`` for every ATCF ID GeoEngine returned data for.
        """
        # If an explicit list of ATCF IDs is not provided, read the ATCF ID mapping file to discover which typhoons to fetch
        # Recall that the mapping file is originally derived from unique typhoons in the GIROJ claims file
        if atcf_id_lst is None:
            atcf_df = pd.read_csv(atcf_path)
            # Keep only the distinct, non-null ATCF IDs (unresolved typhoons carry a blank, e.g. Sepat 2019)
            atcf_id_lst = atcf_df["atcf_id"].dropna().unique().tolist()
            logger.info(f"Discovered {len(atcf_id_lst)} ATCF IDs in {atcf_path}")
        # Otherwise directly use the explicit list (ad-hoc refresh)
        else:
            logger.info(f"Using {len(atcf_id_lst)} explicitly supplied ATCF IDs")

        # Initialise an empty dictionary to hold the mapping of years to their list of corresponding ATCF IDs
        # This allows us to batch all of a single year's typhoons into one query with a tight one-year window,
        # instead of one slow scan over a wide window
        year_to_atcf_id_lst_map = {}
        # Run a for loop for each ATCF ID to extract its last 4 characters (the year) as an integer
        for atcf_id in atcf_id_lst:
            # ATCF ID ends in its 4-digit year (AA + NN + YYYY)
            year = int(atcf_id[-4:])
            # Dictionary key is the year, and the value is a list of ATCF IDs for that year
            year_to_atcf_id_lst_map.setdefault(year, []).append(atcf_id)

        # Initialise an empty dictionary to hold the mapping of ATCF IDs to their corresponding assembled DataFrames
        df_best_by_atcf = {}
        # Run a for loop for each year's list of ATCF IDs to fetch its best-track wind-swath and track-point data via a batched query
        for year_atcf_id_lst in year_to_atcf_id_lst_map.values():
            all_swath_df = self.fetch_best_swath(atcf_id_lst=year_atcf_id_lst)
            all_track_df = self.fetch_best_track(atcf_id_lst=year_atcf_id_lst)

            # Run a for loop for each ATCF ID to slice for its swath and track DataFrames and assemble them
            for atcf_id in year_atcf_id_lst:
                single_swath_df = all_swath_df[all_swath_df["atcf_id"] == atcf_id]
                single_track_df = all_track_df[all_track_df["atcf_id"] == atcf_id]
                # If GeoEngine returned no rows for this ATCF ID, log a warning and skip it (not fatal)
                if single_swath_df.empty or single_track_df.empty:
                    logger.warning(f"No best-track data returned via GeoEngine: atcf_id={atcf_id} — omitting")
                    continue
                df_best = self._assemble(single_swath_df, single_track_df)
                logger.info(f"Assembled best-track DataFrame: atcf_id={atcf_id} ({len(df_best)} track points)")
                df_best_by_atcf[atcf_id] = df_best

        logger.info(f"Successfully loaded best-track DataFrames for {len(df_best_by_atcf)}/{len(atcf_id_lst)} typhoons")

        return df_best_by_atcf

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _build_query(self, dataset, columns, filter_column, filter_values, time_range=None):
        """
        Build a GeoEngine JSON query dictionary.

        Parameters
        ----------
        dataset : str
            Exposure dataset name (e.g. "best_cyclones").
        columns : list[str]
            Column names to retrieve.
        filter_column : str
            Column to filter on (e.g. "atcf_id" or "storm_name").
        filter_values : list[str]
            Values for the IN filter.
        time_range : dict, optional
            {"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}.
            Defaults to DEFAULT_TIME_RANGE.
        """
        # If no time range is provided, use the default wide range (2011-2099)
        if time_range is None:
            time_range = DEFAULT_TIME_RANGE

        # Create the query dictionary
        # Note that we only apply one filter on the specified column; we can technically add more filters if needed
        query = {
            "locations": [{"type": "exposure", "name": dataset}],
            "data": [{"type": "column", "name": c} for c in columns],
            "time_range": time_range,
            "filters": [
                {
                    "type": "in",
                    "lhs": {"type": "column", "name": filter_column},
                    "rhs": [{"type": "literal", "value": v}
                            for v in filter_values]
                }
            ]
        }

        return query

    def _execute(self, query):
        """
        Run a GeoEngine query dict through the client and return the result as a DataFrame.

        The single execution point every ``fetch_*`` method funnels through, keeping
        query construction (``_build_query``) separate from execution.

        Parameters
        ----------
        query : dict
            GeoEngine JSON query dictionary, as built by ``_build_query``.

        Returns
        -------
        pd.DataFrame
            The query result, converted from the GeoEngine response via ``.as_df()``.
        """
        result = self.client.query(query)
        df = result.as_df()

        return df

    def _time_range_for_atcf_ids(self, atcf_id_lst):
        """
        Derive a tight GeoEngine query window from the years embedded in the ATCF IDs.

        Every ATCF ID ends in its 4-digit year (basin ``AA`` + storm ``NN`` + year
        ``YYYY``, e.g. ``WP06`` **2024**), so the year is read off the last 4 characters
        and the window spans the earliest to latest such year. Callers that pass a single
        year's IDs (e.g. ``load_all_best``'s per-year groups) get a one-year window —
        deriving it this way keeps best queries off the wide ``DEFAULT_TIME_RANGE``, which
        GeoEngine is materially slower to scan.

        Parameters
        ----------
        atcf_id_lst : list[str]
            ATCF identifiers (e.g. ``["WP112024", ...]``); the year is taken from the
            last 4 characters of each.

        Returns
        -------
        dict
            ``{"start": "YYYY-01-01", "end": "YYYY-12-31"}`` spanning the earliest to
            latest embedded year across the IDs.
        """
        # Run a for loop for each ATCF ID to extract its last 4 characters (the year) as an integer and store them in a list
        year_lst = [int(atcf_id[-4:]) for atcf_id in atcf_id_lst]
        # Create a dictionary with a tight time range spanning the earliest to latest year in the list
        time_range = {"start": f"{min(year_lst)}-01-01", "end": f"{max(year_lst)}-12-31"}

        return time_range

    def _assemble(self, swath_df, track_df, time_key="observed_end_time"):
        """
        Combine a cyclone's wind-swath and track-point query results into one
        per-track-point ``assembled_df`` with a ``wind_swath_XX`` column per wind
        band threshold.

        Pivots ``swath_df`` into wide ``wind_swath_XX`` columns and merges them onto
        ``track_df`` on ``time_key`` (``observed_end_time`` for both paths — see the
        time-column note at the top of the module). Because ``observed_end_time`` means
        "the band end for swaths, the instant for tracks", the merge always pairs each
        track point at instant T with the band **ending** at T (the trailing 6-h band).

        Parameters
        ----------
        swath_df : pd.DataFrame
            Wind-swath rows (``time_key``, ``wind_speed``, ``geometry``).
        track_df : pd.DataFrame
            Track-point rows (``time_key`` + the columns the downstream feature builder expects).
        time_key : str
            The uniform assembly key present on both frames (``"observed_end_time"``); also the
            axis the result is sorted on.

        Returns
        -------
        pd.DataFrame
            ``track_df`` with one ``wind_swath_XX`` column added per distinct wind speed in
            ``swath_df``, sorted chronologically by ``time_key``. The three canonical thresholds
            (``wind_swath_34/50/64``) are always present, filled with ``None`` where the storm
            never reached that band — downstream code can rely on a fixed schema regardless of
            storm intensity.
        """
        # Pivot the wind-swath DataFrame so each column is a wind band threshold and the values are the
        # polygon geometries, indexed by the time key
        swath_pivot = swath_df.pivot(index=time_key, columns="wind_speed", values="geometry")
        swath_pivot.columns = [f"wind_swath_{int(threshold)}" for threshold in swath_pivot.columns]

        # Run a for loop for each canonical GeoEngine wind band threshold to make sure the corresponding column exists in the pivoted DataFrame
        for threshold in [34, 50, 64]:
            col = f"wind_swath_{threshold}"
            # If the column does not exist in the pivoted DataFrame, create it and fill it with None
            # This implies that the storm never reached that wind band threshold throughout its lifetime,
            # e.g. a weak storm has no wind_speed=64 rows at all before pivoting, so the pivot would otherwise omit wind_swath_64 entirely
            if col not in swath_pivot.columns:
                swath_pivot[col] = None
        # This ensures that every assembled_df has the same schema regardless of storm intensity

        swath_pivot = swath_pivot.reset_index()
        # Merge onto the track-point DataFrame by matching each point's instant to the band ending there
        assembled_df = track_df.merge(swath_pivot, on=time_key, how="left")
        # Sort by the time key to ensure a chronological order
        assembled_df = assembled_df.sort_values(by=time_key).reset_index(drop=True)

        return assembled_df
