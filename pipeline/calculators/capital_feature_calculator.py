# pipeline/calculators/capital_feature_calculator.py
import pandas as pd
from shapely.geometry import Point, Polygon, MultiPolygon, LineString
from shapely.ops import nearest_points
import logging
from pipeline.utils import distance_between_points_km
from pipeline.setup import PREFECTURE_META

logger = logging.getLogger(__name__)

class CapitalFeatureCalculator:
    """
    Derive the per-prefecture features the loss model consumes, each measured at that
    prefecture's capital.

    Two features, one per public method, both answering "how did this storm treat this capital?":

    - ``capital_max_wind_kt`` — the highest wind band threshold whose lifetime footprint
      (from ``SwathMerger``) contains the capital. The loss model's single regressor.
    - ``ge_distance_to_trajectory_km`` — how close the storm's track passed to the capital. Used
      to rank prefectures by proximity and to match historical analogues. The ``ge_`` prefix
      distinguishes it from ``dt_distance_to_trajectory_km``, the same concept computed from
      Digital Typhoon data by ``compute_dt_closest_approach`` — the two never meet, but a claims
      row can carry both.

    Simplification worth knowing: exposure is evaluated at **one point per prefecture** — its
    capital — which then stands for the whole prefecture. A large prefecture whose capital sits
    just outside the 34 kt footprint scores 0 even if much of its area was inside it, and a small
    one whose capital is barely inside scores that band in full. The capital is a proxy for where
    population and insured value concentrate, not a measure of how much area the storm covered.

    Parameters
    ----------
    None

    Usage
    -----
    >>> calculator = CapitalFeatureCalculator()
    >>> capital_wind_df = calculator.compute_max_wind(merged_swath_df)
    >>> capital_distance_df = calculator.compute_distance_to_track(df_interpolated)

    Workflow
    --------
    1. ``compute_max_wind`` takes the single-row lifetime footprint from ``SwathMerger``, and for
       each capital scans the wind band thresholds from highest to lowest, returning the first
       whose footprint contains it.
    2. ``compute_distance_to_track`` strings the track points into a ``LineString``
       and measures each capital's shortest distance to it.
    3. Both return one row per prefecture keyed on ``prefecture_eng``, which
       ``GeoEngineFeatureBuilder`` merges into the feature frame.
    """
    def __init__(self):
        pass

    def compute_max_wind(self, merged_swath_df):
        """
        Compute ``capital_max_wind_kt`` per prefecture capital, for every prefecture in ``PREFECTURE_META``.

        Parameters
        ----------
        merged_swath_df : pd.DataFrame
            Single-row DataFrame from ``SwathMerger.merge`` — one merged ``wind_swath_XX``
            footprint per wind band threshold.

        Returns
        -------
        pd.DataFrame
            One row per prefecture with ``prefecture_eng`` and ``capital_max_wind_kt``, left
            **null** where the capital sits outside every footprint. ``GeoEngineFeatureBuilder``
            fills those nulls to 0 so the loss model always receives a numeric regressor — a
            convenience for downstream consumers rather than a modelling signal, and one that
            makes "the storm brought no wind here" and "this capital was never covered by any
            band" indistinguishable downstream.
        """
        # Extract the storm's lifetime footprints across all wind band thresholds from the single-row DataFrame
        merged_swath_row = merged_swath_df.iloc[0]

        # Initialise an empty list to hold the capital wind result dictionaries for each prefecture
        capital_wind_dict_lst = []
        # Run a for loop for each prefecture and its metadata to assess its capital's maximum wind band threshold
        for prefecture_eng, metadata in PREFECTURE_META.items():
            # Compute the highest wind band threshold whose lifetime footprint contains the prefecture capital at any point in time
            capital_max_wind_kt = self._highest_wind_swath(
                merged_swath_row, coords=metadata["capital_coordinates"]
            )
            capital_wind_dict = {
                "prefecture_eng": prefecture_eng,
                "capital_max_wind_kt": capital_max_wind_kt
            }
            capital_wind_dict_lst.append(capital_wind_dict)

        capital_wind_df = pd.DataFrame(capital_wind_dict_lst)

        # Log the number of prefectures for which a valid capital_max_wind_kt was computed
        num_valid_prefectures = int(capital_wind_df["capital_max_wind_kt"].notna().sum())
        logger.info(
            f"{merged_swath_df['atcf_id'].iloc[0]}: "
            f"Computed valid capital_max_wind_kt for {num_valid_prefectures} prefectures"
        )

        return capital_wind_df

    def compute_distance_to_track(self, df_interpolated):
        """
        Compute ``ge_distance_to_trajectory_km`` per prefecture capital, for every prefecture in ``PREFECTURE_META``.

        The storm's path is the ``LineString`` through its track points, so the
        distance is measured to the **whole path**, not to the nearest track point — a capital
        the eye passed between two 6-h positions is correctly measured to that mid-segment
        crossing rather than to either endpoint.

        The lon/lat separation is scaled axis-by-axis via ``distance_between_points_km`` rather
        than with a single latitude-based constant, which would over-state any east-west
        separation — a degree of longitude is ~91 km at Tokyo's latitude, not ~111 km.

        Parameters
        ----------
        df_interpolated : pd.DataFrame
            Output of ``IsotachInterpolator.interpolate()`` — one row per track point, with the
            storm centre as a shapely ``Point`` in ``geometry``.

        Returns
        -------
        pd.DataFrame
            One row per prefecture with ``prefecture_eng`` and ``ge_distance_to_trajectory_km``.
        """
        # Connect the chronologically ordered track points into the storm's path
        track_path = LineString(df_interpolated["geometry"].tolist())

        # Initialise an empty list to hold the capital distance result dictionaries for each prefecture
        capital_distance_dict_lst = []
        # Run a for loop for each prefecture and its metadata to measure its capital's shortest distance to the path
        for prefecture_eng, metadata in PREFECTURE_META.items():
            # Swap (lat, lon) to (lon, lat) for the capital coordinates
            lat, lon = metadata["capital_coordinates"]
            point = Point(lon, lat)
            # Find the closest point on the path to the capital
            nearest_point_on_track = nearest_points(point, track_path)[1]
            # Calculate the distance from the capital to its closest point on the track path, in km
            ge_distance_to_trajectory_km = distance_between_points_km(
                point, nearest_point_on_track
            )
            capital_distance_dict = {
                "prefecture_eng": prefecture_eng,
                "ge_distance_to_trajectory_km": ge_distance_to_trajectory_km
            }
            capital_distance_dict_lst.append(capital_distance_dict)

        capital_distance_df = pd.DataFrame(capital_distance_dict_lst)

        # Log the number of prefectures for which a valid ge_distance_to_trajectory_km was computed
        num_valid_prefectures = int(capital_distance_df["ge_distance_to_trajectory_km"].notna().sum())
        logger.info(
            f"{df_interpolated['atcf_id'].iloc[0]}: "
            f"Computed valid ge_distance_to_trajectory_km for {num_valid_prefectures} prefectures"
        )

        return capital_distance_df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _highest_wind_swath(self, merged_swath_row, coords):
        """
        Return the highest wind band threshold (in knots) whose lifetime footprint contains the
        given coordinates, or None if they lie outside every one of them.

        Scanning from the highest threshold downward and returning the **first** hit is only
        equivalent to "the strongest wind this point experienced" because the footprints are
        **nested** — ``wind_swath_64`` sits inside ``wind_swath_50``, which sits inside
        ``wind_swath_34``. That nesting comes from the wind field itself: anywhere feeling 64 kt
        is by definition also feeling 50 kt.

        Parameters
        ----------
        merged_swath_row : pd.Series
            The single row of ``merged_swath_df`` produced by ``SwathMerger.merge``, carrying one
            ``wind_swath_XX`` footprint per wind band threshold.
        coords : tuple
            (lat, lon) of the point (e.g. a prefecture capital). Swapped to (lon, lat)
            internally to match shapely's axis order.

        Returns
        -------
        int or None
            The highest wind band threshold whose footprint contains the point, or None if the
            point sits outside all of them.
        """
        # Swap (lat, lon) to (lon, lat) for a given point (e.g. a prefecture capital)
        point = Point(coords[1], coords[0])

        # Retrieve the column names across different wind band thresholds, then sort by the threshold value in descending order
        # This is such that the first whose lifetime footprint contains the point is the strongest wind the point experienced
        swath_cols = sorted(
            [c for c in merged_swath_row.index if "wind_swath_" in c],
            key=lambda c: -int(c.split("_")[-1])
        )
        # Run a for loop for each wind band threshold in descending order
        for col in swath_cols:
            # Retrieve the geometry of the current threshold's lifetime footprint, which is the result of merging its corresponding swaths and bridges across all track points
            # This is typically a Polygon but can sometimes be a MultiPolygon, when the storm's coverage at that
            # threshold is genuinely disjoint (it dropped below and later recovered above the threshold)
            geom = merged_swath_row[col]

            # If the point is contained in the Polygon or any of the MultiPolygon's constituent Polygons, return the threshold value immediately
            if isinstance(geom, Polygon) and geom.contains(point):
                capital_max_wind_kt = int(col.split("_")[-1])
                return capital_max_wind_kt
            elif isinstance(geom, MultiPolygon) and any(
                polygon.contains(point) for polygon in geom.geoms
            ):
                capital_max_wind_kt = int(col.split("_")[-1])
                return capital_max_wind_kt

        # If the point lies outside every lifetime footprint across wind band thresholds, return None
        return None
