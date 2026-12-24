# pipeline/calculators/swath_merger.py
import pandas as pd
from shapely.ops import unary_union
import logging

logger = logging.getLogger(__name__)

class SwathMerger:
    """
    Union each wind band threshold's per-track-point wind swaths into one lifetime footprint
    for the storm.

    ``capital_max_wind_kt`` asks a **lifetime** question — did this prefecture capital ever sit
    inside the XX kt band at any point in the storm's life? — so the per-track-point swaths that
    ``IsotachInterpolator`` produces have to be collapsed into a single polygon per wind band
    threshold before ``CapitalFeatureCalculator`` can test a capital against them. That collapse is
    this class's whole job. Each threshold is handled independently: the only pairing that matters is
    the same threshold's swaths at consecutive track points.

    Whether a plain union suffices depends on the swath's **provenance** and on the spacing of the
    track points. The **real** GeoEngine bands are 6-h swept areas *intended* to tile contiguously —
    the band ending at T and the one beginning at T both contain the storm's footprint at T — so
    wherever the track points are evenly spaced they already overlap and the hull adds nothing. That
    is the common case but not a guarantee: the best-track data can carry holes where a synoptic time
    is missing, and across a hole the flanking bands cover non-adjacent intervals and can genuinely
    fall apart.

    The **max-wind circle** is the case where bridging is *always* load-bearing: an instantaneous
    disc at the storm centre with no temporal extent at all, so consecutive circles separate whenever
    the storm outruns its own radius of maximum wind. Left unbridged, the highest wind band thresholds
    would be a string of disconnected discs, and a capital lying between two of them would score 0
    despite the eye having passed overhead.

    Each consecutive pair is therefore bridged by its **convex hull**, stitching those discs into a
    continuous corridor along the track. Bridging also covers a **missing track point**, where the
    two flanking bands genuinely do not abut. It is deliberately **pairwise**: hulling every swath
    at once would fill in the concave interior of a recurving track and claim vast coverage the
    storm never had.

    Caveat worth knowing: the hull's cost and benefit are unevenly spread, across both wind band
    thresholds and track segments. Where two consecutive real bands already overlap it contributes
    nothing but convex bulge over ground the storm never crossed, inflating ``capital_max_wind_kt``
    on recurving tracks. Where the pair straddles a hole in the track-point sequence, or involves the
    instantaneous circle or a swath interpolated toward one, it is doing necessary work instead, restoring
    extent that would otherwise be missing.

    Terminology follows ``IsotachInterpolator``: a **wind swath** is the polygon, a **wind band
    threshold** the kt level defining it.

    Parameters
    ----------
    None

    Usage
    -----
    >>> merger = SwathMerger()
    >>> merged_swath_df = merger.merge(df_interpolated, wind_speed_bins)

    Workflow
    --------
    1. Seed a single-row result frame with the storm's identity (``atcf_id``).
    2. For each wind band threshold, take that threshold's swath from every track point — populated or
       null — then seed the merge with the populated ones.
    3. Bridge each consecutive pair of populated swaths with their convex hull, closing the gaps left
       by the instantaneous max-wind circles and by any holes in the track-point sequence.
    4. Merge the swaths and their bridges into one lifetime footprint per threshold.
    """
    def __init__(self):
        pass

    def merge(self, df_interpolated, wind_speed_bins):
        """
        Collapse the per-track-point wind swaths into one lifetime footprint per wind band
        threshold.

        Parameters
        ----------
        df_interpolated : pd.DataFrame
            Output of ``IsotachInterpolator.interpolate()`` — one row per track point in
            chronological order, carrying a ``wind_swath_XX`` column per wind band threshold plus
            ``atcf_id``. Best-track or forecast-track; the two are structurally identical by the time
            they reach here.
        wind_speed_bins : list[int]
            The storm's wind band thresholds, as returned alongside the frame by
            ``IsotachInterpolator.interpolate()``.

        Returns
        -------
        pd.DataFrame
            Single-row frame with ``atcf_id`` and one ``wind_swath_XX`` column per wind band
            threshold, each holding that threshold's lifetime footprint. A footprint is a
            ``MultiPolygon`` wherever the storm's coverage at that threshold is genuinely disjoint —
            it dropped below the threshold and later recovered — which is why the capital-wind lookup
            in ``CapitalFeatureCalculator`` tests for both ``Polygon`` and ``MultiPolygon``. A threshold
            the storm never reached at any track point is left null.
        """
        # Build the single-row output DataFrame: the storm's ATCF ID plus one column per wind band threshold
        columns = (
            ["atcf_id"]
            + [f"wind_swath_{threshold}" for threshold in wind_speed_bins]
        )
        result = pd.DataFrame(columns=columns)
        # The storm's ATCF ID is constant down the input DataFrame, so any row serves to read it off
        result["atcf_id"] = [df_interpolated["atcf_id"].iloc[0]]

        # Run a for loop for each wind band threshold in the wind speed bins to build its lifetime footprint
        for threshold in wind_speed_bins:
            col = f"wind_swath_{threshold}"
            # Create a list of the swaths at this threshold in chronological order, regardless of whether they are populated or null
            polygon_lst = df_interpolated[col].tolist()

            # Initialise a list to accumulate geometries of the swaths and their bridges for this threshold that will be merged into one lifetime footprint
            # Start with every populated swath (real/synthetic/interpolated) so that even one with no populated neighbour still reaches the footprint
            to_merge_lst = [polygon for polygon in polygon_lst if pd.notnull(polygon)]

            # Run a for loop for each consecutive pair of track points and their corresponding wind-swath polygons through time
            for i in range(len(polygon_lst) - 1):
                # If both swaths are populated with valid polygon geometries, bridge them with a convex hull to turn them into a continuous corridor
                # For two real canonical GeoEngine swaths whose intervals genuinely abut, the hull is mostly redundant;
                # It earns its place if it involves the instantaneous, synthetic max-wind circle, a swath interpolated towards one,
                # or if the track-point sequence has a hole and the intervals are NOT adjacent
                if pd.notnull(polygon_lst[i]) and pd.notnull(polygon_lst[i + 1]):
                    hull = unary_union([polygon_lst[i], polygon_lst[i + 1]]).convex_hull
                    to_merge_lst.append(hull)
                # If either swath (or both) is null, no bridge is formed - whichever of the pair is populated already sits in to_merge_lst and its own area survives
                # This correctly preserves the storm's footprint as a MultiPolygon when it drops below and later recovers above the threshold,
                # rather than compacting away the nulls and claiming a single contiguous area spanning the intervening gap

            # Merge the swaths and their bridges into this threshold's single lifetime footprint
            # An empty list means the storm never reached this threshold, so the column is left null
            if to_merge_lst:
                result.at[0, col] = unary_union(to_merge_lst)

        merged_swath_df = result

        return merged_swath_df
