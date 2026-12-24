# pipeline/calculators/isotach_interpolator.py
import pandas as pd
from shapely import wkt
from shapely.affinity import scale
from shapely.geometry import Point, Polygon
from shapely.ops import nearest_points
import logging
from pipeline.utils import km_per_degree_lon

logger = logging.getLogger(__name__)

KM_PER_DEGREE_LAT = 111.32

class IsotachInterpolator:
    """
    Interpolate the wind isotachs GeoEngine leaves out of its sparse cyclone wind-swath data.

    GeoEngine publishes only **three** wind swaths per track point (the 34/50/64 kt wind
    band thresholds), so ``capital_max_wind_kt`` — the loss model's single regressor — could
    otherwise take only four values (0/34/50/64). This class manufactures the missing
    swaths (40, 45, 55, 60, and 70+ in 5 kt steps up to the storm's peak) by interpolating
    between the ones GeoEngine does publish, giving that feature real granularity.

    Think of one track point's wind field as a hill with the eye at the summit: GeoEngine
    hands over a contour map with three lines drawn, and this class adds a contour at the
    summit (from ``rad_mx_wnd``) and then sketches in every contour between.

    Terminology (kept consistent with ``geoengine_fetcher``): an **isotach** is a line of constant
    wind speed, realised here as a **wind swath** — the polygon — at a given **wind band threshold**,
    the kt level defining it; a **6-h wind band** is that swath's interval nature. A swath has one of
    three provenances: **real** (published by GeoEngine at 34/50/64 kt), the **max-wind circle**
    (synthesised here from ``rad_mx_wnd``), or **interpolated** (derived from two others). The first
    two are collectively the **known** swaths — everything present before interpolation begins, and
    the only thing interpolation is ever allowed to anchor on. The max-wind circle is **not
    guaranteed**: it needs ``rad_mx_wnd``, which GeoEngine withholds on forecast tracks, so a live
    storm's known swaths are its real ones alone.

    Parameters
    ----------
    None

    Usage
    -----
    >>> interpolator = IsotachInterpolator()
    >>> df_interpolated, wind_speed_bins = interpolator.interpolate(assembled_df)

    Workflow
    --------
    1. Parse WKT geometry strings to Shapely objects.
    2. Generate max-wind circles from ``rad_mx_wnd``, where that radius is available at all.
    3. Build the full list of wind band thresholds (34–max in 5 kt steps).
    4. Pre-create a ``wind_swath_XX`` column for every wind band threshold, so the
       schema is uniform regardless of which bands the storm actually reached.
    5. Slot each row's max-wind circle onto the **largest wind band threshold its own
       ``max_wind_speed`` actually reaches** — never a threshold above it, never for a row
       below the lowest threshold, and never over a threshold real GeoEngine data
       already occupies (see ``_resolve_max_wind_circle_column``).
    6. Interpolate each missing intermediate swath from the nearest pair of known swaths
       bracketing it.
    """
    def __init__(self):
        pass

    def interpolate(self, assembled_df):
        """
        Run the full isotach interpolation pipeline.

        Parameters
        ----------
        assembled_df : pd.DataFrame
            **One storm's assembled frame** — the output of ``GeoEngineFetcher._assemble``:
            one row per track point (chronological), carrying the storm-centre ``geometry``
            (POINT, as WKT on entry), the pivoted ``wind_swath_34/50/64`` wind swaths
            (also WKT) for that point, plus ``rad_mx_wnd`` and ``max_wind_speed``.

            The two halves of a row describe **different kinds of time** (see the time-column
            note at the top of ``geoengine_fetcher``): the track point is the **instantaneous**
            on-path centre at time T, whereas each wind swath is a **6-h wind band**
            ``[observed_start_time, observed_end_time]`` — an area swept over an interval, not a
            snapshot. Assembly keys on ``observed_end_time``, so every row pairs the point at T
            with the band **ending** at T (the trailing 6-h band). Read every ``wind_swath_XX``
            here — real or interpolated — as "the area swept over the 6 hours up to this point's
            time", never as an instantaneous snapshot.

            The name is deliberately **source-agnostic**. ``GeoEngineFetcher`` returns this
            same shape under two names, and both are valid inputs here:

            - ``df_best`` (from ``load_best`` / ``load_all_best``) — best-track data: the
              post-season, quality-controlled reconstruction of what the storm actually did.
              This is the historical training signal.
            - ``df_forecast`` (from ``load_forecast``) — forecast-track data: what the latest
              model run *predicts*, deduplicated to one row per step. This is the live storm.

            The fetcher keeps those names apart because their **provenance** differs (observed
            vs predicted; a single run vs the latest of many). But once assembled they are
            structurally identical — same columns, same one-row-per-track-point grain — because
            both paths key assembly on ``observed_end_time``. That equivalence is the whole
            point: the same feature builder runs over both, so a live storm's features are
            derived by *the same code* as the historical ones the model was trained on.

            **One derivation gap, in the data rather than the code.** GeoEngine serves
            ``rad_mx_wnd = -999`` (its missing-data sentinel) on every forecast-track row, so a live
            storm gets **no max-wind circle on any row** while a historical storm gets one on nearly
            all of them. A live storm's swath coverage is therefore coarser: wind band thresholds above its
            highest real band have no upper anchor and stay unfilled, and a row whose
            ``max_wind_speed`` floors onto 40 or 45 kt — thresholds GeoEngine never publishes — gets
            no swath there at all. This under-states ``capital_max_wind_kt`` on the live path
            relative to training. Fabricating the circle from the sentinel would be far worse (a
            ~999 km ellipse), so the gap is accepted until a forecast radius source is found.

        Returns
        -------
        tuple[pd.DataFrame, list[int]]
            ``(df_interpolated, wind_speed_bins)`` — the input frame with ``geometry`` and the
            swath columns parsed to shapely objects, a ``max_wind_circle`` column added, and one
            ``wind_swath_XX`` column per wind band threshold; plus the thresholds themselves,
            which ``SwathMerger`` needs to know which columns to union.
        """
        df = assembled_df.copy()
        # Parse the storm-centre geometries from WKT to shapely objects
        df["geometry"] = df["geometry"].apply(wkt.loads)
        # Parse the wind-threshold polygon geometries from WKT to shapely objects (if present)
        for col in [c for c in df.columns if "wind_swath_" in c]:
            df[col] = df[col].apply(
                lambda x: wkt.loads(x) if pd.notnull(x) else None
            )

        # Run a for loop for each row (track point) to generate the geometry of its synthetic, innermost wind swath (the max-wind circle)
        df["max_wind_circle"] = [
            self._generate_max_wind_circle_geom(row)
            for _, row in df.iterrows()
        ]

        # Build the base list of wind speed bins in ascending order by combining GeoEngine's real published thresholds with the interpolated ones in ~5 kt steps
        wind_speed_bins = [34, 40, 45, 50, 55, 60, 64]
        # Find the storm's global maximum wind speed across all track points (peak intensity)
        maxx_wind_speed = df["max_wind_speed"].max()
        # Then extend the base list to add all 5-kt steps - above 64 kt and up to the storm's peak intensity - to comfortably cover it
        wind_speed_bins.extend(range(70, int(maxx_wind_speed) + 5, 5))

        # Run a for loop for each wind band threshold in the wind speed bins
        # Recall that at this point the DataFrame has only the three real GeoEngine columns (wind_swath_34/50/64) plus the synthetic max_wind_circle
        # Hence we pre-create the remaining wind_swath_XX columns, filled with None for now, to account for all wind band thresholds and ensure a uniform schema for downstream processing
        for threshold in wind_speed_bins:
            col = f"wind_swath_{threshold}"
            if col not in df.columns:
                df[col] = None

        # Run a for loop for each row (track point) to decide which wind_swath_XX column (if any) its max-wind circle should occupy
        for idx, row in df.iterrows():
            target_col = self._resolve_max_wind_circle_column(row, wind_speed_bins)
            # If the function returns a non-null target column name and the max-wind circle is present,
            # assign its geometry to that column for this row
            if target_col is not None and pd.notnull(row["max_wind_circle"]):
                df.at[idx, target_col] = row["max_wind_circle"]
        # Run a for loop for each row (track point) to fill in the missing, intermediate wind_swath_XX columns by interpolation
        for idx, row in df.iterrows():
            df.loc[idx] = self._generate_wind_isotachs(row, wind_speed_bins)

        df_interpolated = df

        return df_interpolated, wind_speed_bins

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _generate_max_wind_circle_geom(self, row):
        """
        Synthesise the storm's **innermost** wind swath at one track point: a circle of
        radius ``rad_mx_wnd`` (the radius of maximum wind, in km) centred on the eye.

        GeoEngine's published bands stop at 64 kt, so for a storm whose core is stronger
        there is nothing to interpolate *toward* above 64 — every intermediate swath
        needs an upper anchor. This circle is that anchor: the area feeling roughly the
        storm's peak wind at this moment. ``_resolve_max_wind_circle_column`` then slots it onto
        the largest wind band threshold this point's ``max_wind_speed`` actually reaches.

        The circle is built as an **ellipse in degree space**, which is what makes it a true circle
        on the ground. A degree of longitude is shorter than a degree of latitude (by ``cos(latitude)``),
        so buffering by a single degree-radius would produce a shape squashed east-west — by ~9% at
        Okinawa's latitude and ~29% at Hokkaido's. Scaling the two axes independently removes that
        distortion at every latitude.

        Caveat worth knowing: ``rad_mx_wnd`` is an **instantaneous** attribute of the track point,
        so this circle is a snapshot — unlike the real ``wind_swath_XX`` bands beside it, which are
        6-h swept areas (and so are elongated along the track). Interpolating between the two
        therefore mixes an instant with intervals; it is an accepted approximation.

        **No radius, no circle.** GeoEngine serves ``-999`` as its missing-data sentinel, and every
        forecast-track row carries it (best-track rows always carry a real radius). A negative radius
        would scale into a perfectly valid — and enormous, ~999 km — ellipse that nothing downstream
        would flag, so a non-positive or null radius returns None instead. See ``interpolate`` for
        what that costs the live path.

        Parameters
        ----------
        row : pd.Series
            One track point, with ``rad_mx_wnd`` (km), ``geometry`` (a shapely Point storm
            centre) and any already-parsed ``wind_swath_XX`` polygons. Its ``.index`` is the
            frame's column labels, which is how the swath columns are discovered.

        Returns
        -------
        shapely.geometry.Polygon or None
            An ellipse in degree space centred on the storm's eye — a circle of radius
            ``rad_mx_wnd`` km on the ground — or None when ``rad_mx_wnd`` is unavailable.
        """
        # Extract the track point's radius of maximum wind (km) from the row
        rad_mx_wnd = row['rad_mx_wnd']
        # If it is missing or negative, the max-wind circle cannot be drawn and returns None
        # Note that every row in a live storm's forecast-track data carries -999 for rad_mx_wnd, which will scale the storm centre into an enormous but meaningless ellipse
        if pd.isnull(rad_mx_wnd) or rad_mx_wnd <= 0:
            return None

        # The radius of maximum wind is in km; the provided geometry of the storm centre is in degrees (lon, lat)
        # Note that the measurements of latitude and longitude are usually in degrees:
        #  - Latitude: 1 degree is the distance from one parallel (horizontal line) to the next, which is approximately constant at ~111 km
        #  - Longitude: 1 degree is the distance from one meridian (vertical line) to the next, which varies in km with latitude (shrinks toward the poles)
        # Convert the radius both ways and keep both — they become the two semi-axes of the ellipse centered on the storm's eye
        # Because a longitude degree <= a latitude degree in distance always, the east-west radius needs more degrees to cover the same km
        radius_deg_lat = rad_mx_wnd / KM_PER_DEGREE_LAT # Convert the radius from km to degrees latitude
        radius_deg_lon = rad_mx_wnd / km_per_degree_lon(lat=row['geometry'].y) # Convert the radius from km to degrees longitude, accounting for latitude

        # Retrieve the column names across different wind band thresholds with valid polygon geometries populated for this track point
        # Then sort by the threshold value in ascending order (overriding the original order in DataFrame)
        swath_cols = sorted(
            [c for c in row.index if "wind_swath_" in c and pd.notnull(row.get(c))],
            key=lambda c: int(c.split("_")[-1])
        )
        # End goal: Derive a target vertex count for the synthetic max-wind circle such that it carries
        # comparable detail to the real GeoEngine wind-threshold polygons that sit alongside it
        # This governs the circle's own point-in-polygon fidelity at its own wind band threshold

        # If there are any real GeoEngine wind-threshold polygons present, sample the tightest one associated with the highest wind band threshold;
        # otherwise set it to None - e.g. an early/late track point below 34 kt over the entire trailing 6-h interval
        geom = row[swath_cols[-1]] if swath_cols else None
        # If the geometry is a shapely Polygon, extract the number of vertices in its exterior ring;
        # otherwise, fall back to a default vertex count of 32 - e.g. a MultiPolygon
        num_vertices = len(geom.exterior.coords) if isinstance(geom, Polygon) else 32

        # shapely's resolution counts segments per quarter circle, so divide the target vertex count by 4
        quad_segments = num_vertices // 4
        # Buffer the storm centre into a unit circle (1-degree radius) with the target vertex count as .buffer() only accepts one radius
        unit_circle = Point(row['geometry'].x, row['geometry'].y).buffer(1.0, resolution=quad_segments)
        # Scale the unit circle into an ellipse with the correct degree radii for latitude and longitude, i.e. a true circle on the ground
        max_wind_circle = scale(
            unit_circle,
            xfact=radius_deg_lon,
            yfact=radius_deg_lat,
            origin=(row['geometry'].x, row['geometry'].y)
        )

        return max_wind_circle

    def _resolve_max_wind_circle_column(self, row, wind_speed_bins):
        """
        Decide which ``wind_swath_XX`` column (if any) one track point's synthetic max-wind circle
        should occupy.

        Floors ``max_wind_speed`` to the largest wind band threshold this row's own peak actually
        reaches, so the circle never claims a threshold the storm hasn't hit. A row weaker than
        the lowest threshold gets no circle at all — if the peak itself doesn't reach it, nowhere
        on that row does either, so placing one there would misrepresent coverage that isn't real.
        A threshold that already holds a real GeoEngine polygon is left untouched — real data
        always wins over the synthetic circle.

        Parameters
        ----------
        row : pd.Series
            One track point, with ``max_wind_speed`` and any already-parsed ``wind_swath_XX``
            polygons.
        wind_speed_bins : list[int]
            The storm's wind band thresholds, ascending.

        Returns
        -------
        str or None
            The target column name, or None if this row should get no circle (its
            ``max_wind_speed`` is below the lowest wind band threshold, or that threshold
            already has real data).
        """
        # Extract the track point's maximum wind speed (kt) from the row
        max_wind_speed = row["max_wind_speed"]
        # If it is null or below the lowest wind band threshold (usually 34 kt), the max-wind circle has no place to go
        if pd.isnull(max_wind_speed) or max_wind_speed < wind_speed_bins[0]:
            return None

        # Filter the wind speed bins down to every threshold that the track point's own peak actually reaches or exceeds
        # Then take the largest of those thresholds as the target column for the max-wind circle
        target = max(threshold for threshold in wind_speed_bins if threshold <= max_wind_speed)
        target_col = f"wind_swath_{target}"

        # If the target column already contains a real GeoEngine polygon for the associated wind band threshold,
        # then the max-wind circle has no place to go
        if pd.notnull(row.get(target_col)):
            return None
        # Otherwise, return the target column name for the max-wind circle to occupy

        return target_col

    def _interpolate_polygon(self, poly1, poly2, ratio):
        """
        Geometrically interpolate between two nested wind swaths.

        The two swaths have no natural pairing between their vertices, so the correspondence
        is **manufactured by projection**: for each vertex of the outer swath, its counterpart
        on the inner swath is defined as the nearest point on that swath's boundary. Every
        vertex then walks ``ratio`` of the way along its own shortest path inward, producing a
        swath that sits between the two. This is what synthesises the intermediate
        wind-threshold polygons GeoEngine does not publish (e.g. a 60 kt swath interpolated
        between the real 50 kt and 64 kt ones).

        The **outer** swath is always the reference — it supplies the vertices, so the result
        inherits its vertex count and, importantly, its along-track elongation. Anchoring on the
        inner swath instead would drag every intermediate swath toward the inner shape's
        roundness, and would collapse entirely: projecting a vertex that lies *inside* an areal
        polygon returns the vertex itself, so the interpolation would be a no-op.

        Parameters
        ----------
        poly1 : shapely.geometry.Polygon
            The **outer** swath (the lower wind band threshold) — ``ratio=0`` returns this shape.
            This ordering is a precondition, not a hint: the outer swath must be passed first.
        poly2 : shapely.geometry.Polygon
            The **inner** swath (the higher wind band threshold) — ``ratio=1`` lands on
            (approximately) this shape.
        ratio : float
            Fractional position between the two swaths, in [0, 1].

        Returns
        -------
        shapely.geometry.Polygon or None
            The interpolated swath, or None if either input is missing or is not a single
            ``Polygon`` (a ``MultiPolygon`` outer swath has no well-defined interpolation).
            Reporting the None is left to ``_generate_wind_isotachs``, which knows the storm,
            track point and wind band threshold the attempt belonged to.
        """
        # If either input swath is missing or is not a shapely Polygon, return None
        if not isinstance(poly1, Polygon) or not isinstance(poly2, Polygon):
            return None

        # The outer swath is the reference swath, supplying the vertex count and along-track elongation that the interpolated swath inherits
        # The inner swath is the target swath, supplying the nearest-point projection for each outer vertex to walk toward
        outer, inner = poly1, poly2
        # Retrieve the inner swath's exterior ring (boundary)
        inner_ring = inner.exterior

        # Initialise an empty list to hold the coordinates of the new interpolated polygon
        interpolated_coords = []
        # Run a for loop for each vertex in the outer swath's exterior ring
        for pt in outer.exterior.coords:
            # Find the closest point on the inner swath's boundary to the current outer swath's vertex
            nearest_point = nearest_points(Point(pt), inner_ring)[1]
            # Calculate the interpolated coordinates by walking a fraction of the way from the outer vertex to its nearest inner point
            x = (1 - ratio) * pt[0] + ratio * nearest_point.x
            y = (1 - ratio) * pt[1] + ratio * nearest_point.y
            interpolated_coords.append((x, y))

        # Create a new shapely Polygon from the interpolated coordinates
        interpolated = Polygon(interpolated_coords)

        return interpolated

    def _generate_wind_isotachs(self, row, wind_speed_bins):
        """
        Fill this track point's missing ``wind_swath_XX`` columns by interpolating between the
        nearest pair of **known** wind swaths bracketing each one — never a value this
        method itself created, and never overwriting an already-known threshold.

        Each missing threshold is computed independently: the nearest known swath below
        it and the nearest known swath above it are looked up fresh from this row's known
        data, so every interpolated swath is always exactly one hop from known data,
        regardless of how wide the gap between the two known swaths is. A threshold with
        no bracketing pair on both sides (e.g. above this row's highest known swath, or
        the row has no data at all) is left unfilled.

        Two different things leave a threshold unfilled, and only one is worth reporting. Having
        **no bracketing pair** is the normal case — it is the correct outcome above the row's
        highest known swath, and it accounts for the large majority of thresholds on a typical
        row, so it is silent. An attempt that **fails on unusable anchor geometry** is anomalous
        and is logged once per track point, listing every threshold affected.

        Parameters
        ----------
        row : pd.Series
            One track point, with any already-populated ``wind_swath_XX`` columns (real
            GeoEngine bands and/or the circle placed by ``_resolve_max_wind_circle_column``).
        wind_speed_bins : list[int]
            The storm's wind band thresholds.

        Returns
        -------
        pd.Series
            The same row, with newly interpolated ``wind_swath_XX`` values filled in
            (already-known values are left untouched).
        """
        # Retrieve the column names across different wind band thresholds with valid polygon geometries populated for this track point
        # This includes both the real GeoEngine polygons and the synthetic max-wind circle, if it was placed
        # Note that the circle is intentionally indistinguishable from real data here, as it is a legitimate anchor for interpolation
        # Then sort by the threshold value in ascending order (overriding the original order in DataFrame)
        swath_cols = sorted(
            [c for c in row.index if "wind_swath_" in c and pd.notnull(row.get(c))],
            key=lambda c: int(c.split("_")[-1])
        )
        # Create a separate list to hold the numeric wind band threshold values in the same order
        swath_col_thresholds = [int(c.split("_")[-1]) for c in swath_cols]
        # Initialise an empty list to hold the wind band threshold values whose interpolation was attempted but did not produce a polygon
        failed_threshold_lst = []

        # Run a for loop for each wind band threshold in the wind speed bins to interpolate its corresponding unknown wind-threshold polygon
        for threshold in wind_speed_bins:
            col = f"wind_swath_{threshold}"
            # If this threshold is already populated with the geometry of a real GeoEngine polygon
            # or the synthetic max-wind circle (both known), skip it — we never overwrite known data
            if col in swath_cols:
                continue

            # Otherwise, create lists of the known wind band thresholds strictly below and above the current threshold
            lower_swath_lst = [c for c, t in zip(swath_cols, swath_col_thresholds, strict=True) if t < threshold]
            upper_swath_lst = [c for c, t in zip(swath_cols, swath_col_thresholds, strict=True) if t > threshold]
            # If either list is empty, there is no bracketing pair of known wind swaths to interpolate from, so skip the current threshold
            # Since this is the normal case for most thresholds on a typical row, it is silent and unreported
            if not lower_swath_lst or not upper_swath_lst:
                continue
            # Otherwise, find the largest (from below) and smallest (from above) known wind band thresholds bracketing
            # the current threshold, and extract their numeric values
            lower_swath, upper_swath = lower_swath_lst[-1], upper_swath_lst[0]
            lower_threshold = int(lower_swath.split("_")[-1])
            upper_threshold = int(upper_swath.split("_")[-1])

            # Derive the interpolation ratio for the current threshold relative to its bracketing anchors
            # A ratio near 0 hugs the lower swath closely, while a ratio near 1 hugs the upper swath closely
            ratio = (threshold - lower_threshold) / (upper_threshold - lower_threshold)
            # Interpolate the missing polygon as a weighted average of the two bracketing polygons
            # Pass the lower (outer) swath first — _interpolate_polygon requires the outer one as poly1
            interpolated = self._interpolate_polygon(poly1=row.get(lower_swath),
                                                     poly2=row.get(upper_swath),
                                                     ratio=ratio)
            # If the interpolation returns None, it has failed on unusable anchor geometries (such as a MultiPolygon), so capture the current threshold and skip to the next iteration
            # This is distinct from the thresholds skipped above for having no bracketing pair at all - those are the normal, expected outcome
            if interpolated is None:
                failed_threshold_lst.append(threshold)
                continue
            # If the interpolation succeeds, assign the resulting polygon geometry to the current threshold's column for this row
            row[col] = interpolated

        # Log a warning once per track point if any interpolation attempts failed on unusable anchor geometries,
        # and list the affected wind band thresholds
        if failed_threshold_lst:
            logger.warning(
                f"{row['atcf_id']} at {row['observed_end_time']}: "
                f"Interpolation failed for thresholds {failed_threshold_lst} kt"
            )

        return row
