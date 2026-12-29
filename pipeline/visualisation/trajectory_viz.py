# pipeline/visualisation/trajectory_viz.py
import logging

import plotly.graph_objects as go
from shapely.geometry import Polygon, MultiPolygon

from pipeline.utils import get_wind_speed_color

logger = logging.getLogger(__name__)


class TrajectoryVisualiser:
    """
    Render a typhoon's track and lifetime wind-swath footprint as a
    dark-themed Plotly map.

    Parameters
    ----------
    None

    Usage
    -----
    >>> visualiser = TrajectoryVisualiser()
    >>> fig = visualiser.generate_map(df_interpolated, merged_swath_df, title="HIGOS (2026)")
    """

    def __init__(self):
        self.theme_black = "#000000"
        self.theme_white = "#FFFFFF"
        self.theme_amber = "#FDA315"

    def generate_map(self, df_interpolated, merged_swath_df, title):
        """
        Plot the storm track (line + markers) with each wind-swath polygon
        overlaid as a filled trace, on an OpenStreetMap basemap.

        Parameters
        ----------
        df_interpolated : pd.DataFrame
            ``GeoEngineFeatureBuilder.build_features``'s track points —
            a shapely ``Point`` per row in ``geometry``.
        merged_swath_df : pd.DataFrame
            ``GeoEngineFeatureBuilder.build_features``'s lifetime footprint —
            one row, ``wind_swath_XX`` polygon columns.
        title : str
            Map title (e.g. the storm's display name and year).

        Returns
        -------
        go.Figure
        """
        fig = go.Figure()

        fig.add_trace(
            go.Scattermapbox(
                lat=df_interpolated["geometry"].apply(lambda point: point.y),
                lon=df_interpolated["geometry"].apply(lambda point: point.x),
                mode="lines+markers",
                name="Track",
                line=dict(width=3, color=self.theme_amber),
                marker=dict(size=6, color=self.theme_amber),
            )
        )

        swath_row = merged_swath_df.iloc[0]
        swath_cols = sorted(
            (c for c in merged_swath_df.columns if c.startswith("wind_swath_")),
            key=lambda c: int(c.split("_")[-1]),
        )
        for col in swath_cols:
            geometry = swath_row[col]
            # A band that never materialised is left NaN (float) by SwathMerger, and an empty
            # band can be an empty geometry — only real polygons are plottable. Guard with the
            # same isinstance test the capital-wind lookup uses, so a NaN float is skipped rather
            # than reaching .exterior.
            if not isinstance(geometry, (Polygon, MultiPolygon)) or geometry.is_empty:
                continue
            wind_kt = int(col.split("_")[-1])
            lats, lons = self._polygon_trace_coords(geometry)
            fig.add_trace(
                go.Scattermapbox(
                    lat=lats,
                    lon=lons,
                    mode="lines",
                    fill="toself",
                    name=f"{wind_kt} kt",
                    line=dict(width=1, color=get_wind_speed_color(wind_kt)),
                )
            )

        fig.update_layout(
            title=dict(text=title, font=dict(color=self.theme_amber, size=20)),
            mapbox_style="open-street-map",
            mapbox_zoom=4,
            mapbox_center=dict(
                lat=df_interpolated["geometry"].iloc[0].y,
                lon=df_interpolated["geometry"].iloc[0].x,
            ),
            paper_bgcolor=self.theme_black,
            font=dict(color=self.theme_white),
            margin=dict(r=0, t=40, l=0, b=0),
            legend=dict(font=dict(color=self.theme_white)),
        )

        return fig

    @staticmethod
    def _polygon_trace_coords(geometry):
        """Flatten a Polygon/MultiPolygon's exterior ring(s) into Scattermapbox lat/lon lists, None-separated."""
        lats, lons = [], []
        polygons = geometry.geoms if isinstance(geometry, MultiPolygon) else [geometry]
        for polygon in polygons:
            x, y = polygon.exterior.xy
            lats.extend(y)
            lats.append(None)
            lons.extend(x)
            lons.append(None)
        return lats, lons
