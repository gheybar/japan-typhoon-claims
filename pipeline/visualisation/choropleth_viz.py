# pipeline/visualisation/choropleth_viz.py
import json
import logging
from pathlib import Path

import folium
import branca.colormap as branca_colormap

from pipeline.setup import PREFECTURE_JPN_TO_ENG

logger = logging.getLogger(__name__)


class ChoroplethVisualiser:
    """
    Render a historical typhoon's per-prefecture claims as a folium
    choropleth, overlaid with its Digital Typhoon track.

    Parameters
    ----------
    geojson_path : str
        Path to the prefecture boundary GeoJSON.
    trajectory_dir : str
        Directory of per-typhoon trajectory GeoJSON files (produced by
        ``TrajectoryFetcher``, the same source ``ClaimsLoader`` reads).

    Usage
    -----
    >>> visualiser = ChoroplethVisualiser()
    >>> storm_map = visualiser.generate_choropleth(training_panel, typhoon_num=201915)
    """

    def __init__(self, geojson_path="pipeline/io/japan_prefectures_simplified.json",
                 trajectory_dir="pipeline/io/trajectory_files"):
        self.geojson_path = geojson_path
        self.trajectory_dir = trajectory_dir

    def generate_choropleth(self, training_panel, typhoon_num):
        """
        Build the choropleth + track map for one historical typhoon.

        Parameters
        ----------
        training_panel : pd.DataFrame
            History panel (``load_claims_panel``), filtered internally to
            ``typhoon_num``.
        typhoon_num : int
            JMA typhoon number to display.

        Returns
        -------
        folium.Map
        """
        prefecture_geojson = self._load_labelled_geojson()
        claims_by_prefecture = (
            training_panel[training_panel["typhoon_num"] == typhoon_num]
            .set_index("prefecture_eng")["claim_value"]
        )

        storm_map = folium.Map(location=[36.2, 138.2], zoom_start=5, tiles="cartodbpositron")

        colormap = branca_colormap.linear.YlOrRd_09.scale(
            claims_by_prefecture.min(), claims_by_prefecture.max()
        )
        colormap.caption = "Claim value (¥mn)"

        folium.GeoJson(
            prefecture_geojson,
            style_function=lambda feature: {
                "fillColor": colormap(
                    claims_by_prefecture.get(feature["properties"]["prefecture_eng"], 0)
                ),
                "color": "black",
                "weight": 1,
                "fillOpacity": 0.7,
            },
            tooltip=folium.GeoJsonTooltip(fields=["prefecture_eng"]),
        ).add_to(storm_map)
        colormap.add_to(storm_map)

        self._add_track(storm_map, typhoon_num)

        return storm_map

    def _load_labelled_geojson(self):
        """
        Load the prefecture geojson and tag each feature with
        ``prefecture_eng``, derived from the Japanese ``nl_name_1`` via
        ``PREFECTURE_JPN_TO_ENG`` — the source file's own ``name_1`` field
        is inconsistent (a macron on Hyōgo, a typo on Nagasaki).
        """
        with open(self.geojson_path, encoding="utf-8") as f:
            geojson = json.load(f)

        for feature in geojson["features"]:
            japanese_name = feature["properties"]["nl_name_1"]
            feature["properties"]["prefecture_eng"] = PREFECTURE_JPN_TO_ENG.get(japanese_name)

        return geojson

    def _add_track(self, storm_map, typhoon_num):
        """
        Overlay the typhoon's Digital Typhoon track as a polyline with
        per-point wind/pressure popups.

        Mirrors ``ClaimsLoader._load_single_trajectory``'s parsing of the
        same trajectory files (sort by time, ``geometry.coordinates`` as
        ``[lon, lat]``).
        """
        file_path = Path(self.trajectory_dir) / f"{typhoon_num}.json"
        if not file_path.exists():
            logger.warning(f"No trajectory JSON for typhoon {typhoon_num} at {file_path}")
            return

        with open(file_path) as f:
            typhoon_data = json.load(f)

        features = sorted(typhoon_data["features"], key=lambda feature: feature["properties"]["time"])

        track_points = []
        for feature in features:
            lon, lat = feature["geometry"]["coordinates"]
            track_points.append((lat, lon))
            folium.CircleMarker(
                location=(lat, lon),
                radius=3,
                popup=(
                    f"Wind: {feature['properties'].get('wind')} kt, "
                    f"Pressure: {feature['properties'].get('pressure')} hPa"
                ),
                color="blue",
                fill=True,
            ).add_to(storm_map)

        folium.PolyLine(track_points, color="blue", weight=2).add_to(storm_map)
