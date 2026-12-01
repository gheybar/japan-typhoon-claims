# pipeline/setup/styling.py

GOLDEN_RATIO = 1.61803398875
FONT_SIZE = 20
LINE_WIDTH = 5
DISPLAY_WIDTH = 14

BACKGROUND_COLOR = "#000000"
MAIN_COLOR = "#FFFFFF"

DEFAULT_SWATHS = [34, 40, 45, 50, 64, 85, 105, 140]

DEFAULT_CSS = """
<style>
.mytext > .widget-label {
    font-size: 14px;
    font-weight: bold;
}
.p-Accordion-child > .p-Collapse-header {
    background-color: black;
    outline: white;
    box-shadow: none;
    color: orange;
}
</style>
"""

PLOTLY_BUTTONS_TO_REMOVE = [
    "zoom2d", "pan2d", "select2d", "lasso2d", "zoomIn2d", "zoomOut2d",
    "autoScale2d", "resetScale2d", "hoverClosestCartesian",
    "hoverCompareCartesian", "zoom3d", "pan3d", "resetCameraDefault3d",
    "resetCameraLastSave3d", "hoverClosest3d", "orbitRotation",
    "tableRotation", "zoomInGeo", "zoomOutGeo", "resetGeo",
    "hoverClosestGeo", "toImage", "sendDataToCloud", "hoverClosestGl2d",
    "hoverClosestPie", "toggleHover", "resetViews", "toggleSpikelines",
    "resetViewMapbox",
]

PLOTLY_CONFIG = {"modeBarButtonsToRemove": PLOTLY_BUTTONS_TO_REMOVE}

WIND_SPEED_COLOR_THRESHOLDS = [
    (34, "blue"),
    (50, "green"),
    (64, "yellow"),
    (85, "orange"),
    (105, "red"),
]
WIND_SPEED_COLOR_DEFAULT = "darkred"

WIND_LABELS = {
    34: "Tropical Storm",
    48: "Severe Tropical Storm",
    64: "Typhoon",
    85: "Very Strong Typhoon",
    105: "Violent Typhoon",
}
