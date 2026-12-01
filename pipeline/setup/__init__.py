# pipeline/setup/__init__.py
from .prefecture_metadata import (
    PREFECTURE_META,
    PREFECTURE_JPN_TO_ENG,
    PREFECTURE_ENG_TO_JPN,
    PREFECTURE_NUMBER_MAP,
)
from .company_params import (
    FISCAL_YEAR,
    RETENTION_RATE,
    TAX_RATE,
    INSURER_PARAMS,
)
from .network import PROXIES, CA_BUNDLE, DEFAULT_TIMEOUT
from .styling import (
    GOLDEN_RATIO,
    FONT_SIZE,
    LINE_WIDTH,
    DISPLAY_WIDTH,
    BACKGROUND_COLOR,
    MAIN_COLOR,
    DEFAULT_SWATHS,
    DEFAULT_CSS,
    PLOTLY_CONFIG,
    WIND_SPEED_COLOR_THRESHOLDS,
    WIND_SPEED_COLOR_DEFAULT,
    WIND_LABELS,
)

__all__ = [
    # prefecture_metadata
    "PREFECTURE_META",
    "PREFECTURE_JPN_TO_ENG",
    "PREFECTURE_ENG_TO_JPN",
    "PREFECTURE_NUMBER_MAP",
    # company_params
    "FISCAL_YEAR",
    "RETENTION_RATE",
    "TAX_RATE",
    "INSURER_PARAMS",
    # network
    "PROXIES",
    "CA_BUNDLE",
    "DEFAULT_TIMEOUT",
    # styling
    "GOLDEN_RATIO",
    "FONT_SIZE",
    "LINE_WIDTH",
    "DISPLAY_WIDTH",
    "BACKGROUND_COLOR",
    "MAIN_COLOR",
    "DEFAULT_SWATHS",
    "DEFAULT_CSS",
    "PLOTLY_CONFIG",
    "WIND_SPEED_COLOR_THRESHOLDS",
    "WIND_SPEED_COLOR_DEFAULT",
    "WIND_LABELS",
]
