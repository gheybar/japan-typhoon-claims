# pipeline/utils/curve_utils.py
import numpy as np

def emanuel_curve(v, vonset, vhalf, power):
    """
    Emanuel (2011) damage curve: the share of value a storm destroys at a given wind speed.

    ``f(v) = vn^p / (1 + vn^p)`` with ``vn = max((v - vonset) / (vhalf - vonset), 0)``. The curve
    is 0 up to ``vonset``, passes 0.5 at ``vhalf`` whatever ``vonset`` is, and levels off towards
    1 above it; ``power`` sets how steeply it rises around ``vhalf``. Moving ``vonset`` therefore
    pivots the curve around its ``vhalf`` point rather than sliding it along the wind axis.

    ``vonset`` is Emanuel's ``V_thresh``, renamed so it isn't confused with the wind band
    thresholds that ``capital_max_wind_kt`` is built from.

    Both models use it: ``PrefectureModel`` fits ``vhalf`` per prefecture with the onset wind and
    power fixed, and ``LossCostModel`` fixes the onset wind at 0 kt and grid-searches ``vhalf`` and
    ``power`` once for the whole country.

    Parameters
    ----------
    v : float or np.ndarray or pd.Series
        Wind speed (kt), typically ``capital_max_wind_kt``.
    vonset : float
        Onset wind (kt) at or below which the curve is 0.
    vhalf : float or np.ndarray
        Wind (kt) at which the curve reaches 0.5. Must exceed ``vonset``, or the curve inverts.
    power : float
        Steepness exponent ``p``.

    Returns
    -------
    float or np.ndarray or pd.Series
        Damage fraction in [0, 1), the same shape as ``v``.
    """
    # Normalise the wind speed so that the onset wind maps to 0 and vhalf to 1, flooring at 0 below the onset wind
    vn = np.maximum((v - vonset) / (vhalf - vonset), 0)
    # Squash the normalised wind into [0, 1): 0 at the onset wind, 0.5 at vhalf, approaching 1 as the wind speed keeps rising
    damage_fraction = vn**power / (1 + vn**power)

    return damage_fraction
