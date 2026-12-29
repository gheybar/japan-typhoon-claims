# pipeline/models/prefecture_model.py
import numpy as np
from scipy.optimize import minimize
import logging
from pipeline.utils import emanuel_curve

logger = logging.getLogger(__name__)

# Wind speed (kt) at or below which the curve's loss ratio is 0 by construction, and above which it becomes positive and rises towards 1
# The same value is used to fit vhalf for each prefecture and to predict its loss ratio for a given capital_max_wind_kt

# vonset shapes the whole curve, pivoting it around a given vhalf (where the loss ratio is 0.5 whatever the onset wind)
# A lower onset wind band threshold raises the curve below vhalf (losses start building sooner) and lowers it above vhalf (losses climb more slowly)
# Vice versa for a higher onset wind band threshold

# capital_max_wind_kt is either 0 kt or a wind band threshold of 34 kt or more by construction (see IsotachInterpolator),
# so the curve is only ever evaluated at 0 kt (a zero loss ratio) or at 34 kt or more (a non-zero, positive loss ratio)
VONSET = 25

# Steepness exponent p of every prefecture's curve, fixed rather than searched (LossCostModel grid-searches its p):
# a higher p keeps the curve lower below vhalf and steeper through it
POWER = 5

# vhalf shifts (kt) that turn the fitted curve into the upper/lower claim band - a stress scenario, not a statistical or empirical interval
# It assumes every prefecture is more (upper band) or less (lower band) vulnerable than its fitted vhalf suggests, all at once
# A lower vhalf (the upper bound) saturates sooner (higher claims); a higher vhalf (the lower bound) saturates later (lower claims)
# The held-out test (refit with one typhoon left out and then predict said typhoon) shows that 22 of 56 actual national claims sit within the band, 23 above and 11 below
VHALF_SHIFT_UPPER = -20
VHALF_SHIFT_LOWER = 15

# Starting value (kt) for the Nelder-Mead search over vhalf
VHALF_INITIAL_GUESS = 270

# Loss ratios are clipped into [LOSS_RATIO_CLIP, 1 - LOSS_RATIO_CLIP] so the cross-entropy's logs stay finite
LOSS_RATIO_CLIP = 1e-9

class PrefectureModel:
    """
    One prefecture's wind-to-loss curve — the building block of the legacy method.

    The curve answers "what share of this prefecture's exposure does a storm this strong destroy?".
    It is zero up to an onset wind, rises steeply through the middle, and levels off towards 1 —
    the whole exposure — for the strongest storms. A single fitted number positions each
    prefecture's curve: ``vhalf``, the wind at which half the exposure is lost. A low ``vhalf``
    means a prefecture is vulnerable and its claims have been large relative to its exposure for the
    wind its capital saw; a high ``vhalf``, small.

    The curve is the Emanuel (2011) damage curve (``emanuel_curve``) of the capital's maximum wind,
    with the onset wind fixed at ``VONSET`` and the steepness at ``POWER``. ``vhalf`` is fitted by
    minimising the mean cross-entropy between the curve and the prefecture's loss ratios — each claim over
    its exposure, ``exposure_ym`` (GDP × ``GDP_PENETRATION_RATE``, from ``ClaimsLoader.compute_loss_ratio``).
    A predicted loss ratio is converted back into yen by multiplying it by ``exposure_ym``.

    ``JapanModel`` builds one of these per prefecture and sums their predictions to a national total.

    Caveats worth knowing:
    - **A capital outside every wind band predicts ¥0.** Its ``capital_max_wind_kt`` is 0, below
      ``VONSET``, so claims from rain or near misses are never predicted. Held out, the median
      typhoon is predicted at about a quarter of its actual national claim.
    - **The exposure sets a ceiling.** The curve levels off at 1, so the largest claim a prefecture
      can ever be predicted is its ``exposure_ym``, and ``GDP_PENETRATION_RATE`` has no recorded
      derivation. The worst historical events already reach 50-70% of it (Fukushima, Osaka, Chiba).
    - **Some prefectures rest on very few windy storms.** Held out, Hokkaido's ``vhalf`` ranges
      from 58 to 129 kt depending on which typhoon is left out, and Talim (2017, 50 kt at Sapporo,
      no claims published) is predicted at about ¥100bn.
    - **A prefecture with no wind in its training rows isn't really fitted.** If every row sits at
      0 kt, the curve is 0 whatever ``vhalf`` is, so the search stops at ``VHALF_INITIAL_GUESS``. No
      prefecture is in this position today; ``train`` logs a warning if one is.
    - **The band is a stress scenario**, not a statistical/empirical interval: ``vhalf`` shifted by
      ``VHALF_SHIFT_UPPER`` / ``VHALF_SHIFT_LOWER``, which held out contains 22 of 56 typhoons.

    Terminology follows ``CapitalFeatureCalculator``: ``capital_max_wind_kt`` is the highest wind band
    threshold whose lifetime footprint contains the prefecture's capital.

    Parameters
    ----------
    None

    Usage
    -----
    >>> model = PrefectureModel()
    >>> model.train(prefecture_df)
    >>> claim = model.predict(capital_max_wind_kt=55, prediction_type="main") # Central estimate (¥mn)
    >>> upper_claim = model.predict(capital_max_wind_kt=55, prediction_type="upper") # Upper bound of the band (¥mn)

    Workflow
    --------
    1. ``train()`` — fit ``vhalf`` by cross-entropy against the prefecture's loss ratios, and read
       its exposure.
    2. ``predict()`` — evaluate the curve with ``vhalf`` shifted for the requested band, and convert
       the loss ratio to yen.

    Returns
    -------
    float
        ``predict()`` returns this prefecture's predicted claim for one storm, from its capital's max wind,
        in millions of yen.
    """
    def __init__(self):
        self.prefecture_eng = None
        self.exposure_ym = None
        self.vhalf = None

    def train(self, prefecture_df):
        """
        Fit ``vhalf`` from one prefecture's history across past typhoons, and read its exposure.

        Returns nothing; sets ``prefecture_eng``, ``exposure_ym`` (millions of yen) and ``vhalf`` (kt)
        on the model, which ``predict`` and ``JapanModel`` then read.

        Logs a warning if no training row has ``capital_max_wind_kt`` above 0 (``vhalf`` then stays at
        ``VHALF_INITIAL_GUESS``), or if the upper band's ``vhalf`` falls at or below ``VONSET``, where
        that curve inverts.

        Parameters
        ----------
        prefecture_df : pd.DataFrame
            This prefecture's training rows (from ``JapanModel``): one per historical typhoon with
            GeoEngine features, whether or not GIROJ published claims for it, with ``prefecture_eng``,
            ``capital_max_wind_kt``, ``loss_ratio``, ``exposure_ym`` (millions of yen, constant
            within a prefecture) and ``has_giroj_row`` (True where GIROJ published claims). A loss
            ratio of 1 or more is clipped to just below 1 in the fit; ``ClaimsLoader.compute_loss_ratio``
            warns about any such row.

        Raises
        ------
        RuntimeError
            If the Nelder-Mead optimisation fails to converge.
        """
        # Every row belongs to the same prefecture, so any row serves to read off its name and its GDP-based exposure
        # The exposure then converts a predicted loss ratio back to millions of yen
        self.prefecture_eng = prefecture_df["prefecture_eng"].iloc[0]
        self.exposure_ym = prefecture_df["exposure_ym"].iloc[0]
        # Retrieve the target and feature columns from the training rows of this prefecture
        actual_loss_ratio = prefecture_df["loss_ratio"]
        capital_max_wind_kt = prefecture_df["capital_max_wind_kt"]

        # If no training row reached any wind band threshold, the objective is flat and vhalf will stay at its starting value
        # Ie. This prefecture's capital lies outside every wind band threshold's lifetime footprint across all historical typhoons
        if not (capital_max_wind_kt > 0).any():
            logger.warning(
                f"{self.prefecture_eng}: No training row with capital_max_wind_kt > 0, "
                f"so vhalf stays at its starting value of {VHALF_INITIAL_GUESS} kt"
            )

        # Otherwise fit vhalf by minimising the mean cross-entropy between the curve's loss ratio for each training row and
        # that row's actual loss ratios, starting from VHALF_INITIAL_GUESS
        # The Nelder-Mead search is unconstrained, but the objective returns np.inf for any candidate vhalf that inverts the curve (at or below VONSET)
        result = minimize(
            self._vhalf_objective,
            x0=VHALF_INITIAL_GUESS,
            args=(capital_max_wind_kt, actual_loss_ratio),
            method="Nelder-Mead"
        )

        # If the search fails, raise an error
        if not result.success:
            raise RuntimeError(f"{self.prefecture_eng}: PrefectureModel optimisation failed: {result.message}")
        # Otherwise, read the fitted vhalf from the search result and log it, splitting the training rows into those GIROJ
        # published claims for and the unpublished zero-claim rows added for the 47-prefecture grid
        self.vhalf = result.x[0]
        published_row_count = int(prefecture_df["has_giroj_row"].sum())
        unpublished_row_count = len(prefecture_df) - published_row_count
        logger.info(
            f"{self.prefecture_eng}: Fitted vhalf={self.vhalf:.2f} kt on {len(prefecture_df)} training rows "
            f"({published_row_count} GIROJ-published, {unpublished_row_count} unpublished)"
        )

        # The upper band shifts vhalf down; at or below VONSET that curve inverts, so its upper bound would be meaningless
        if self.vhalf + VHALF_SHIFT_UPPER <= VONSET:
            logger.warning(
                f"{self.prefecture_eng}: Upper-band vhalf={self.vhalf + VHALF_SHIFT_UPPER:.2f} kt is at or below "
                f"vonset={VONSET} kt, so the upper band's curve inverts"
            )

    def predict(self, capital_max_wind_kt, prediction_type="main"):
        """
        Predict this prefecture's claim (millions of yen) for one storm's capital max wind.

        Parameters
        ----------
        capital_max_wind_kt : float
            The capital's max wind (kt) for the storm being predicted.
        prediction_type : str
            ``"main"``, ``"upper"`` or ``"lower"`` — the band is produced by shifting ``vhalf``
            (see ``VHALF_SHIFT_UPPER`` / ``VHALF_SHIFT_LOWER``).

        Returns
        -------
        float
            This prefecture's predicted claim in millions of yen.

        Raises
        ------
        ValueError
            If ``prediction_type`` is not ``"main"``, ``"upper"`` or ``"lower"``.
        """
        # Create a dictionary mapping the prediction type to the corresponding vhalf shift
        vhalf_shift_dict = {"main": 0, "upper": VHALF_SHIFT_UPPER, "lower": VHALF_SHIFT_LOWER}
        # Check whether the requested prediction type is valid
        if prediction_type not in vhalf_shift_dict:
            raise ValueError("prediction_type must be 'main', 'upper' or 'lower'.")

        # Shift vhalf for the requested band, evaluate the curve at the shifted vhalf and predict the loss ratio, and convert the ratio to millions of yen
        vhalf_adjusted = self.vhalf + vhalf_shift_dict[prediction_type]
        predicted_loss_ratio = emanuel_curve(v=capital_max_wind_kt, vonset=VONSET, vhalf=vhalf_adjusted, power=POWER)
        predicted_claim_value = predicted_loss_ratio * self.exposure_ym

        return predicted_claim_value

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _vhalf_objective(self, vhalf, capital_max_wind_kt, actual_loss_ratio):
        """
        Score a candidate ``vhalf`` for the Nelder-Mead search: infinite at or below ``VONSET``,
        where the curve inverts, otherwise the mean cross-entropy between the curve and the actual loss
        ratios.

        The guard is applied here rather than through ``minimize(bounds=...)``: an earlier 60 kt floor
        set that way stalled the search on the bound for Fukushima (fitted at the legacy 30 kt onset
        wind), whose natural fit lies above it.

        Parameters
        ----------
        vhalf : np.ndarray
            One-element array holding the candidate ``vhalf`` (kt), as Nelder-Mead passes it.
        capital_max_wind_kt : pd.Series
            The training rows' capital max wind (kt).
        actual_loss_ratio : pd.Series
            The training rows' loss ratios (claim over ``exposure_ym``).

        Returns
        -------
        float
            The mean cross-entropy, or ``np.inf`` for a candidate vhalf that inverts the curve.
        """
        # Reject a candidate vhalf that inverts the curve outright, so the search turns back towards higher values
        # A curve is inverted when its vhalf is at or below the onset wind
        # An inverted curve gives the highest loss ratio at 0 kt, 0.5 at vhalf and falls to zero at the onset wind or above
        if vhalf[0] <= VONSET:
            return np.inf

        # Derive the curve's loss ratio for each training row's capital_max_wind_kt, at the candidate vhalf and the fixed onset wind
        simulated_loss_ratio = emanuel_curve(v=capital_max_wind_kt, vonset=VONSET, vhalf=vhalf, power=POWER)
        # Clip both the simulated and actual loss ratios so the logs stay finite
        simulated_loss_ratio = np.clip(simulated_loss_ratio, LOSS_RATIO_CLIP, 1 - LOSS_RATIO_CLIP)
        actual_loss_ratio = np.clip(actual_loss_ratio, LOSS_RATIO_CLIP, 1 - LOSS_RATIO_CLIP)
        # Each training row's cross-entropy is the negative log-likelihood of the actual loss ratio given the simulated one, which grows as the two diverge
        # The mean cross-entropy across all training rows is the objective to minimise, so the search finds the vhalf that best matches the actual loss ratios
        cross_entropy = -np.mean(
            actual_loss_ratio * np.log(simulated_loss_ratio) + (1 - actual_loss_ratio) * np.log(1 - simulated_loss_ratio)
        )

        return cross_entropy
