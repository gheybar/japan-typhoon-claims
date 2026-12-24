# pipeline/models/japan_model.py
import numpy as np
import pandas as pd
import logging
from pipeline.models import PrefectureModel

logger = logging.getLogger(__name__)

class JapanModel:
    """
    National loss model for the legacy method — one ``PrefectureModel`` per prefecture.

    Fits a wind-to-loss curve for every prefecture in the training panel, then predicts a storm's
    per-prefecture claims, with an upper/lower band, from each capital's maximum wind. Summing the
    rows gives the national total. Same ``predict_to_df`` contract as ``LossCostModel``, so the two
    are interchangeable at ``estimation_workflow.rescore_target_storm``.

    Two behaviours worth knowing:

    - **The band is a stress scenario**, not a statistical interval: each prefecture's ``vhalf`` is
      shifted by ``VHALF_SHIFT_UPPER`` / ``VHALF_SHIFT_LOWER`` (see ``PrefectureModel``).
    - **The ``vhalf`` quartiles cover every prefecture**, including one whose training rows are all at
      0 kt and whose ``vhalf`` therefore stays at ``VHALF_INITIAL_GUESS`` (270 kt). No prefecture is in
      that position today; ``PrefectureModel.train`` warns if one is.

    Parameters
    ----------
    panel_df : pd.DataFrame
        Training panel from ``estimation_workflow.train_model``: one row per prefecture × typhoon with
        GeoEngine features, including the zero-claim rows GIROJ published nothing for, with
        ``prefecture_eng``, ``typhoon_num``, ``capital_max_wind_kt``, ``loss_ratio``, ``exposure_ym``
        and ``has_giroj_row``.
    power : int
        Curve steepness exponent passed to every ``PrefectureModel`` (``MODEL_POWER``).

    Usage
    -----
    >>> model = JapanModel(training_panel, power=5)
    >>> prediction_df = model.predict_to_df(target_feature_df)

    Workflow
    --------
    1. ``__init__`` — train one ``PrefectureModel`` per prefecture and take the ``vhalf`` quartiles.
    2. ``predict_to_df()`` — read each prefecture's claim and band off its own curve at the storm's
       capital max wind.

    Returns
    -------
    pd.DataFrame
        ``predict_to_df()`` returns one row per prefecture with ``prefecture_eng``,
        ``capital_max_wind_kt``, ``ge_distance_to_trajectory_km``, ``main_ym``, ``upper_ym`` and
        ``lower_ym`` (all ¥mn), sorted by ``main_ym`` descending, then ``prefecture_eng``.
    """

    def __init__(self, panel_df, power):
        self.power = power
        self.model_dict = {}

        # Run a for loop for each prefecture to train its own PrefectureModel on its own prefecture-typhoon event rows across past typhoons
        # Note that rows with NaN wind (and distance) are already excluded from the training panel in estimation_workflow.train_model
        # Those belong to historical typhoons without any populated GeoEngine features
        for prefecture_eng, prefecture_df in panel_df.groupby("prefecture_eng"):
            # Instantiate a model for this prefecture and train it
            prefecture_model = PrefectureModel(power=power)
            prefecture_model.train(prefecture_df)
            # Store the trained model (along with its attributes) in the dictionary keyed by prefecture name
            self.model_dict[prefecture_eng] = prefecture_model

        # Store the fitted vhalf values from each prefecture's trained model/curve in a list
        self.vhalf_lst = [prefecture_model.vhalf for prefecture_model in self.model_dict.values()]
        # Summarise their spread for the model-fit chart
        self.vhalf_q1 = np.quantile(self.vhalf_lst, 0.25)
        self.vhalf_median = np.median(self.vhalf_lst)
        self.vhalf_q3 = np.quantile(self.vhalf_lst, 0.75)

        logger.info(
            f"Trained JapanModel on {len(panel_df)} rows / {panel_df['typhoon_num'].nunique()} typhoons "
            f"for {len(self.model_dict)} prefectures (power={power})"
        )

    def predict_to_df(self, target_feature_df):
        """
        Predict per-prefecture claims (with the stress band) for the target storm's feature frame.

        Parameters
        ----------
        target_feature_df : pd.DataFrame
            The target storm's per-prefecture ``feature_df`` from ``GeoEngineFeatureBuilder.build_features`` —
            47 rows with ``prefecture_eng``, ``atcf_id``, ``capital_max_wind_kt`` (0 where the capital sits outside
            every wind band threshold's lifetime footprint) and ``ge_distance_to_trajectory_km``.

        Returns
        -------
        pd.DataFrame
            One row per prefecture with ``prefecture_eng``, ``capital_max_wind_kt``,
            ``ge_distance_to_trajectory_km``, ``main_ym``, ``upper_ym`` and ``lower_ym`` (all ¥mn),
            sorted by ``main_ym`` descending, then ``prefecture_eng``.

        Raises
        ------
        KeyError
            If ``target_feature_df`` has a prefecture the model wasn't trained on.
        """
        # Retrieve the columns needed for prediction: wind drives each prefecture's curve; distance plays no modelling role, but is kept
        # for the shared predict_to_df contract and shown with wind in the results table
        prediction_df = target_feature_df[["prefecture_eng", "capital_max_wind_kt", "ge_distance_to_trajectory_km"]].copy()
        # Make sure the distance is numeric, as in LossCostModel: anything that isn't a number becomes NaN
        prediction_df["ge_distance_to_trajectory_km"] = pd.to_numeric(prediction_df["ge_distance_to_trajectory_km"], errors="coerce")

        # Create a dictionary mapping the prediction column name to the corresponding prediction type defined in PrefectureModel.predict()
        prediction_column_dict = {"main_ym": "main", "upper_ym": "upper", "lower_ym": "lower"}

        # Run a for loop for each prediction type (main/upper/lower) to predict each prefecture's loss ratio off its own fitted curve at its capital max wind,
        # then convert the ratio to millions of yen by multiplying by the prefecture's exposure
        for col_name, prediction_type in prediction_column_dict.items():
            prediction_df[col_name] = [
                self.model_dict[prefecture_eng].predict(capital_max_wind_kt, prediction_type)
                for prefecture_eng, capital_max_wind_kt in zip(prediction_df["prefecture_eng"], prediction_df["capital_max_wind_kt"], strict=True)
            ]
            # strict=True ensures the two lists in zip() are the same length

        # Sort by predicted claim, largest first, breaking ties (e.g. the ¥0 rows) alphabetically so the order is deterministic
        prediction_df = prediction_df.sort_values(["main_ym", "prefecture_eng"], ascending=[False, True]).reset_index(drop=True)

        return prediction_df
