# pipeline/visualisation/model_viz.py
import logging

import numpy as np
import plotly.graph_objects as go

from pipeline.models.prefecture_model import VONSET
from pipeline.utils import emanuel_curve

logger = logging.getLogger(__name__)


class ModelVisualiser:
    """
    Plot the fitted wind-to-loss curves behind a trained model — the per-prefecture
    loss-ratio curves of ``JapanModel`` (Legacy) or the national per-head curve of
    ``LossCostModel``.

    Parameters
    ----------
    None

    Usage
    -----
    >>> visualiser = ModelVisualiser()
    >>> fig = visualiser.generate_lr_curve_plot(japan_model)
    >>> fig = visualiser.generate_loss_cost_curve_plot(loss_cost_model)
    """

    def __init__(self):
        self.bi_black = "#000000"
        self.bi_white = "#FFFFFF"
        self.bi_amber = "#FDA315"
        self.bi_grey = "#888888"
        self.bi_red = "#BA152D"

    def generate_lr_curve_plot(self, model, wind_range=None):
        """
        Overlay every prefecture's fitted loss-ratio curve (light grey) with
        the national Q1/median/Q3 curves (red band + white median).

        Parameters
        ----------
        model : JapanModel
            Trained national loss model.
        wind_range : np.ndarray, optional
            Wind speeds (knots) to evaluate the curves over; defaults to
            25-150 kt.

        Returns
        -------
        go.Figure
        """
        wind_range = wind_range if wind_range is not None else np.linspace(25, 150, 300)
        fig = go.Figure()

        for prefecture_model in model.model_dict.values():
            loss_ratio_range = emanuel_curve(wind_range, VONSET, prefecture_model.vhalf, prefecture_model.power)
            fig.add_trace(
                go.Scatter(
                    x=wind_range, y=loss_ratio_range, mode="lines",
                    line=dict(color=self.bi_grey), showlegend=False,
                )
            )

        for quantile_vhalf, name, fill in [
            (model.vhalf_q1, "Q1", None),
            (model.vhalf_q3, "Q3", "tonexty"),
            (model.vhalf_median, "Median", None),
        ]:
            loss_ratio_range = emanuel_curve(wind_range, VONSET, quantile_vhalf, model.power)
            fig.add_trace(
                go.Scatter(
                    x=wind_range, y=loss_ratio_range, mode="lines", name=name,
                    line=dict(color=self.bi_white if name == "Median" else self.bi_red),
                    fill=fill,
                    fillcolor="rgba(186, 21, 45, 0.3)" if fill else None,
                )
            )

        fig.update_layout(
            title=dict(
                text="Loss Ratios by Prefecture (IQR and Median)",
                font=dict(color=self.bi_amber, size=20),
            ),
            xaxis_title="Wind Speed (kt)",
            yaxis_title="Loss Ratio",
            paper_bgcolor=self.bi_black,
            plot_bgcolor=self.bi_black,
            font=dict(color=self.bi_white),
        )

        return fig

    def generate_loss_cost_curve_plot(self, model, wind_range=None):
        """
        Scatter every historical prefecture × typhoon loss cost (¥ per head) against
        capital max wind, with the fitted national curve overlaid.

        The y-axis is ¥ per head on a log scale rather than a [0, 1] loss ratio, so this
        chart deliberately looks different from ``generate_lr_curve_plot``. Only the rows
        the wind curve is fitted on (wind > 0) are plotted; zero-claim rows can't sit on a log axis,
        and the near-miss term depends on distance and the storm's footprint, not on wind, so it
        isn't drawn.

        Parameters
        ----------
        model : LossCostModel
            Trained national loss-cost model.
        wind_range : np.ndarray, optional
            Wind speeds (knots) to evaluate the curve over; defaults to 34-150 kt.

        Returns
        -------
        go.Figure
        """
        wind_range = wind_range if wind_range is not None else np.linspace(34, 150, 300)
        windy_panel = model.windy_panel
        loss_cost_per_head = windy_panel["claim_value"] * 1e6 / windy_panel["population"]

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=windy_panel["capital_max_wind_kt"], y=loss_cost_per_head, mode="markers",
                name="Historical (prefecture × typhoon)",
                marker=dict(color=self.bi_grey, size=5, opacity=0.6),
                text=windy_panel["prefecture_eng"] + " — " + windy_panel["typhoon_name"],
                hovertemplate="%{text}<br>%{x} kt<br>¥%{y:,.0f} per head<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=wind_range, y=model.curve(wind_range), mode="lines", name="Fitted mean",
                line=dict(color=self.bi_red, width=3),
            )
        )

        fig.update_layout(
            title=dict(
                text="Claims per Head vs Capital Max Wind (National Curve)",
                font=dict(color=self.bi_amber, size=20),
            ),
            xaxis_title="Wind Speed (kt)",
            yaxis_title="Claims per Head (¥, log scale)",
            yaxis_type="log",
            paper_bgcolor=self.bi_black,
            plot_bgcolor=self.bi_black,
            font=dict(color=self.bi_white),
        )

        return fig
