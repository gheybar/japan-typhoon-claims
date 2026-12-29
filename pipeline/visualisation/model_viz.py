# pipeline/visualisation/model_viz.py
import numpy as np
import plotly.graph_objects as go
import logging
from pipeline.models.loss_cost_model import VONSET as LOSS_COST_VONSET
from pipeline.models.prefecture_model import POWER, VONSET as LEGACY_VONSET
from pipeline.utils import emanuel_curve

logger = logging.getLogger(__name__)

# The actual claim per head (¥) the zero-claim windy rows are pinned at on the Loss Cost chart: a log axis has no 0, so they
# sit at this tiny value instead, far below the default view and seen after a double-click autoscale (hover still shows ¥0)
ZERO_CLAIM_PIN_PER_HEAD = 1e-9

class ModelVisualiser:
    """
    Plot the fitted curves behind a trained model, for the app's model-fit section: the chart shows what the model
    learned from the historical typhoons, not the target storm's estimate, and the app draws the one for the selected
    estimation method.

    - ``generate_loss_ratio_curve_plot`` (Legacy, ``JapanModel``): every prefecture's fitted loss-ratio curve, with the
      curves at the quartiles of the prefecture vhalfs.
    - ``generate_loss_cost_curve_plot`` (Loss Cost, ``LossCostModel``): the wind curve, one national curve for every
      prefecture, over the windy training rows' actual claims per head (zero claims pinned at a tiny value).

    Parameters
    ----------
    None

    Usage
    -----
    >>> visualiser = ModelVisualiser()
    >>> fig = visualiser.generate_loss_ratio_curve_plot(japan_model)
    >>> fig = visualiser.generate_loss_cost_curve_plot(loss_cost_model)
    """

    def __init__(self):
        self.theme_black = "#000000"
        self.theme_white = "#FFFFFF"
        self.theme_amber = "#FDA315"
        self.theme_grey = "#888888"
        self.theme_red = "#BA152D"
        # theme_red (#BA152D) at 30% opacity, for shaded bands
        self.theme_red_fill = "rgba(186, 21, 45, 0.3)"

    def generate_loss_ratio_curve_plot(self, model, wind_range=None):
        """
        Overlay every prefecture's fitted loss-ratio curve (grey) with the curves at the quartiles of the 47
        prefecture vhalfs (a red band from Q1 to Q3, and a white median).

        A lower vhalf saturates sooner, so the Q1-vhalf curve is the upper, more vulnerable edge of the band and the
        Q3-vhalf curve the lower, less vulnerable one. Hovering over a grey curve shows its prefecture and fitted
        vhalf; over a quartile curve, its vhalf. The chart shows the spread of the fitted curves, not the training data:
        unlike the Loss Cost chart, no data points are drawn.

        Parameters
        ----------
        model : JapanModel
            Trained Legacy model (``JapanModel``, one ``PrefectureModel`` per prefecture).
        wind_range : np.ndarray, optional
            Wind speeds (knots) to evaluate the curves over; defaults to Legacy's onset wind (``VONSET``) to 150 kt.

        Returns
        -------
        go.Figure
        """
        # Default the start of the wind_range to Legacy's own onset wind speed, at or below which every prefecture curve's loss ratio is 0
        wind_range = wind_range if wind_range is not None else np.linspace(LEGACY_VONSET, 150, 300)
        fig = go.Figure()

        # Run a for loop for each prefecture to draw its own fitted loss-ratio curve
        # Recall that each prefecture's trained PrefectureModel (along with its attributes) is stored in the JapanModel's model_dict keyed by
        # prefecture name, and that each PrefectureModel was trained on its own prefecture's rows across past typhoons
        for prefecture_eng, prefecture_model in model.model_dict.items():
            # Evaluate the prefecture's fitted curve at each wind speed in the wind_range, using its own vhalf and the fixed onset wind and steepness
            predicted_loss_ratio = emanuel_curve(v=wind_range, vonset=LEGACY_VONSET, vhalf=prefecture_model.vhalf, power=POWER)
            # Draw the prefecture's curve in grey, with a hover showing its name and fitted vhalf
            fig.add_trace(
                go.Scatter(
                    x=wind_range, y=predicted_loss_ratio, mode="lines", name=prefecture_eng, showlegend=False,
                    line=dict(color=self.theme_grey),
                    hovertemplate=(
                        f"{prefecture_eng} (vhalf: {prefecture_model.vhalf:.0f} kt)"
                        "<br>Wind Speed: %{x:.1f} kt<br>Loss Ratio: %{y:.3f}<extra></extra>"
                    )
                )
            )

        # Run a for loop for each quartile of the prefectures' fitted vhalfs, drawing its curve in red (Q1 and Q3) or white (median)
        # Q1 (more vulnerable) must come before Q3 (less vulnerable) so that the fill="tonexty" on Q3 fills back to Q1, shading the band between them
        for quartile_vhalf, name, color, fill in [
            (model.vhalf_q1, "Q1 vhalf (more vulnerable)", self.theme_red, None),
            (model.vhalf_q3, "Q3 vhalf (less vulnerable)", self.theme_red, "tonexty"),
            (model.vhalf_median, "Median vhalf", self.theme_white, None)
        ]:
            # Evaluate the curve at each wind speed in the wind_range, using its own vhalf and the fixed onset wind and steepness
            quartile_loss_ratio = emanuel_curve(v=wind_range, vonset=LEGACY_VONSET, vhalf=quartile_vhalf, power=POWER)
            # Draw the quartile curve in red or white, with a hover showing its name and vhalf
            fig.add_trace(
                go.Scatter(
                    x=wind_range, y=quartile_loss_ratio, mode="lines", name=name,
                    line=dict(color=color),
                    fill=fill,
                    fillcolor=self.theme_red_fill if fill else None,
                    hovertemplate=(
                        f"{name} (vhalf: {quartile_vhalf:.0f} kt)"
                        "<br>Wind Speed: %{x:.1f} kt<br>Loss Ratio: %{y:.3f}<extra></extra>"
                    )
                )
            )

        # Apply a dark theme to the chart, with amber title and white axes and legend
        fig.update_layout(
            title=dict(
                text="Loss-Ratio Curves by Prefecture",
                font=dict(color=self.theme_amber, size=20)
            ),
            xaxis_title="Wind Speed (kt)",
            yaxis_title="Loss Ratio",
            paper_bgcolor=self.theme_black,
            plot_bgcolor=self.theme_black,
            font=dict(color=self.theme_white)
        )

        return fig

    def generate_loss_cost_curve_plot(self, model, wind_range=None):
        """
        Scatter every training row a wind band reached at its actual claim per head (¥), against its capital's max
        wind, with the wind curve, the expected claim per head, overlaid.

        The wind curve is one national curve, the same for every prefecture; a prefecture's population only scales it
        into an expected claim value. The y-axis is ¥ per head on a log scale rather than a [0, 1] loss ratio, so this
        chart deliberately looks different from ``generate_loss_ratio_curve_plot``. It is fixed to the actual claims'
        range, so the wind curve runs off the bottom close to the onset wind, where it falls towards 0 (which a log
        axis can't show). Double-clicking the chart autoscales to show the wind curve down towards ``VONSET``;
        double-clicking again returns to the default view.

        The windy rows with a zero claim (unpublished by GIROJ, or published as ¥0) are part of the fit and pull the
        wind curve down. A log axis has no 0, so they're pinned at ``ZERO_CLAIM_PIN_PER_HEAD`` as amber crosses, below
        the default view and seen after a double-click autoscale; their hover shows ¥0. The 0 kt rows aren't drawn: the
        near-miss term depends on distance and the storm's capitals reached, not on wind.

        Parameters
        ----------
        model : LossCostModel
            Trained national loss-cost model.
        wind_range : np.ndarray, optional
            Wind speeds (knots) to evaluate the curve over; defaults to the onset wind (``VONSET``) to 150 kt.

        Returns
        -------
        go.Figure
        """
        # Default the start of the wind_range to Loss Cost's own onset wind speed, at or below it is the near-miss term's domain
        wind_range = wind_range if wind_range is not None else np.linspace(LOSS_COST_VONSET, 150, 300)
        # Recall that the LossCostModel's windy_panel is the training panel filtered to the prefecture-typhoon event rows with capital
        # max wind above the onset wind speed, whose damage index is positive
        windy_panel = model.windy_panel
        # Split the windy rows into those with a claim and those with a zero claim (unpublished or genuinely ¥0)
        is_zero_claim = windy_panel["claim_value"] == 0
        claimed_windy_panel = windy_panel[~is_zero_claim]
        zero_claim_windy_panel = windy_panel[is_zero_claim]

        # claim_value is ¥mn; × 1e6 ÷ population gives each claimed row's actual claim per head in ¥, the chart's unit
        actual_claim_per_head = claimed_windy_panel["claim_value"] * 1e6 / claimed_windy_panel["population"]
        # Fix the log y-axis to the actual claims' range (÷/× 2 margin), so the wind curve's dive towards 0 near the onset
        # wind speed runs off the bottom of the chart instead of stretching the axis
        yaxis_range = [np.log10(actual_claim_per_head.min() / 2), np.log10(actual_claim_per_head.max() * 2)]
        fig = go.Figure()

        # Draw the actual claims per head (¥) for the claimed windy rows as grey markers
        fig.add_trace(
            go.Scatter(
                x=claimed_windy_panel["capital_max_wind_kt"], y=actual_claim_per_head, mode="markers",
                name="Actual claims (prefecture × typhoon)",
                marker=dict(color=self.theme_grey, size=5, opacity=0.6),
                # customdata columns: prefecture, typhoon, year
                customdata=claimed_windy_panel[["prefecture_eng", "typhoon_name", "year"]],
                hovertemplate=(
                    "%{customdata[0]} x %{customdata[1]} (%{customdata[2]})"
                    "<br>Wind Speed: %{x:.1f} kt<br>Actual: ¥%{y:,.2f} per head<extra></extra>"
                )
            )
        )

        # Draw the actual claims per head (¥) for the zero-claim windy rows as amber crosses, pinned at a tiny value below the default view
        # They are part of the model fit, pulling the wind curve down, but 0 can't sit on a log axis
        fig.add_trace(
            go.Scatter(
                x=zero_claim_windy_panel["capital_max_wind_kt"], y=np.full(len(zero_claim_windy_panel), ZERO_CLAIM_PIN_PER_HEAD),
                mode="markers", name="Zero claims (windy rows)",
                marker=dict(color=self.theme_amber, symbol="x", size=6),
                # customdata columns: prefecture, typhoon, year
                customdata=zero_claim_windy_panel[["prefecture_eng", "typhoon_name", "year"]],
                hovertemplate=(
                    "%{customdata[0]} x %{customdata[1]} (%{customdata[2]})"
                    "<br>Wind Speed: %{x:.1f} kt<br>Actual: ¥0 (zero claim)<extra></extra>"
                )
            )
        )

        # Evaluate the national wind curve, e^α · f(v)^β, at each wind speed in the wind_range: the damage-curve shape (vhalf, p) is the
        # chosen candidate from the grid search, and α and β come from its PPML fit on every training row (¥ per head; NaN at or
        # below the onset wind, where the near-miss term applies instead)
        expected_claim_per_head = model.curve(wind_range)
        # Draw the wind curve as a red line
        fig.add_trace(
            go.Scatter(
                x=wind_range, y=expected_claim_per_head, mode="lines", name="Wind curve (all prefectures)",
                line=dict(color=self.theme_red, width=3),
                hovertemplate="Wind curve<br>Wind Speed: %{x:.1f} kt<br>Expected: ¥%{y:,.2f} per head<extra></extra>",
            )
        )

        # Apply a dark theme to the chart, with amber title and white axes and legend, and a log y-axis fixed to the actual claims' range
        fig.update_layout(
            title=dict(
                text="Wind Curve: Claims per Head vs Capital Max Wind",
                font=dict(color=self.theme_amber, size=20)
            ),
            xaxis_title="Wind Speed (kt)",
            yaxis_title="Claims per Head (¥, log scale)",
            yaxis_type="log",
            yaxis_range=yaxis_range,
            paper_bgcolor=self.theme_black,
            plot_bgcolor=self.theme_black,
            font=dict(color=self.theme_white)
        )

        return fig
