# pipeline/visualisation/table_viz.py
import logging

import pandas as pd
import ipydatagrid as ipd

logger = logging.getLogger(__name__)


class TableVisualiser:
    """
    Render the target storm's estimate tables as dark-themed ipydatagrids,
    following the app's shared styling conventions.

    Parameters
    ----------
    None

    Usage
    -----
    >>> visualiser = TableVisualiser()
    >>> grid = visualiser.generate_claims_grid(prediction_df)
    """

    def __init__(self):
        self.theme_black = "#000000"
        self.theme_white = "#FFFFFF"
        self.theme_amber = "#FDA315"
        self.theme_table_grey = "#404040"

    def generate_claims_grid(self, prediction_df):
        """
        Per-prefecture claims table with a national total row appended.

        Parameters
        ----------
        prediction_df : pd.DataFrame
            ``JapanModel.predict_to_df`` output.

        Returns
        -------
        ipydatagrid.DataGrid
        """
        display_df = prediction_df[
            [
                "prefecture_eng", "capital_max_wind_kt", "ge_distance_to_trajectory_km",
                "main_ym", "upper_ym", "lower_ym",
            ]
        ].copy()

        total_row = pd.DataFrame(
            [
                {
                    "prefecture_eng": "Total",
                    "capital_max_wind_kt": None,
                    "ge_distance_to_trajectory_km": None,
                    "main_ym": display_df["main_ym"].sum(),
                    "upper_ym": display_df["upper_ym"].sum(),
                    "lower_ym": display_df["lower_ym"].sum(),
                }
            ]
        )
        display_df = pd.concat([display_df, total_row], ignore_index=True)

        display_df = display_df.rename(
            columns={
                "prefecture_eng": "Prefecture",
                "capital_max_wind_kt": "Capital Max Wind (kt)",
                "ge_distance_to_trajectory_km": "Distance to Trajectory (km)",
                "main_ym": "Predicted Claims (¥mn)",
                "upper_ym": "Upper (¥mn)",
                "lower_ym": "Lower (¥mn)",
            }
        ).round(1)

        return self._build_grid(display_df)

    def generate_similarity_grid(self, similarity_df, top_n=10):
        """
        Ranked historical analogues by weighted similarity.

        Parameters
        ----------
        similarity_df : pd.DataFrame
            ``SimilarityCalculator.compute`` output.
        top_n : int
            Number of top analogues to display.

        Returns
        -------
        ipydatagrid.DataGrid
        """
        display_df = similarity_df.head(top_n)[
            [
                "typhoon_num", "typhoon_name", "wind_similarity_pct",
                "distance_similarity_pct", "weighted_similarity_pct",
            ]
        ].rename(
            columns={
                "typhoon_num": "Typhoon Num",
                "typhoon_name": "Typhoon Name",
                "wind_similarity_pct": "Wind Similarity (%)",
                "distance_similarity_pct": "Distance Similarity (%)",
                "weighted_similarity_pct": "Weighted Similarity (%)",
            }
        ).round(1)

        return self._build_grid(display_df)

    def generate_sensitivity_grid(self, sensitivity_df):
        """
        Per-insurer earnings-impact and catastrophe-budget scenarios.

        Parameters
        ----------
        sensitivity_df : pd.DataFrame
            ``estimation_workflow._compute_earnings_sensitivity`` output (``_share`` columns as
            fractions, e.g. 0.01 = 1%).

        Returns
        -------
        ipydatagrid.DataGrid
        """
        display_df = sensitivity_df.copy()
        # Show each share as a percentage, under a _pct header
        share_cols = [c for c in display_df.columns if c.endswith("_share")]
        display_df[share_cols] = (display_df[share_cols] * 100).round(3)
        display_df = display_df.rename(columns={c: c.removesuffix("_share") + "_pct" for c in share_cols})
        display_df["national_claim_value_yb"] = display_df["national_claim_value_yb"].round(3)
        display_df = display_df.rename(columns={"scenario": "Scenario", "national_claim_value_yb": "National Claims (¥bn)"})

        return self._build_grid(display_df)

    def generate_historical_claims_grid(self, training_panel, prefecture_names, min_claim_value=0):
        """
        Historical claims summary (mean/median/max/count) for chosen prefectures.

        Summarises only the events in which a prefecture **filed** claims (``has_giroj_row``) —
        "when Tokyo claims, how much?" — not the zero-claim rows added so every event covers
        all 47 prefectures, which would drag the means and medians toward zero.

        Parameters
        ----------
        training_panel : pd.DataFrame
            Claims panel (``load_claims_panel``), with ``has_giroj_row``.
        prefecture_names : list[str]
            English prefecture names to include (empty -> all prefectures).
        min_claim_value : float
            Minimum ``claim_value`` (¥mn) threshold.

        Returns
        -------
        ipydatagrid.DataGrid
        """
        # Keep only the events in which each prefecture filed claims, then apply the user's minimum-claim threshold
        filtered = training_panel[training_panel["has_giroj_row"] & (training_panel["claim_value"] >= min_claim_value)]
        if prefecture_names:
            filtered = filtered[filtered["prefecture_eng"].isin(prefecture_names)]

        summary_df = (
            filtered.groupby("prefecture_eng")["claim_value"]
            .agg(mean="mean", median="median", max="max", count="count")
            .round(1)
            .reset_index()
            .rename(
                columns={
                    "prefecture_eng": "Prefecture",
                    "mean": "Mean Claim (¥mn)",
                    "median": "Median Claim (¥mn)",
                    "max": "Max Claim (¥mn)",
                    "count": "Event Count",
                }
            )
        )

        return self._build_grid(summary_df)

    def _build_grid(self, display_df, max_visible_rows=25):
        """
        Assemble a dark-themed ipydatagrid: amber headers, black cells, white text.

        Parameters
        ----------
        display_df : pd.DataFrame
            The frame to render.
        max_visible_rows : int
            Cap on data rows shown before the grid scrolls internally, so long
            tables (e.g. the 47-prefecture claims table) don't dominate the page.

        Returns
        -------
        ipydatagrid.DataGrid
        """
        row_size = 24
        # ipydatagrid does NOT grow to fit content on height="auto" — it collapses to a small
        # default viewport (a few rows), which looks cramped. Give it an explicit pixel height
        # sized to the header + data rows (capped at max_visible_rows, beyond which it scrolls).
        visible_rows = min(len(display_df), max_visible_rows)
        grid_height = row_size * (visible_rows + 1) + 4  # +1 header row, +4px border/scrollbar buffer

        return ipd.DataGrid(
            dataframe=display_df,
            header_renderer=ipd.TextRenderer(
                horizontal_alignment="center", font="bold 14px Arial",
                text_color=self.theme_amber, background_color=self.theme_table_grey,
            ),
            default_renderer=ipd.TextRenderer(
                horizontal_alignment="center", font="14px Arial",
                text_color=self.theme_white, background_color=self.theme_black,
            ),
            base_row_size=row_size,
            base_column_size=160,
            layout={"width": "100%", "height": f"{grid_height}px"},
        )
