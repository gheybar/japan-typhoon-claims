# pipeline/app.py
from pathlib import Path
import logging

import ipywidgets as ipw
from IPython.display import display

from pipeline.utils import setup_logging
from pipeline.setup import PLOTLY_CONFIG
from pipeline.setup.app_descriptions import (
    PROJECT_TITLE,
    UPDATE_MSG,
    MODEL_DESCRIPTION,
    STEP_1, STEP_2, STEP_3, STEP_4, STEP_5,
    METHOD_LABELS, TRACK_LABELS,
    FORECAST_BAND_NOTE,
    CLAIMS_HEADER, SIMILARITY_HEADER, TRAJECTORY_HEADER, SENSITIVITY_HEADER,
    MODEL_FIT_HEADERS, HISTORICAL_ANALYZER_HEADER, CHOROPLETH_HEADER,
    APPENDIX_TITLE,
    SOURCE_DATA,
)
from pipeline.io import GeoEngineFetcher
from pipeline.orchestrators import (
    ESTIMATION_METHODS, TRACK_TYPES,
    load_claims_panel, train_model, retrieve_storm, estimate_storm,
)
from pipeline.calculators.similarity_calculator import SimilarityCalculator
from pipeline.visualisation import (
    TrajectoryVisualiser, TableVisualiser, ChoroplethVisualiser, ModelVisualiser,
)

logger = logging.getLogger(__name__)

OUTPUT_DIR = "output"
DEFAULT_ESTIMATION_METHOD = "loss_cost"
# Best track is preferred when a storm has both, since the models were trained on best-track features
DEFAULT_TRACK_TYPE = "best"


class JapanTyphoonClaimsApp:
    """
    Interactive ipywidgets front-end for typhoon claim estimation — live or historical.

    Both estimation models (Loss Cost and Legacy) are trained at startup. Users then
    initialise one GeoEngine session, retrieve a typhoon's best- and forecast-track data
    by its ATCF identifier, and estimate its per-prefecture claims on either track with
    either model — every estimate works off the retrieved data, so switching track or
    model never re-fetches GeoEngine. The historical claims analyzer and choropleth need
    no target storm and are available immediately.

    Parameters
    ----------
    None
        This class requires no constructor arguments. The historical claims panel is
        assembled and both models are trained at startup
        (``orchestrators.estimation_workflow.load_claims_panel`` / ``train_model``).

    Usage
    -----
    >>> app = JapanTyphoonClaimsApp()
    >>> app.show()

    Workflow
    --------
    1. Load the historical claims panel, train both models, build the layout, and render
       the historical analyzer and choropleth. "Retrieve Data" and "Estimate Claims"
       start disabled.
    2. On "Initialise GeoEngine" click, create the app's single ``GeoEngineFetcher``. Its
       constructor runs GeoEngine's device-code login; the link and code it prints are
       captured into the section's output box. This is the only place a fetcher is ever
       created — one login serves every retrieval; clicking again starts a fresh session.
    3. On "Retrieve Data" click, fetch the storm's best- and forecast-track data and build
       features for each (``retrieve_storm``), offer only the tracks that returned data,
       and clear any previous storm's results.
    4. On "Estimate Claims" click, score the retrieved storm on the selected track with the
       selected model (``estimate_storm``, no GeoEngine) and render the claims,
       similarity, trajectory, sensitivity and model-fit sections. The track and method
       radios take effect only on this click.
    5. On a similarity weight change, re-rank the displayed estimate's analogues.
    6. On an ATCF ID edit, disable "Estimate Claims" until that storm is retrieved, so an
       estimate can never belong to a different storm than the one in the box.
    7. On a historical-analyzer or choropleth control change, re-render that section
       from the (already-loaded) claims panel.

    Returns
    -------
    ipywidgets.VBox
        Complete application layout via ``show()``.
    """

    def __init__(self):
        setup_logging(log_file="log_app.txt")

        self.spacer = ipw.HTML('<div style="height: 20px;"></div>')

        # Phase 1: load the historical claims panel and train both models once at startup (local files, no network)
        self.claims_panel = load_claims_panel()
        self.models = {
            estimation_method: train_model(estimation_method, self.claims_panel)
            for estimation_method in ESTIMATION_METHODS
        }
        self.similarity_calculator = SimilarityCalculator()

        # Visualisers instantiated once, reused across render calls
        self.trajectory_visualiser = TrajectoryVisualiser()
        self.table_visualiser = TableVisualiser()
        self.choropleth_visualiser = ChoroplethVisualiser()
        self.model_visualiser = ModelVisualiser()

        # The app's single GeoEngine session; None until "Initialise GeoEngine" succeeds
        self.geoengine_fetcher = None
        # The last retrieved storm (both tracks' features); None until "Retrieve Data" succeeds
        self.target_storm_dict = None
        # The last estimate; None until "Estimate Claims" succeeds (reset by every new retrieval)
        self.estimate_result_dict = None

        ## Header
        self.project_title = ipw.HTML(PROJECT_TITLE)
        self.update_msg = ipw.HTML(UPDATE_MSG)
        self.model_description_accordion = ipw.Accordion(
            children=[ipw.HTML(MODEL_DESCRIPTION)], selected_index=None
        )
        self.model_description_accordion.set_title(0, "About the Tool")

        self.header = ipw.VBox([self.project_title, self.update_msg, self.model_description_accordion])

        ## Controls
        # Step 1: GeoEngine session (the login instructions are captured into geoengine_output)
        self.step_1_header = ipw.HTML(STEP_1)
        self.init_geoengine_btn = ipw.Button(description="Initialise GeoEngine", button_style="")
        self.geoengine_status = ipw.HTML(value="")
        self.geoengine_output = ipw.Output()

        # Step 2: storm identity + retrieval of both tracks
        self.step_2_header = ipw.HTML(STEP_2)
        self.atcf_id_text = ipw.Text(description="ATCF ID:", placeholder="e.g. WP202019")
        self.retrieve_btn = ipw.Button(description="Retrieve Data", button_style="")
        self.retrieve_status = ipw.HTML(value="")

        # Step 3: track + method, then estimate (options/values are reset by each retrieval)
        self.step_3_header = ipw.HTML(STEP_3)
        self.track_radio = ipw.RadioButtons(
            options=[(TRACK_LABELS[track_type], track_type) for track_type in TRACK_TYPES],
            value=DEFAULT_TRACK_TYPE, description="Track:",
        )
        self.method_radio = ipw.RadioButtons(
            options=[(METHOD_LABELS[method], method) for method in ESTIMATION_METHODS],
            value=DEFAULT_ESTIMATION_METHOD, description="Method:",
        )
        self.estimate_btn = ipw.Button(description="Estimate Claims", button_style="")
        self.estimate_loading = ipw.HTML(value="")
        self.export_csv_btn = ipw.Button(description="Export Results to CSV")
        self.export_csv_loading = ipw.HTML(value="")

        # Step 4: similarity weighting
        self.step_4_header = ipw.HTML(STEP_4)
        self.wind_weight_slider = ipw.IntSlider(description="Wind Weight:", min=0, max=10, value=5)
        self.distance_weight_slider = ipw.IntSlider(description="Distance Weight:", min=0, max=10, value=5)

        # Step 5: explore results
        self.step_5_header = ipw.HTML(STEP_5)

        self.controls = ipw.VBox(
            [
                self.step_1_header,
                ipw.HBox([self.init_geoengine_btn, self.geoengine_status]),
                self.geoengine_output,
                self.step_2_header,
                ipw.HBox([self.atcf_id_text, self.retrieve_btn, self.retrieve_status]),
                self.step_3_header,
                ipw.HBox([self.track_radio, self.method_radio]),
                ipw.HBox([self.estimate_btn, self.estimate_loading]),
                ipw.HBox([self.export_csv_btn, self.export_csv_loading]),
                self.step_4_header,
                self.wind_weight_slider,
                self.distance_weight_slider,
                self.step_5_header,
            ]
        )

        ## Content Area
        # Target-storm sections (populated after "Estimate Claims")
        self.claims_header = ipw.HTML(CLAIMS_HEADER)
        self.forecast_band_note = ipw.HTML(value="")
        self.claims_output = ipw.Output()
        self.similarity_header = ipw.HTML(SIMILARITY_HEADER)
        self.similarity_output = ipw.Output()
        self.trajectory_header = ipw.HTML(TRAJECTORY_HEADER)
        self.trajectory_output = ipw.Output()
        self.sensitivity_header = ipw.HTML(SENSITIVITY_HEADER)
        self.sensitivity_output = ipw.Output()

        # Model-fit section (header and chart stay empty until the first estimate, then follow its method)
        self.model_fit_header = ipw.HTML(value="")
        self.model_fit_output = ipw.Output()

        # Historical claims analyzer (renders immediately)
        self.historical_analyzer_header = ipw.HTML(HISTORICAL_ANALYZER_HEADER)
        self.prefecture_selector = ipw.SelectMultiple(
            options=sorted(self.claims_panel["prefecture_eng"].unique()),
            description="Prefectures:", rows=8,
        )
        self.claim_threshold_slider = ipw.IntSlider(
            description="Min Claim (¥mn):", min=0,
            max=int(self.claims_panel["claim_value"].max()), step=100, value=0,
        )
        self.historical_analyzer_output = ipw.Output()

        # Historical typhoon choropleth (renders immediately)
        self.choropleth_header = ipw.HTML(CHOROPLETH_HEADER)
        self.choropleth_typhoon_dropdown = ipw.Dropdown(
            options=self._build_typhoon_dropdown_options(), description="Typhoon:",
        )
        self.choropleth_output = ipw.Output()

        self.content_area = ipw.VBox(
            [
                self.claims_header, self.forecast_band_note, self.claims_output, self.spacer,
                self.similarity_header, self.similarity_output, self.spacer,
                self.trajectory_header, self.trajectory_output, self.spacer,
                self.sensitivity_header, self.sensitivity_output, self.spacer,
                self.model_fit_header, self.model_fit_output, self.spacer,
                self.historical_analyzer_header,
                ipw.HBox([self.prefecture_selector, self.claim_threshold_slider]),
                self.historical_analyzer_output, self.spacer,
                self.choropleth_header, self.choropleth_typhoon_dropdown, self.choropleth_output,
            ]
        )

        ## Appendix
        self.appendix_title = ipw.HTML(APPENDIX_TITLE)
        self.data_accordion = ipw.Accordion(children=[ipw.HTML(SOURCE_DATA)], selected_index=None)
        self.data_accordion.set_title(0, "Source Data & Methodology")

        self.appendix = ipw.VBox([self.appendix_title, self.data_accordion])

        # Assemble full layout
        self.layout = ipw.VBox([self.header, self.controls, self.content_area, self.appendix])

        # Attach event handlers
        self.init_geoengine_btn.on_click(self._on_click_init_geoengine)
        self.retrieve_btn.on_click(self._on_click_retrieve)
        self.atcf_id_text.observe(self._on_atcf_id_change, names="value")
        self.estimate_btn.on_click(self._on_click_estimate)
        self.export_csv_btn.on_click(self._on_click_export_csv)
        for slider in [self.wind_weight_slider, self.distance_weight_slider]:
            slider.observe(self._on_similarity_weight_change, names="value")
        for control in [self.prefecture_selector, self.claim_threshold_slider]:
            control.observe(self._on_historical_analyzer_change, names="value")
        self.choropleth_typhoon_dropdown.observe(self._on_choropleth_change, names="value")

        # Nothing is connected or retrieved yet: disable "Retrieve Data" and "Estimate Claims"
        self._sync_retrieve_state()
        self._sync_estimate_state()
        # Sections that don't need a target storm render immediately
        self._render_historical_analyzer_section()
        self._render_choropleth_section()

    def show(self):
        """Return the complete application layout for display in a notebook."""
        return self.layout

    # ------------------------------------------------------------------
    # Input gathering
    # ------------------------------------------------------------------
    def _get_ui_inputs(self):
        """
        Snapshot the current state of all UI widgets into ``self.inputs``.

        Returns
        -------
        dict
            Keys: ``atcf_id_text``, ``track_radio``, ``method_radio``,
            ``wind_weight_slider``, ``distance_weight_slider``,
            ``prefecture_selector``, ``claim_threshold_slider``,
            ``choropleth_typhoon_dropdown``.
        """
        self.inputs = {
            "atcf_id_text": self.atcf_id_text.value.strip().upper(),
            "track_radio": self.track_radio.value,
            "method_radio": self.method_radio.value,
            "wind_weight_slider": self.wind_weight_slider.value,
            "distance_weight_slider": self.distance_weight_slider.value,
            "prefecture_selector": list(self.prefecture_selector.value),
            "claim_threshold_slider": self.claim_threshold_slider.value,
            "choropleth_typhoon_dropdown": self.choropleth_typhoon_dropdown.value,
        }

        return self.inputs

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------
    def _on_click_init_geoengine(self, b):
        """
        Create the app's single GeoEngine session, showing its login instructions in the app.

        Parameters
        ----------
        b : ipywidgets.Button
            The button instance that triggered the click (unused).
        """
        self.init_geoengine_btn.button_style = "warning"
        self.geoengine_status.value = (
            '⏳ <span style="color: #FDA315;"><b>Waiting for GeoEngine login: follow the instructions below...</b></span>'
        )
        self.geoengine_output.clear_output()

        # GeoEngineFetcher's constructor runs GeoEngine's device-code login: it prints a link and a code, then blocks
        # until the user authenticates. Running it inside the Output widget shows those prints in the app rather than
        # as unhandled kernel stream messages. The widget swallows exceptions raised inside it, so they're handled here
        with self.geoengine_output:
            try:
                self.geoengine_fetcher = GeoEngineFetcher()
                self.init_geoengine_btn.button_style = "success"
                self.geoengine_status.value = '✅ <span style="color: #1B9D2C;"><b>GeoEngine connected</b></span>'
                logger.info("Initialised GeoEngine session")
            except Exception as e:
                # Any earlier session stays in place, so a failed re-initialisation doesn't disconnect the app
                logger.error(f"Error initialising GeoEngine: {e}", exc_info=True)
                self.init_geoengine_btn.button_style = "danger"
                self.geoengine_status.value = f'❌ <span style="color: #CC0000;"><b>Error: {e}</b></span>'

        self._sync_retrieve_state()

    def _on_click_retrieve(self, b):
        """
        Retrieve the storm's best- and forecast-track data and reset the estimate controls for it.

        Parameters
        ----------
        b : ipywidgets.Button
            The button instance that triggered the click (unused).
        """
        atcf_id = self._get_ui_inputs()["atcf_id_text"]

        if not atcf_id:
            logger.warning("ATCF ID missing, aborting retrieval...")
            self.retrieve_btn.button_style = "danger"
            self.retrieve_status.value = '❌ <span style="color: #CC0000;"><b>Please enter an ATCF ID.</b></span>'
            return

        self.retrieve_btn.button_style = "warning"
        self.retrieve_status.value = (
            f'⏳ <span style="color: #FDA315;"><b>Retrieving {atcf_id} best- and forecast-track data from GeoEngine...</b></span>'
        )

        try:
            self.target_storm_dict = retrieve_storm(atcf_id, self.geoengine_fetcher)
        except Exception as e:
            logger.error(f"Error retrieving {atcf_id}: {e}", exc_info=True)
            self.retrieve_btn.button_style = "danger"
            self.retrieve_status.value = (
                f'❌ <span style="color: #CC0000;"><b>Error: {e}. If the GeoEngine session has expired, '
                f'click "Initialise GeoEngine" again.</b></span>'
            )
            return

        # Offer only the tracks GeoEngine returned data for, defaulting to best track when it's among them
        available_track_lst = [
            track_type for track_type in TRACK_TYPES if self.target_storm_dict["track_dict"][track_type] is not None
        ]
        self.track_radio.options = [(TRACK_LABELS[track_type], track_type) for track_type in available_track_lst]
        self.track_radio.value = DEFAULT_TRACK_TYPE if DEFAULT_TRACK_TYPE in available_track_lst else available_track_lst[0]

        # Clear the previous storm's results so nothing on screen belongs to a different storm
        self.estimate_result_dict = None
        self._clear_target_storm_sections()

        self.retrieve_btn.button_style = "success"
        track_summary = " · ".join(
            f"{TRACK_LABELS[track_type]} {'✓' if track_type in available_track_lst else '— not available'}"
            for track_type in TRACK_TYPES
        )
        self.retrieve_status.value = (
            f'✅ <span style="color: #1B9D2C;"><b>{self.target_storm_dict["storm_name"]} ({self.target_storm_dict["year"]}): '
            f'{track_summary}</b></span>'
        )
        self._sync_estimate_state()

    def _on_atcf_id_change(self, change):
        """Re-check whether "Estimate Claims" still matches the retrieved storm after an ATCF ID edit."""
        self._sync_estimate_state()

    def _on_click_estimate(self, b):
        """
        Estimate the retrieved storm on the selected track with the selected model (no GeoEngine call).

        Parameters
        ----------
        b : ipywidgets.Button
            The button instance that triggered the click (unused).
        """
        inputs = self._get_ui_inputs()
        track_type, estimation_method = inputs["track_radio"], inputs["method_radio"]

        try:
            self.estimate_result_dict = estimate_storm(
                self.target_storm_dict, track_type, self.models[estimation_method], estimation_method, self.claims_panel,
                weight_dict={"wind": inputs["wind_weight_slider"], "distance": inputs["distance_weight_slider"]},
            )
            self.estimate_btn.button_style = "success"
            self._update_estimate_status()
            self._render_claims_section()
            self._render_similarity_section()
            self._render_trajectory_section()
            self._render_sensitivity_section()
            self._render_model_fit_section()
        except Exception as e:
            logger.error(f"Error estimating claims for {self.target_storm_dict['atcf_id']} ({track_type}): {e}", exc_info=True)
            self.estimate_btn.button_style = "danger"
            self.estimate_loading.value = f'❌ <span style="color: #CC0000;"><b>Error: {e}</b></span>'

    def _on_similarity_weight_change(self, change):
        """
        Re-rank the displayed estimate's analogues with new weights.

        No-op until a storm has been estimated — cheap, since only the ranking (not the
        GeoEngine fetch or feature build) depends on the weights. Unlike a dropdown
        selection, 0 is a legitimate slider value (equal-weight the other signal
        entirely), so this only guards on whether an estimate exists yet, not on the new
        value's truthiness.
        """
        if not self.estimate_result_dict:
            return

        inputs = self._get_ui_inputs()
        weight_dict = {"wind": inputs["wind_weight_slider"], "distance": inputs["distance_weight_slider"]}
        # The calculator drops typhoons without GeoEngine features itself, exactly as in estimate_storm
        self.estimate_result_dict["similarity_df"] = self.similarity_calculator.compute(
            target_feature_df=self.estimate_result_dict["feature_df"],
            claims_panel=self.claims_panel,
            weight_dict=weight_dict
        )
        self._render_similarity_section()

    def _on_historical_analyzer_change(self, change):
        """Re-render the historical claims analyzer for the current prefecture/threshold selection."""
        self._render_historical_analyzer_section()

    def _on_choropleth_change(self, change):
        """Re-render the historical choropleth for the newly selected typhoon."""
        self._render_choropleth_section()

    def _on_click_export_csv(self, b):
        """Write the current estimate's tables to CSV under ``output/``."""
        if not self.estimate_result_dict:
            logger.warning("No estimate to export yet.")
            self.export_csv_loading.value = (
                '❌ <span style="color: #CC0000;"><b>Estimate a storm first.</b></span>'
            )
            return

        output_dir = Path(OUTPUT_DIR)
        output_dir.mkdir(exist_ok=True)
        # Method and track are in the filename so estimates of the same storm under different settings don't overwrite each other
        file_stem = (
            f"{self.estimate_result_dict['storm_name']}_{self.estimate_result_dict['year']}_"
            f"{self.estimate_result_dict['estimation_method']}_{self.estimate_result_dict['track_type']}"
        )
        prefix = output_dir / f"{file_stem}_"

        self.estimate_result_dict["prediction_df"].to_csv(f"{prefix}Claims.csv", index=False, encoding="utf-8-sig")
        self.estimate_result_dict["similarity_df"].to_csv(f"{prefix}Similarity.csv", index=False, encoding="utf-8-sig")
        self.estimate_result_dict["sensitivity_df"].to_csv(f"{prefix}Sensitivity.csv", index=False, encoding="utf-8-sig")

        logger.info(f"Exported results for {file_stem} to {output_dir}/")
        self.export_csv_loading.value = (
            f'✅ <span style="color: #1B9D2C;"><b>Exported to {output_dir}/{file_stem}_*.csv</b></span>'
        )

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------
    def _sync_retrieve_state(self):
        """Enable "Retrieve Data" only once a GeoEngine session exists."""
        self.retrieve_btn.disabled = self.geoengine_fetcher is None

    def _sync_estimate_state(self):
        """
        Enable "Estimate Claims" only when a storm is retrieved and the ATCF ID box still names it.

        If the box has been edited to another storm, prompt to retrieve it; if it's edited back,
        restore the last estimate's status line (or clear the prompt).
        """
        atcf_id = self._get_ui_inputs()["atcf_id_text"]
        is_current = self.target_storm_dict is not None and atcf_id == self.target_storm_dict["atcf_id"]
        self.estimate_btn.disabled = not is_current

        if self.target_storm_dict is not None and not is_current:
            self.estimate_loading.value = (
                f'⚠️ <span style="color: #FDA315;"><b>Click "Retrieve Data" for {atcf_id or "the new ATCF ID"} first.</b></span>'
            )
        elif self.estimate_result_dict:
            self._update_estimate_status()
        else:
            self.estimate_loading.value = ""

    def _update_estimate_status(self):
        """Report the displayed estimate's national total, method and track beside "Estimate Claims"."""
        national_claims_bn = self.estimate_result_dict["prediction_df"]["main_ym"].sum() / 1000
        self.estimate_loading.value = (
            f'✅ <span style="color: #1B9D2C;"><b>{self.estimate_result_dict["storm_name"]} ({self.estimate_result_dict["year"]}), '
            f'{TRACK_LABELS[self.estimate_result_dict["track_type"]]}: '
            f'{METHOD_LABELS[self.estimate_result_dict["estimation_method"]]} ¥{national_claims_bn:,.1f}bn</b></span>'
        )

    def _clear_target_storm_sections(self):
        """Empty every storm-specific section (results, forecast note, model fit) and reset the estimate controls."""
        for output in [
            self.claims_output, self.similarity_output, self.trajectory_output,
            self.sensitivity_output, self.model_fit_output,
        ]:
            output.clear_output()
        self.forecast_band_note.value = ""
        self.model_fit_header.value = ""
        self.estimate_btn.button_style = ""
        self.export_csv_loading.value = ""

    # ------------------------------------------------------------------
    # Render methods
    # ------------------------------------------------------------------
    def _render_claims_section(self):
        """Render the per-prefecture claims grid (with national total row), plus the forecast-band note if applicable."""
        self.forecast_band_note.value = FORECAST_BAND_NOTE if self.estimate_result_dict["track_type"] == "forecast" else ""
        grid = self.table_visualiser.generate_claims_grid(self.estimate_result_dict["prediction_df"])
        with self.claims_output:
            self.claims_output.clear_output(wait=True)
            display(grid)

    def _render_similarity_section(self):
        """Render the ranked historical-analogue grid."""
        grid = self.table_visualiser.generate_similarity_grid(self.estimate_result_dict["similarity_df"])
        with self.similarity_output:
            self.similarity_output.clear_output(wait=True)
            display(grid)

    def _render_trajectory_section(self):
        """Render the storm track + wind-swath map."""
        title = f"{self.estimate_result_dict['storm_name']} ({self.estimate_result_dict['year']}), {TRACK_LABELS[self.estimate_result_dict['track_type']]}"
        fig = self.trajectory_visualiser.generate_map(
            self.estimate_result_dict["df_interpolated"], self.estimate_result_dict["merged_swath_df"], title
        )
        with self.trajectory_output:
            self.trajectory_output.clear_output(wait=True)
            fig.show(config=PLOTLY_CONFIG)

    def _render_sensitivity_section(self):
        """Render the per-insurer earnings-sensitivity grid."""
        grid = self.table_visualiser.generate_sensitivity_grid(self.estimate_result_dict["sensitivity_df"])
        with self.sensitivity_output:
            self.sensitivity_output.clear_output(wait=True)
            display(grid)

    def _render_model_fit_section(self):
        """Render the fit chart (and header) of the model behind the displayed estimate."""
        estimation_method = self.estimate_result_dict["estimation_method"]
        model = self.models[estimation_method]
        self.model_fit_header.value = MODEL_FIT_HEADERS[estimation_method]
        fig = (
            self.model_visualiser.generate_loss_cost_curve_plot(model)
            if estimation_method == "loss_cost"
            else self.model_visualiser.generate_loss_ratio_curve_plot(model)
        )
        with self.model_fit_output:
            self.model_fit_output.clear_output(wait=True)
            fig.show(config=PLOTLY_CONFIG)

    def _render_historical_analyzer_section(self):
        """Render the historical claims summary for the selected prefectures/threshold."""
        inputs = self._get_ui_inputs()
        grid = self.table_visualiser.generate_historical_claims_grid(
            self.claims_panel, inputs["prefecture_selector"], inputs["claim_threshold_slider"]
        )
        with self.historical_analyzer_output:
            self.historical_analyzer_output.clear_output(wait=True)
            display(grid)

    def _render_choropleth_section(self):
        """Render the historical typhoon claims choropleth + track."""
        inputs = self._get_ui_inputs()
        storm_map = self.choropleth_visualiser.generate_choropleth(
            self.claims_panel, inputs["choropleth_typhoon_dropdown"]
        )
        with self.choropleth_output:
            self.choropleth_output.clear_output(wait=True)
            display(storm_map)

    def _build_typhoon_dropdown_options(self):
        """(label, typhoon_num) options for the choropleth dropdown, most recent typhoon first."""
        typhoons = (
            self.claims_panel[["typhoon_num", "typhoon_name"]]
            .drop_duplicates()
            .sort_values("typhoon_num", ascending=False)
        )
        return [
            (f"{row.typhoon_name} ({row.typhoon_num})", row.typhoon_num)
            for row in typhoons.itertuples()
        ]
