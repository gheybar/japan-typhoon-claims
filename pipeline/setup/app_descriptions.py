# pipeline/setup/app_descriptions.py
# Header Information
PROJECT_TITLE = """<h2 style="color:orange">Japan Typhoon Claims Tracker</h2>"""
UPDATE_MSG = """
<span style="color:darkorange;">Last updated on Dec 1st, 2026</span>
"""
MODEL_DESCRIPTION = """
<span style="color:darkorange;">The Japan Typhoon Claims Tracker estimates insured wind/flood claims for a live or recent \
typhoon that has not yet settled through GIROJ/GIAJ industry reporting. Enter a storm's ATCF identifier and the \
tool retrieves whichever of its best track (observed) and forecast track (the latest model run) Bloomberg GeoEngine \
has (for a live storm the forecast track is usually the more useful, as its best track is still partial), computes \
each prefecture capital's maximum sustained wind and distance to the storm track, and converts wind speed to a claim estimate with either of two models trained on historical \
typhoons (2011-2024): <b>Loss Cost</b>, one national damage curve fitted to claims per head of prefecture population, \
or <b>Legacy (per-prefecture)</b>, a saturating loss-ratio curve fitted per prefecture. Switching track or model re-estimates \
instantly from the retrieved data; retrieve again for a newer forecast. The storm is also ranked against its closest \
historical analogues by wind and track-proximity similarity.</span>
"""

# Controls Information
STEP_1 = """<p style="color:darkorange;"><strong>Step 1:</strong> Initialise GeoEngine, then log in using the link and code shown below the button. One login serves the whole session.</p>"""
STEP_2 = """<p style="color:darkorange;"><strong>Step 2:</strong> Enter the typhoon's ATCF identifier and retrieve its best- and forecast-track data. Retrieve again for a newer forecast.</p>"""
STEP_3 = """<p style="color:darkorange;"><strong>Step 3:</strong> Choose the track and estimation method, then estimate claims from the retrieved data.</p>"""
STEP_4 = """<p style="color:darkorange;"><strong>Step 4:</strong> Set the relative weight of wind vs. distance similarity for ranking historical analogues.</p>"""
STEP_5 = """<p style="color:darkorange;"><strong>Step 5:</strong> Explore the results below, or use the historical sections independently of an estimate.</p>"""

# Estimation method and storm track labels, keyed as in orchestrators.estimation_workflow (ESTIMATION_METHODS, TRACK_TYPES)
METHOD_LABELS = {"loss_cost": "Loss Cost", "legacy": "Legacy (per-prefecture)"}
TRACK_LABELS = {"best": "Best Track", "forecast": "Forecast Track"}

# Shown under the claims header when the estimate came from a forecast track
FORECAST_BAND_NOTE = """
<p style="color:grey;"><em>Forecast track: the upper/lower band is derived from best-track history and does not include \
track-forecast error, so it under-states the uncertainty of this estimate.</em></p>
"""

# Content Area Information
CLAIMS_HEADER = """<p style="color:darkorange;"><strong><em>Per-Prefecture Claims Estimate</em></strong></p>"""
SIMILARITY_HEADER = """<p style="color:darkorange;"><strong><em>Closest Historical Analogues</em></strong></p>"""
TRAJECTORY_HEADER = """<p style="color:darkorange;"><strong><em>Storm Track and Wind Swaths</em></strong></p>"""
SENSITIVITY_HEADER = """<p style="color:darkorange;"><strong><em>Company Earnings Sensitivity</em></strong></p>"""
MODEL_FIT_HEADERS = {
    "loss_cost": """<p style="color:darkorange;"><strong><em>Loss Cost Model Fit (National Curve)</em></strong></p>""",
    "legacy": """<p style="color:darkorange;"><strong><em>Legacy Model Fit (All Prefectures)</em></strong></p>""",
}
HISTORICAL_ANALYZER_HEADER = """<p style="color:darkorange;"><strong><em>Historical Claims Analyzer</em></strong></p>"""
CHOROPLETH_HEADER = """<p style="color:darkorange;"><strong><em>Historical Typhoon Claims Map</em></strong></p>"""

# Appendix Information
APPENDIX_TITLE = """<h2 style="color:orange">Appendix</h2>"""
SOURCE_DATA = """
<div style="color:darkorange;">
<h4>Data Sources</h4>
<ul>
  <li><b>Historical claims</b>: GIROJ per-prefecture fire/auto wind &amp; flood claims, scaled to GIAJ (Sonpo)
      industry totals — 64 single-typhoon events, 2011-2024.</li>
  <li><b>Historical &amp; live storm tracks/swaths</b>: Bloomberg GeoEngine best-track and forecast cyclone
      datasets, queried by ATCF identifier. Historical wind/distance features are refreshed in batch
      (<code>refresh_io.ipynb</code>, Phase E) using the same feature engine as the storm being estimated.</li>
  <li><b>Prefecture metadata</b>: capital coordinates, region, population, area, density (2025 estimates).</li>
</ul>

<h4>Methodology</h4>
<ul>
  <li><b>Capital max wind (kt)</b> — the highest wind-swath band (from the storm's lifetime footprint) that
      contains a prefecture's capital point.</li>
  <li><b>Distance to trajectory (km)</b> — planar distance from a prefecture's capital to the nearest point on
      the storm's track.</li>
  <li><b>Loss Cost model</b> — one national curve for all 47 prefectures:
      <code>expected claim = population × exp(α + β·log f(V))</code>, where
      <code>f = Vn^p / (1 + Vn^p)</code> and <code>Vn = V / Vhalf</code> is the Emanuel (2011) damage curve, with
      its onset wind fixed at 0 kt. A prefecture whose capital sits outside every wind band gets a near-miss term
      instead, <code>population × exp(α + δ + κ·d/100 + λ·log(1 + n))</code>, where d is its distance to the track (km)
      and n the number of capitals the storm put inside a wind band: it covers the weaker wind and rain the wind
      bands miss, falling away from the track and rising with the storm's footprint, but it can't tell which of
      those prefectures will claim. The damage-curve shape (Vhalf, p) is chosen by grid search and the coefficients are
      fitted by Poisson pseudo-maximum likelihood on every historical prefecture-typhoon row. The fitted curve
      levels off above roughly 90 kt, so a storm stronger than anything in the history is estimated at about the
      per-head level of the strongest observed.</li>
  <li><b>Loss Cost band</b> — each historical typhoon is predicted by a model fitted without it, and the
      predicted/actual ratios of the national totals are collected. The band is the 10th-90th percentile of those
      ratios (an 80% range), taken separately for storms predicted below and above the median size, and applied to
      the full model's central estimate: in-sample for a historical storm, out of sample for a live one. Tested
      strictly out of sample, it contained 42 of the 56 historical storms' actual national totals. Prefecture rows
      share the national band; the estimate is designed for national totals, and individual prefecture figures are
      indicative only. See Forecast track below for what the band leaves out for a live storm.</li>
  <li><b>Legacy model</b> — a saturating curve fit per prefecture: <code>LR = Vn^p / (1 + Vn^p)</code>,
      <code>Vn = max((V - Vonset) / (Vhalf - Vonset), 0)</code>, fit by minimising cross-entropy against loss ratios
      computed as each claim over the prefecture's FY2022 GDP &times; 2.37%, an inherited rate with no recorded
      derivation. That exposure is also the most the model can predict for a prefecture. The upper/lower band is a
      stress scenario, not a statistical interval: every prefecture's fitted Vhalf is shifted by -20 kt (upper) or
      +15 kt (lower).</li>
  <li><b>Forecast track</b> — both bands are derived from best-track history, so for a forecast-track estimate
      they do not include track-forecast error. GeoEngine forecasts also carry no radius of maximum wind, which
      can under-state the capital max wind of a live storm relative to the history.</li>
  <li><b>Similarity score</b> — the five prefectures closest to the estimated storm's track form a comparison set.
      Every historical typhoon is described over the same five prefectures by its mean wind and mean distance to
      track, and scored 0-100% on each against the estimated storm (100% = identical, 0% = the largest gap among the
      historical typhoons, so scores rank analogues rather than measure absolute likeness). The two scores are
      user-weighted and combined; the estimated storm itself is excluded if it is a historical typhoon.</li>
  <li><b>Training data note</b> — claims (GIAJ-scaled), capital max wind, and distance to trajectory are all
      sourced from the current pipeline (claims_df + the refreshed GeoEngine features), computed identically to how
      the estimated storm's own features are derived. Both models train on every prefecture-typhoon row with a
      wind feature, including the zero-claim rows where GIROJ published nothing; Loss Cost fits its single curve on
      the rows whose capital saw a wind band.</li>
</ul>
</div>
"""
