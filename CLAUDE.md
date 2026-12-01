# CLAUDE.md

Guidance for Claude Code (and humans) working in this repo. The README covers what the app does; this covers how to
work on it.

## Commands
- Environment: `uv sync` (Python 3.11 from `.python-version`; exact versions from `uv.lock`). Change dependencies with
  `uv add` / `uv add --dev` / `uv remove`, never pip.
- Tests: `uv run python -m pytest` (all), `-m "not acceptance"` (fast unit tests, `tests/unit/`), `-m acceptance`
  (trains both models on the real panel, `tests/acceptance/`). Use `python -m pytest`, not `pytest`: on Windows with
  Smart App Control the `.venv\Scripts\*.exe` launchers can be blocked.
- Lint: `uv run python -m ruff check .` (correctness rules only; no formatter enforced yet).
- Hooks: `uv run python -m pre_commit install` once; `uv run python -m pre_commit run --all-files` to check everything.

## Conventions
- NumPy-style docstrings; block comments above code explaining *why*, no trailing full stops in `#` comments.
- Names: DataFrames end `_df`, lists `_lst`, dicts `_dict`, boolean masks start `is_`; columns and variables keep
  their feature names (e.g. `ge_distance_to_trajectory_km`, `capital_max_wind_kt`).
- Commit messages and PR titles follow Conventional Commits (`feat:`, `fix:`, `refactor:`, `docs:`, `test:`, `ci:`,
  `chore:`); release-please reads them for versions and the changelog, so don't edit `CHANGELOG.md` by hand.
- Notebooks run from the repo root (`.vscode/settings.json`); pipeline paths like `pipeline/io/...` rely on it.
  Restart the kernel after editing any `.py` file.

## Loss Cost model vocabulary (`pipeline/models/loss_cost_model.py`)
- One log-linear equation, fitted by PPML:
  `log E[claim/population] = α + β·W·log f(v) + δ·Z + κ·Z·d/100 + λ·Z·log(1+n)`,
  with W = 1 above the onset wind and Z = 1 − W.
- **Damage curve / damage index**: the Emanuel curve f(v) and its value (0–1); **damage-curve shape**: (vhalf, p).
- **Wind curve**: the claim per head `e^α·f(v)^β` for capitals a wind band reached.
- **Near-miss term**: `e^(α+δ)·e^(κ·d/100)·(1+n)^λ` for 0 kt capitals (its distance-decay and capitals-reached terms).
- **Candidate**: one (vhalf, p) pair from the grid. `VONSET` is fixed at 0 kt, so "at or below the onset" = "0 kt".
- The band is the size-split 10th–90th percentile of held-out predicted/actual ratios.

## Data
- Everything the app reads is cached in `pipeline/io/`; refresh it with `pipeline/notebooks/refresh_io.ipynb`.
- The Bloomberg GeoEngine client is licence-gated and not declared as a dependency; without it the app runs on
  `pipeline/io/geoengine_features.csv`. Never commit credentials (gitleaks runs in pre-commit).
