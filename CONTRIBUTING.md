# Contributing

## Setup
```bash
uv sync                                    # environment from uv.lock, including the dev tools
uv run python -m pre_commit install        # run the checks below on every commit
```

## Tests
```bash
uv run python -m pytest                    # everything
uv run python -m pytest -m "not acceptance"   # fast unit tests (tests/unit/)
uv run python -m pytest -m acceptance      # trains both models on the real panel (tests/acceptance/)
```
Use `python -m pytest` rather than `pytest`: on Windows with Smart App Control, the `.venv\Scripts\*.exe` launchers
can be blocked.

## Checks on each commit
pre-commit runs:
- **ruff** (lint)
- **nbstripout** (removes notebook outputs)
- **gitleaks** (blocks committed secrets)
- **file hygiene:** trailing whitespace, final newline, YAML/TOML syntax, files over 1 MB, merge markers

If a hook rewrites a file (whitespace, notebook outputs), stage it again and re-run the commit. Run everything at once
with `uv run python -m pre_commit run --all-files`.

## Branches and pull requests
1. Branch off `main`, e.g. `fix/scraper-timeout` or `feat/near-miss-chart`.
2. Open a pull request; CI must pass before merging.
3. **Squash-merge**, with a **Conventional Commits PR title**: it becomes the single commit on `main`.

## Conventional Commits
| Type | Use for | Example | Version bump |
|---|---|---|---|
| `feat` | a new capability | `feat(loss-cost): add the near-miss term for 0 kt prefectures` | minor |
| `fix` | a bug fix | `fix(scrapers): log the exception when live scraping fails` | patch |
| `refactor` | restructuring, same behaviour | `refactor(loss-cost): rename _fit_curve_shape to _fit_model` | none |
| `docs` / `test` / `ci` / `chore` | docs, tests, CI, tooling | `test: split tests into unit and acceptance` | none |
| `!` after the type, or a `BREAKING CHANGE:` footer | an incompatible change | `feat(models)!: rename predicted_claims to main_ym` | major |

## Releases
[release-please](https://github.com/googleapis/release-please) keeps a release PR open that bumps the version in
`pyproject.toml` and writes `CHANGELOG.md` from the commit history. Merging that PR tags the version, publishes a
GitHub Release and triggers the deploys. Don't edit `CHANGELOG.md` or the version by hand.

## Docs site
The site at https://gheybar.github.io/japan-typhoon-claims/ is built from `docs/` and the code's docstrings. Preview
it locally with `uv run python -m mkdocs serve`; CI builds it with `--strict` on every pull request, and each release
publishes it.

## Notebooks
Notebooks run from the repo root (`.vscode/settings.json`), which the pipeline's relative paths rely on; restart the
kernel after editing any `.py` file. Their outputs are stripped on commit, so don't rely on saved outputs.
