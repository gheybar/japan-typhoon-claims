# Japan Typhoon Claims Tracker

An interactive app that estimates **prefecture-level and national insured typhoon claims in Japan** for any storm,
identified by its ATCF ID. It measures how each prefecture capital was hit (the maximum wind band reaching it and its
distance to the track), converts that into claims with a model trained on GIROJ/GIAJ claims for historical typhoons,
ranks similar past storms, and translates the national estimate into earnings sensitivities for listed insurers.

## Quick start

```bash
uv sync                          # environment from uv.lock
uv run voila app.ipynb           # serve the app as a web page
```

Or run the published image:

```bash
docker run -p 8866:8866 ghcr.io/gheybar/japan-typhoon-claims:latest   # then open http://localhost:8866
```

## The model in one equation

The Loss Cost model fits one log-linear equation by Poisson pseudo-maximum likelihood:

```
log E[claim / population] = α + β·W·log f(v) + δ·Z + κ·Z·d/100 + λ·Z·log(1 + n)
```

`f` is the Emanuel (2011) damage curve of the capital's maximum wind `v`; `W = 1` if a wind band reached the capital and
`Z = 1 − W`; `d` is the capital's distance to the track (km) and `n` the number of capitals the storm reached. The
switches give a **wind curve** for capitals a wind band reached and a **near-miss term** for the rest. The national
band is the size-split 10th–90th percentile of held-out predicted/actual ratios.

## More

- The full user guide, methodology and data-refresh steps are in the
  [README](https://github.com/gheybar/japan-typhoon-claims#readme).
- The [API reference](api/models.md) is generated from the code's docstrings.
- [Contributing](contributing.md) covers setup, tests, commit conventions and releases.
