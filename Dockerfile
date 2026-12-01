# Serves the Japan Typhoon Claims Tracker with Voila on port 8866:
#   docker run -p 8866:8866 ghcr.io/gheybar/japan-typhoon-claims:<version>   then open http://localhost:8866
# Live storm retrieval needs the licence-gated GeoEngine client, which isn't installed here; the app runs on the cached
# historical features in pipeline/io/.
FROM python:3.11-slim-bookworm

# The same uv as local development
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Install the locked runtime dependencies first, so this layer is cached until uv.lock changes
COPY pyproject.toml uv.lock .python-version README.md LICENSE ./
RUN uv sync --locked --no-dev --no-install-project

# Then the project itself
COPY . .
RUN uv sync --locked --no-dev

# Run as an unprivileged user
RUN useradd --create-home app && chown -R app:app /app
USER app

EXPOSE 8866
CMD ["/app/.venv/bin/voila", "app.ipynb", "--no-browser", "--Voila.ip=0.0.0.0", "--port=8866"]
