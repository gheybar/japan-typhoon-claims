# pipeline/setup/network.py
import os

# Outbound HTTP settings shared by every scraper/fetcher in pipeline/io
# Nothing is hard-coded: behind a corporate proxy or TLS-inspecting gateway, set the environment variables below
# rather than editing this file, so the same code runs unchanged on a laptop, in CI and in the container

# Empty dict lets requests fall back to the standard HTTP_PROXY / HTTPS_PROXY / NO_PROXY environment variables
PROXIES = {}

# Path to a custom CA bundle (PEM) if outbound TLS is intercepted; True means requests' default certifi bundle
CA_BUNDLE = os.environ.get("TYPHOON_CA_BUNDLE") or True

# Seconds before an outbound request is abandoned
DEFAULT_TIMEOUT = int(os.environ.get("TYPHOON_HTTP_TIMEOUT", 30))
