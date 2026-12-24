# pipeline/io/trajectory_fetcher.py
from pathlib import Path
import requests
import pandas as pd
import logging
from pipeline.setup.network import PROXIES, CA_BUNDLE, DEFAULT_TIMEOUT

logger = logging.getLogger(__name__)

# Digital Typhoon (NII/JMA) GeoJSON best-track endpoint, one file per JMA typhoon number
# {num} is the zero-padded YYYYNN typhoon number (e.g. 202410)
DIGITAL_TYPHOON_URL = "http://agora.ex.nii.ac.jp/digital-typhoon/geojson/wnp/{num}.en.json"

class TrajectoryFetcher:
    """
    Download per-typhoon best-track trajectory GeoJSON files from Digital
    Typhoon (NII/JMA) into a local folder for ``ClaimsLoader`` to consume.

    For every typhoon number in the compiled GIROJ claims file, fetches
    ``.../digital-typhoon/geojson/wnp/{num}.en.json`` and saves it byte-for-byte
    to ``pipeline/io/trajectory_files/{num}.json``. These are the point-track
    files (per-point wind/pressure + typhoon name) from which ``ClaimsLoader``
    derives each prefecture's distance-to-trajectory and wind-at-closest-point
    features. This is a raw web scrape, distinct from the GeoEngine wind-swath
    data served by ``GeoEngineFetcher``.

    Parameters
    ----------
    None
        This class requires no constructor arguments. Proxy, CA bundle, and
        request timeout are read from ``pipeline.setup.network`` at
        instantiation.

    Usage
    -----
    >>> fetcher = TrajectoryFetcher()
    >>> downloaded_typhoons, missing_typhoons = fetcher.build_trajectory_files() # All typhoons in giroj_claims.csv
    >>> downloaded_typhoons, missing_typhoons = fetcher.build_trajectory_files(typhoon_num_lst=[202410]) # Ad-hoc list of typhoon numbers

    Workflow
    --------
    1. ``build_index()`` — determine which typhoon numbers to fetch, either from
       an explicit list or from the ``typhoon_num`` column of ``giroj_claims.csv``.
    2. ``download_json()`` — fetch a single typhoon's trajectory GeoJSON, returning
       its raw bytes (or None if Digital Typhoon has no file for that number).
    3. ``build_trajectory_files()`` — orchestrate the download across every
       discovered typhoon number, writing each successful response to disk.

    Returns
    -------
    tuple[list[int], list[int]]
        ``build_trajectory_files()`` returns ``(downloaded, missing)`` — the
        typhoon numbers written this run (each also saved to
        ``pipeline/io/trajectory_files/{num}.json``) and those Digital Typhoon
        served no file for.
    """
    def __init__(self):
        self.session = requests.Session() # Create a persistent session for HTTP requests
        self.session.proxies.update(PROXIES) # Apply proxy configuration
        self.session.verify = CA_BUNDLE # Apply CA bundle for SSL verification
        self.timeout = DEFAULT_TIMEOUT # Set default timeout for requests

    def build_index(self, giroj_path, typhoon_num_lst=None):
        """
        Determine the list of padded JMA typhoon numbers whose trajectories to download.

        If an explicit list is supplied it is coerced to integers and used
        directly (for ad-hoc / single typhoon refreshes); otherwise the distinct
        non-null ``typhoon_num`` values are read from the compiled GIROJ claims
        file as a nullable ``Int64`` column — one typhoon per event, so no
        comma-splitting is needed.

        Both paths deliberately return **integers**, and this matters: the
        typhoon number is interpolated into the Digital Typhoon URL
        (``download_json``) and the output filename (``build_trajectory_files``),
        so it must render without a decimal point. An integer renders cleanly as
        ``202410``; a float such as ``202410.0`` would produce a broken URL
        (``.../202410.0.en.json``) and filename (``202410.0.json``). Reading the
        claims column as ``Int64`` and ``int``-coercing the explicit list are what
        guarantee this.

        Parameters
        ----------
        giroj_path : str
            Path to the compiled GIROJ claims CSV (source of typhoon numbers when
            ``typhoon_num_lst`` is not provided).
        typhoon_num_lst : list[int], optional
            Explicit typhoon numbers to fetch; each element is coerced to ``int``
            (so numeric strings like ``"202410"`` are also accepted). When given,
            ``giroj_path`` is ignored.

        Returns
        -------
        list[int]
            Distinct padded JMA typhoon numbers as integers (e.g. ``202410``) — never
            floats, so they interpolate cleanly into the download URL and the
            saved filename.
        """
        # If an explicit list of typhoon numbers is supplied, use them directly (ad-hoc refresh)
        if typhoon_num_lst is not None:
            # Convert any numeric typhoon numbers to integers
            typhoon_num_lst = [int(num) for num in typhoon_num_lst]
            logger.info(f"Using {len(typhoon_num_lst)} explicitly supplied typhoon numbers")

            return typhoon_num_lst

        # Otherwise read the compiled GIROJ claims file to discover which typhoons to fetch
        # dtype="Int64" normalises typhoon_num to a decimal-free nullable integer
        giroj_df = pd.read_csv(giroj_path, dtype={"typhoon_num": "Int64"})
        # Keep only the distinct, non-null typhoon numbers (non-typhoon events carry a blank)
        typhoon_num_lst = sorted(giroj_df["typhoon_num"].dropna().unique().tolist())
        logger.info(f"Discovered {len(typhoon_num_lst)} typhoon numbers in {giroj_path}")

        return typhoon_num_lst

    def download_json(self, typhoon_num):
        """
        Fetch a single typhoon's trajectory GeoJSON from Digital Typhoon.

        Parameters
        ----------
        typhoon_num : int
            Padded JMA typhoon number (e.g. 202410).

        Returns
        -------
        bytes or None
            The raw GeoJSON bytes on HTTP 200, or None when Digital Typhoon has
            no file for that number (any non-200 response) — the caller skips
            those gracefully.
        """
        # Format the per-typhoon Digital Typhoon endpoint with the padded JMA typhoon number
        # Note that typhoon number needs to be an integer (not float) to render cleanly in the URL (e.g. 202410, not 202410.0)
        url = DIGITAL_TYPHOON_URL.format(num=typhoon_num)
        logger.info(f"Downloading trajectory JSON from {url}")
        # Fetch the JSON over HTTP
        response = self.session.get(url, timeout=self.timeout)

        # If the responded HTTP status code is non-200 (eg. 404 for a typhoon that Digital Typhoon does not carry),
        # Log a warning and return None to indicate that the trajectory JSON file is missing for that typhoon number
        # This allows us to skip missing typhoons gracefully without raising an exception
        if response.status_code != 200:
            logger.warning(f"No trajectory JSON for typhoon {typhoon_num} (HTTP {response.status_code})")
            content = None
            return content

        # Otherwise return the raw bytes of the GeoJSON content for that typhoon number
        content = response.content
        return content

    def build_trajectory_files(self,
                               giroj_path="pipeline/io/giroj_claims.csv",
                               output_dir="pipeline/io/trajectory_files",
                               typhoon_num_lst=None):
        """
        Download every discovered typhoon's trajectory GeoJSON to the output folder.

        Re-downloads all typhoons on every call (no skip/cache). Writes are
        non-destructive: the folder is created if missing but never wiped, and a
        file is only (over)written on a successful HTTP 200 — so a transient
        failure or a since-removed typhoon leaves any previously fetched file
        intact.

        Parameters
        ----------
        giroj_path : str
            Path to the compiled GIROJ claims CSV (source of typhoon numbers when
            ``typhoon_num_lst`` is not provided).
        output_dir : str
            Directory to write the ``{num}.json`` trajectory files into.
        typhoon_num_lst : list[int], optional
            Explicit typhoon numbers to fetch, passed through to ``build_index``.

        Returns
        -------
        tuple[list[int], list[int]]
            ``(downloaded_typhoons, missing_typhoons)`` — the typhoon numbers
            written to disk this run, and those that returned a non-200 (skipped,
            leaving any existing file intact).
        """
        # Ensure that the output folder for the trajectory JSONs exists
        # If it does not exist, create it (including any necessary parent directories); otherwise, do nothing (exist_ok=True)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Discover the JMA typhoon numbers whose trajectories to download, either from an explicit list or from the GIROJ claims CSV
        typhoon_num_lst = self.build_index(giroj_path, typhoon_num_lst)

        # Initialise empty lists to store the typhoons which were downloaded vs missing
        downloaded_typhoons = []
        missing_typhoons = []

        # Run a for loop for each JMA typhoon number to download and save the corresponding trajectory JSON file
        for typhoon_num in typhoon_num_lst:
            # Retrieve the raw GeoJSON bytes for the current typhoon number on HTTP 200, or None on non-200 responses
            content = self.download_json(typhoon_num)
            # On non-200 responses, record the JMA typhoon number as missing and skip to the next typhoon
            # Any previously downloaded JSON file for that typhoon remains intact
            if content is None:
                missing_typhoons.append(typhoon_num)
                continue

            # Otherwise on successful HTTP 200, write the raw GeoJSON bytes to a file named {typhoon_num}.json in the output folder
            # Digital Typhoon's native schema (keys like class and display_name) is preserved
            # Any previously downloaded JSON file for this typhoon is overwritten with the new content
            output_path = output_dir / f"{typhoon_num}.json"
            output_path.write_bytes(content)
            downloaded_typhoons.append(typhoon_num)

        logger.info(
            f"Number of trajectory JSON files (Digital Typhoon) — downloaded: {len(downloaded_typhoons)}, "
            f"missing: {len(missing_typhoons)}"
        )

        return downloaded_typhoons, missing_typhoons
