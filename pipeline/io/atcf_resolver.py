# pipeline/io/atcf_resolver.py
import re
import pandas as pd
import requests
import logging
from pipeline.setup.network import PROXIES, CA_BUNDLE, DEFAULT_TIMEOUT

logger = logging.getLogger(__name__)

# NCICS IBTrACS viewer AJAX endpoint
# Two page types are used:
# 1. YearBasin-<year> -> A specific year's storms (across all basins), as links to storm pages
#                        carrying the storm's IBTrACS ID (SID) and name (in upper case)
# 2. v04r01-<sid> -> A specific storm's detail page, whose "ATCF IDs" cell holds the
#                    ATCF identifier(s) (e.g. WP202019)
NCICS_CONTENT_URL = "https://ncics.org/ibtracs/contentEngine.php?ajax=true&name={name}"

class AtcfResolver:
    """
    Resolve the ATCF ID for every typhoon in ``giroj_claims.csv`` from IBTrACS.

    IBTrACS (the International Best Track Archive) records the ATCF identifier for
    each storm, so a ``(name, year)`` -> ATCF lookup gives a canonical GeoEngine
    key we can persist once and reuse — replacing the fragile ``storm_name``/
    ``year`` string match the GeoEngine side currently relies on, and the
    hand-typed ATCF ID the live app requires.

    Sourced by scraping the NCICS IBTrACS viewer (``ncics.org/ibtracs``). For each
    year in the typhoon universe it fetches that year's storm list once
    (``YearBasin-<year>``) to map name -> IBTrACS SID, then fetches each matched
    storm's page (``v04r01-<sid>``) to read its ATCF cell.

    Mirrors the project's fetch-offline / consume-locally split: like
    ``TrajectoryFetcher`` (which scrapes Digital Typhoon into ``trajectory_files/``
    for ``ClaimsLoader`` to read), this scrapes IBTrACS into ``atcf_id_map.csv`` for a
    future ``ClaimsLoader.enrich_with_atcf_id`` to read. It reuses the same
    ``pipeline.setup.network`` proxy/CA-bundle/timeout configuration, and derives its
    typhoon universe from ``giroj_claims.csv`` via a public ``build_index``, the same
    fetcher-family convention as ``TrajectoryFetcher.build_index``.

    Parameters
    ----------
    None
        This class requires no constructor arguments. Proxy, CA bundle, and
        request timeout are read from ``pipeline.setup.network`` at instantiation.

    Usage
    -----
    >>> resolver = AtcfResolver()
    >>> atcf_df = resolver.build_atcf_id_map() # All typhoons in giroj_claims.csv

    Workflow
    --------
    1. ``build_index()`` — the unique ``(year, typhoon_num, typhoon_name)``
       combinations to resolve, from ``giroj_claims.csv``.
    2. ``fetch_single_year_storms(year)`` — that year's ``name -> [SID]`` map (one request
       per distinct year, cached across typhoons).
    3. ``fetch_single_storm_atcf_ids(sid)`` — the ATCF identifier(s) on a storm's page.
    4. ``resolve_atcf_id(atcf_id_lst)`` — pick one ATCF ID from the pooled candidates,
       preferring a ``WP`` ID (fall back to any, so Central/Eastern-Pacific
       basin-crossers still resolve).
    5. ``build_atcf_id_map()`` — orchestrate 1–4 across every typhoon (fetching each
       matched storm's ATCF IDs inline), log any typhoon with no ATCF ID, and write
       ``atcf_id_map.csv``.

    Returns
    -------
    pd.DataFrame
        ``build_atcf_id_map()`` returns one row per typhoon: ``year``, ``typhoon_num``,
        ``typhoon_name``, ``atcf_id`` (blank where unresolved). Also
        written to ``atcf_id_map.csv``.
    """
    def __init__(self):
        self.session = requests.Session() # Create a persistent session for HTTP requests
        self.session.proxies.update(PROXIES) # Apply proxy configuration
        self.session.verify = CA_BUNDLE # Apply CA bundle for SSL verification
        self.timeout = DEFAULT_TIMEOUT # Set default timeout for requests

    def build_index(self, giroj_path):
        """
        Build the typhoon work-list: the unique ``(year, typhoon_num, typhoon_name)``
        combinations to resolve, read from ``giroj_claims.csv``.

        Like ``TrajectoryFetcher.build_index``, this derives the per-typhoon work-list
        from the compiled GIROJ claims file. ``typhoon_name`` is kept in its original
        casing — the upper-casing needed for the viewer name match happens at
        resolution time in ``build_atcf_id_map``.

        Parameters
        ----------
        giroj_path : str
            Path to the compiled GIROJ claims CSV (source of the typhoon universe).

        Returns
        -------
        pd.DataFrame
            One row per typhoon: ``year``, ``typhoon_num``, ``typhoon_name``.
        """
        logger.info(f"Loading GIROJ claims file from {giroj_path}")
        # Read the compiled GIROJ claims file
        # dtype="Int64" normalises typhoon_num to a decimal-free nullable integer
        giroj_df = pd.read_csv(giroj_path, dtype={"typhoon_num": "Int64"})
        # Recall that the GIROJ claims file contains all events with reported fire/auto insurance claims
        # Keep only typhoon events as the downstream models are typhoon-based
        # Non-typhoon events (rain/hail/other) have a blank typhoon_num
        giroj_df = giroj_df[giroj_df["typhoon_num"].notna()]

        # Build the unique (year, typhoon_num, typhoon_name) combinations to resolve for the ATCF ID of each typhoon
        typhoon_df = (
            giroj_df[["year", "typhoon_num", "typhoon_name"]]
            .drop_duplicates()
            .reset_index(drop=True)
        )
        logger.info(f"Discovered {len(typhoon_df)} typhoons in {giroj_path} to resolve ATCF IDs for")

        return typhoon_df

    def fetch_single_year_storms(self, year):
        """
        Fetch one year's storm list and map UPPER-cased storm name -> IBTrACS storm ID(s).

        The ``YearBasin-<year>`` page lists every basin's storms for the year, so a
        name can (rarely) map to more than one SID; the value is a list to preserve
        every candidate for the caller to disambiguate.

        Parameters
        ----------
        year : int

        Returns
        -------
        dict[str, list[str]]
            ``{STORM_NAME_UPPER: [sid_1, sid_2, ...]}`` for the given year.
        """
        # Fetch the YearBasin page for the given year
        response = self.session.get(NCICS_CONTENT_URL.format(name=f"YearBasin-{year}"), timeout=self.timeout)
        response.raise_for_status()

        # Initialise an empty dictionary to store the mapping of storm names to their list of corresponding IBTrACS SIDs
        name_to_sid_lst_map = {}
        # Run a for loop for each match of the regex pattern in the response text, extracting the SID and storm name
        # The response text contains HTML links of the form: <a href="index.php?name=v04r01-{SID}"> {STORM_NAME} </a>
        # The storm's IBTrACS SID and name are captured in groups for extraction by wrapping them in () respectively
        for sid, name in re.findall(r'v04r01-(\w+)"[^>]*>\s*([^<]+?)\s*</a>', response.text):
            # Dictionary key is the storm name (stripped of whitespace and upper-cased), and the value is a list of SIDs for that name
            # If a storm name appears multiple times in the given year's page (e.g. a name shared across basins),
            # all corresponding SIDs are collected in the list for that name
            name_to_sid_lst_map.setdefault(name.strip().upper(), []).append(sid)

        # Log the number of unique named storms discovered for the given year
        logger.info(f"Fetched {len(name_to_sid_lst_map)} named storms for {year}")

        return name_to_sid_lst_map

    def fetch_single_storm_atcf_ids(self, sid):
        """
        Fetch one storm's page and return the ATCF identifier(s) in its ATCF cell.

        Parameters
        ----------
        sid : str
            IBTrACS Serial ID (e.g. ``"2019278N16165"``).

        Returns
        -------
        list[str]
            Every ``[A-Z]{2}\\d{6}`` ATCF ID in the cell (empty if the storm has
            none recorded — e.g. a weak system JTWC never designated).
        """
        # Fetch the storm's detail page for the given SID
        response = self.session.get(NCICS_CONTENT_URL.format(name=f"v04r01-{sid}"), timeout=self.timeout)
        response.raise_for_status()
        # Search the response text for a regex pattern that matches "ATCF ID" or "ATCF IDs" followed by a table cell
        # The ATCF cell content is captured in a group for extraction by wrapping it in ()
        atcf_cell_match = re.search(r'ATCF IDs?</td>\s*<td>([^<]*)</td>', response.text)
        # If the ATCF cell is not present on the storm's detail page, return an empty list (the storm has no ATCF ID recorded)
        if atcf_cell_match is None:
            return []
        # If the pattern is found, extract the cell content from the captured group
        # The cell content may be blank, a single ATCF ID, or a comma-separated list of ATCF IDs (when a storm crosses basins)
        atcf_cell = atcf_cell_match.group(1)
        # Search the ATCF cell content for a regex pattern that matches ATCF identifiers in the form of two-letter basin code + 6 digits
        # Note that all matches are returned, and not just the first match like in re.search()
        # The ATCF ID is captured in a group for extraction by wrapping it in ()
        # For each match, the captured group (ATCF ID) is stored in a list
        atcf_id_lst = re.findall(r'([A-Z]{2}\d{6})', atcf_cell)

        return atcf_id_lst

    def resolve_atcf_id(self, atcf_id_lst):
        """
        Pick one ATCF ID for a storm from its pooled candidate ATCF IDs.

        Prefers a ``WP`` (Western Pacific) ATCF ID — the basin these Japan-affecting
        typhoons belong to, which also disambiguates a name shared across basins in
        the same year — but falls back to any ATCF ID so a Central/Eastern-Pacific
        storm that crossed into the WP (e.g. Halola 2015 -> ``CP012015``) still
        resolves. Returns None when the list is empty (no candidate carried an ATCF ID).

        Candidates are gathered by the caller (``build_atcf_id_map``), which fetches each
        matched SID's page via ``fetch_single_storm_atcf_ids`` and pools the results;
        this method is the pure WP-preference selection over that pool.

        Parameters
        ----------
        atcf_id_lst : list[str]
            Pooled candidate ATCF IDs for one ``(name, year)`` (e.g. ``["WP202019"]``).

        Returns
        -------
        str or None
        """
        # Initialise a list of ATCF IDs that start with "WP" (Western Pacific)
        wp_ids = [atcf_id for atcf_id in atcf_id_lst if atcf_id.startswith("WP")]
        # Recall that a named storm can have multiple SIDs in a given year (e.g. a name shared across basins),
        # and each SID can have multiple ATCF IDs (e.g. a storm that crossed basins)

        # If there are any "WP" ATCF IDs, return the first one
        if wp_ids:
            atcf_id = wp_ids[0]
            return atcf_id

        # Otherwise, return the first available non-"WP" ATCF ID (or none if the list is empty)
        atcf_id = atcf_id_lst[0] if atcf_id_lst else None
        return atcf_id

    def build_atcf_id_map(self,
                       giroj_path="pipeline/io/giroj_claims.csv",
                       output_path="pipeline/io/atcf_id_map.csv"):
        """
        Resolve an ATCF ID for every typhoon in ``giroj_path`` and write to ``atcf_id_map.csv``.

        Parameters
        ----------
        giroj_path : str
            Path to the compiled GIROJ claims CSV (source of the typhoon universe).
        output_path : str
            Destination CSV for the resolved ``(year, typhoon_num, typhoon_name, atcf_id)`` map.

        Returns
        -------
        pd.DataFrame
        """
        # Discover the unique typhoons (year, JMA typhoon number, typhoon name) from the GIROJ claims file to look up and resolve their ATCF IDs
        typhoon_df = self.build_index(giroj_path)

        # Initialise a dictionary to store year -> storm name -> list of IBTrACS SIDs
        master_name_to_sid_lst_map = {
            year: self.fetch_single_year_storms(int(year))
            for year in typhoon_df["year"].unique()
        }
        # Initialise an empty list to store the resolved ATCF ID for each typhoon
        resolved_atcf_id_lst = []

        # Run a for loop for each typhoon, unpacking its year, JMA typhoon number and typhoon name
        for row in typhoon_df.itertuples():
            year = int(row.year)
            # GIROJ's typhoon_name is stripped of whitespace and upper-cased to match the storm name convention used in the NCICS YearBasin page
            # Then retrieve the corresponding list of IBTrACS SIDs for that storm name for the given year
            # E.g. In 2023, "Yun-yeung" (GIROJ) -> "YUN-YEUNG" (NCICS) -> ["2023247N20130"] (IBTrACS)
            sid_lst = master_name_to_sid_lst_map[year].get(str(row.typhoon_name).strip().upper(), [])
            # Initialise an empty list to store all the ATCF IDs for the current typhoon across all its candidate SIDs
            atcf_id_lst = []
            # Run a for loop for each SID to fetch its ATCF ID(s) and pool them into a single list for further resolution
            for sid in sid_lst:
                atcf_id_lst.extend(self.fetch_single_storm_atcf_ids(sid))

            # Resolve and pick one ATCF ID from the pool for the current typhoon
            atcf_id = self.resolve_atcf_id(atcf_id_lst)
            resolved_atcf_id_lst.append(atcf_id)

        atcf_df = typhoon_df.copy()
        atcf_df["atcf_id"] = resolved_atcf_id_lst

        atcf_df.to_csv(output_path, index=False, encoding="utf-8-sig")
        logger.info(f"Exported ATCF ID mapping file to {output_path}")

        # Identify any typhoons with no ATCF ID (unresolved), can be due to a genuine name mismatch,
        # or a storm that IBTrACS records no ATCF designation for on NCICS
        unresolved_df = atcf_df[atcf_df["atcf_id"].isna()]
        # Log a warning message with the count and list of unresolved typhoons, if any
        if not unresolved_df.empty:
            unresolved_pairs = ", ".join(
                f"{row.typhoon_name} ({row.year})" for row in unresolved_df.itertuples()
            )
            logger.warning(
                f"{len(unresolved_df)}/{len(atcf_df)} typhoons unresolved (blank atcf_id): {unresolved_pairs}"
            )
        # Log the number of typhoons successfully resolved with an ATCF ID
        logger.info(f"Resolved ATCF IDs for {atcf_df['atcf_id'].notna().sum()}/{len(atcf_df)} typhoons")

        return atcf_df
