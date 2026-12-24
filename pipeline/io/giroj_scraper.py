# pipeline/io/giroj_scraper.py
import io
import re
import unicodedata
from pathlib import Path
import requests
from bs4 import BeautifulSoup
import pandas as pd
import logging
from pipeline.setup.network import PROXIES, CA_BUNDLE, DEFAULT_TIMEOUT
from pipeline.setup.prefecture_metadata import PREFECTURE_JPN_TO_ENG, PREFECTURE_NUMBER_MAP

logger = logging.getLogger(__name__)

BASE_URL = "https://www.giroj.or.jp"
DATA_SPACE_URL = f"{BASE_URL}/databank/data_space.html"
ENCODING = "cp932"
YEN_TO_MN = 1_000_000
THOUSAND_YEN_TO_MN = 1_000

# GIROJ's CSV files (typically those associated with auto insurance claims) strip the
# 都/府/県 suffix from prefecture names (e.g. "東京", "大阪", "香川")
# These are the prefectures whose suffix is NOT 県 and so must be restored
# explicitly; 北海道 is already whole and every other prefecture takes 県
SPECIAL_SUFFIX = {
    "東京": "東京都",
    "大阪": "大阪府",
    "京都": "京都府",
}

class GirojScraper:
    """
    Scrape, parse, and unify GIROJ fire and auto insurance wind/flood
    disaster claims into a single prefecture-level panel.

    Downloads the per-event CSVs published at
    giroj.or.jp/databank/data_space.html, parses each according to the GIROJ
    fire/auto data-definition schemas, and merges the two insurance lines into
    one row per prefecture per event.

    Parameters
    ----------
    None
        This class requires no constructor arguments. Proxy, CA bundle, and
        request timeout are read from ``pipeline.setup.network`` at
        instantiation.

    Usage
    -----
    >>> scraper = GirojScraper()
    >>> giroj_df, fire_df, auto_df = scraper.build_giroj_claims()

    Workflow
    --------
    1. ``build_index()`` — discover the available CSVs, preferring a live
       scrape (``_scrape_index()``) and falling back to a local directory
       (``_local_index()``) on network failure.
    2. ``download_csv()`` — fetch a single CSV (web URL or local path),
       decode cp932, and split off the title row.
    3. ``parse_fire_csv()`` / ``parse_auto_csv()`` — aggregate the raw rows
       into the per-prefecture output schema, normalising prefecture names to
       Japanese full-form, English, and JIS number.
    4. ``build_giroj_claims()`` — orchestrate download + parse across all
       discovered CSVs, outer-merge fire and auto into one row per prefecture
       per event, and persist the merged panel to CSV.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        ``build_giroj_claims()`` returns ``(giroj_df, fire_df, auto_df)``:
        the merged prefecture × event panel with fire and auto claim columns
        side by side, plus the intermediate fire-only and auto-only frames.
    """
    def __init__(self):
        self.session = requests.Session() # Create a persistent session for HTTP requests
        self.session.proxies.update(PROXIES) # Apply proxy configuration
        self.session.verify = CA_BUNDLE # Apply CA bundle for SSL verification
        self.timeout = DEFAULT_TIMEOUT # Set default timeout for requests

    def build_index(self):
        """
        Discover the available GIROJ CSVs, preferring a live scrape and
        falling back to the local directory on network failure.

        Only network-level errors (``requests.RequestException``) trigger the
        fallback; any other error (e.g. a parsing bug) propagates so it is not
        silently masked.

        Returns
        -------
        list[dict]
            CSV metadata list, from either the live scrape or local disk.
            See ``_scrape_index`` for the dict schema.
        """
        try:
            csv_metadata_lst = self._scrape_index()
            return csv_metadata_lst

        except requests.RequestException as e:
            logger.warning(f"Live scraping failed ({e}); falling back to local directory")
            csv_metadata_lst = self._local_index()
            return csv_metadata_lst

    def download_csv(self, url):
        """
        Load a single GIROJ CSV and split it into its title row and data body.

        Handles both web URLs (fetched via the session) and local file paths
        (read from disk), so the same method serves live and offline modes.

        Parameters
        ----------
        url : str
            Web URL or local file path to the CSV.

        Returns
        -------
        tuple[str, pd.DataFrame]
            The title string from row 0 (used downstream for event metadata
            parsing), and the CSV body parsed from the header row onwards.
        """
        logger.info(f"Downloading claims CSV from {url}")

        if url.startswith("http"):
            # Fetch the CSV over HTTP and decode with the GIROJ encoding (cp932)
            response = self.session.get(url, timeout=self.timeout)
            response.raise_for_status()
            content = response.content.decode(ENCODING)
        else:
            # Read a pre-downloaded CSV from local disk and decode with the GIROJ encoding (cp932)
            content = Path(url).read_text(encoding=ENCODING)

        # Split the big string into a list of individual rows
        content_rows = content.splitlines()
        # Separate the title row from the actual claims data
        title_row = content_rows[0] if content_rows else ""
        csv_body = "\n".join(content_rows[1:])
        df = pd.read_csv(io.StringIO(csv_body))

        return title_row, df

    def parse_fire_csv(self, csv_metadata, title_row, df):
        """
        Aggregate a raw fire insurance CSV into the per-prefecture output
        schema.

        Sums claims across the 建物 (building vs contents) policy flag within
        each prefecture × damage type × property type combination, pivots the
        GIROJ property/peril codes into named claim-value columns, and attaches
        prefecture identifiers (Japanese, English, JIS number) and event
        metadata.

        Parameters
        ----------
        csv_metadata : dict
            CSV-level metadata from the index, with keys ``url``,
            ``link_text``, ``year``, ``insurance_type``.
        title_row : str
            Title string from row 0, parsed for event metadata.
        df : pd.DataFrame
            Raw fire insurance DataFrame with the six GIROJ columns.

        Returns
        -------
        pd.DataFrame
            One row per (mapped) prefecture, with the six wind/flood ×
            residential/commercial/industrial claim-value columns (millions of
            yen), total ``fire_claim_value`` / ``fire_claim_count``, the three
            prefecture keys, and ``fire_url`` / ``fire_link_text`` provenance.
            Rows whose prefecture could not be mapped to English are dropped.
        """
        # Extract event metadata based on the corresponding CSV title row and year
        event_metadata = self._parse_event_metadata(title_row, year=csv_metadata["year"])

        # Rename columns (they should be insurance type-agnostic at this point)
        df.columns = ["prefecture_jpn", "damage_flag", "property_type",
                       "policy_flag", "claim_count", "claim_value"]
        # Normalise to full-form prefecture names in Japanese
        df["prefecture_jpn"] = df["prefecture_jpn"].map(self._restore_jpn_suffix)
        # Convert claim_count and claim_value to numeric, replacing "-" and anything unparseable with 0
        df["claim_count"] = pd.to_numeric(
            df["claim_count"].astype(str).str.replace("-", ""), errors="coerce"
        ).fillna(0)
        df["claim_value"] = pd.to_numeric(
            df["claim_value"].astype(str).str.replace("-", ""), errors="coerce"
        ).fillna(0)

        # Initialise an empty list to store a row-dictionary for each prefecture
        prefecture_rows = []
        # Run a for loop for each unique prefecture and its relevant slice from the raw DataFrame
        # No pre-aggregation is needed: _sum's .sum() collapses the policy_flag split for each combination
        for pref, pref_df in df.groupby("prefecture_jpn"):
            prefecture_eng = PREFECTURE_JPN_TO_ENG.get(pref, None)
            prefecture_num = PREFECTURE_NUMBER_MAP.get(prefecture_eng, None)
            # First include the prefecture name (Japanese/English), prefecture ISO number, CSV metadata and event metadata
            row = {"prefecture_jpn": pref,
                   "prefecture_eng": prefecture_eng,
                   "prefecture_num": prefecture_num,
                   "fire_url": csv_metadata["url"],
                   "fire_link_text": csv_metadata["link_text"],
                   "year": csv_metadata["year"],
                   **event_metadata}

            # Define a helper function to sum a prefecture's claim values for specific damage flags, property types and policy flags
            # The prefecture's rows are passed in rather than read from the loop, so the helper never depends on the loop's state
            def _sum(pref_df, damage_flags, property_types, policy_flags):
                mask = (
                    pref_df["damage_flag"].isin(damage_flags)
                    & (pref_df["property_type"].isin(property_types))
                    & (pref_df["policy_flag"].isin(policy_flags))
                )
                # Convert the sum of claim values from yen to millions of yen
                filtered_claim_value_sum = pref_df.loc[mask, "claim_value"].sum() / YEN_TO_MN

                return filtered_claim_value_sum

            # Apply the helper function to compute the claim values for each combination of damage flag and property type;
            # policy_flags [0, 1] sums across both building-only (1) and other (0) policies
            row["wind_residential_claim_value"] = _sum(pref_df, [1], [4], [0, 1])
            row["flood_residential_claim_value"] = _sum(pref_df, [2], [4], [0, 1])
            row["wind_commercial_claim_value"] = _sum(pref_df, [1], [1, 9], [0, 1])
            row["flood_commercial_claim_value"] = _sum(pref_df, [2], [1, 9], [0, 1])
            row["wind_industrial_claim_value"] = _sum(pref_df, [1], [2], [0, 1])
            row["flood_industrial_claim_value"] = _sum(pref_df, [2], [2], [0, 1])
            row["fire_claim_value"] = pref_df["claim_value"].sum() / YEN_TO_MN # Total fire claim value across all damage flags and property types in millions of yen
            row["fire_claim_count"] = int(pref_df["claim_count"].sum()) # Total fire claim count across all damage flags and property types
            prefecture_rows.append(row)

        parsed_df = pd.DataFrame(prefecture_rows)

        # Log a warning if there are any prefectures in the parsed DataFrame that could not be mapped to English names
        unmapped_prefectures = parsed_df.loc[parsed_df["prefecture_eng"].isna(), "prefecture_jpn"].unique()
        if len(unmapped_prefectures) > 0:
            logger.warning(
                f"Unmapped prefectures in {csv_metadata['url']}: {unmapped_prefectures}"
            )
        # Filter out rows where the English prefecture name is NaN, as these represent unmapped prefectures
        parsed_df = parsed_df[parsed_df["prefecture_eng"].notna()]
        parsed_df["prefecture_num"] = parsed_df["prefecture_num"].astype(int)

        return parsed_df

    def parse_auto_csv(self, csv_metadata, title_row, df):
        """
        Parse a raw auto insurance CSV into the per-prefecture output schema.

        Auto CSVs are already aggregated by prefecture, so no grouping is
        needed — values are converted to millions of yen and prefecture
        identifiers (Japanese, English, JIS number) plus event metadata are
        broadcast across the rows.

        Parameters
        ----------
        csv_metadata : dict
            CSV-level metadata from the index, with keys ``url``,
            ``link_text``, ``year``, ``insurance_type``.
        title_row : str
            Title string from row 0, parsed for event metadata.
        df : pd.DataFrame
            Raw auto insurance DataFrame with three GIROJ columns.

        Returns
        -------
        pd.DataFrame
            One row per (mapped) prefecture, with ``auto_claim_value`` (millions
            of yen), ``auto_claim_count``, the three prefecture keys, and
            ``auto_url`` / ``auto_link_text`` provenance. Rows whose prefecture
            could not be mapped to English are dropped.
        """
        # Extract event metadata based on the corresponding CSV title row and year
        event_metadata = self._parse_event_metadata(title_row, year=csv_metadata["year"])

        # Rename columns (they should be insurance type-agnostic at this point)
        df.columns = ["prefecture_jpn", "claim_count", "claim_value"]
        # Normalise to full-form prefecture names in Japanese
        df["prefecture_jpn"] = df["prefecture_jpn"].map(self._restore_jpn_suffix)
        # Map Japanese prefecture names to English using the PREFECTURE_JPN_TO_ENG dictionary
        df["prefecture_eng"] = df["prefecture_jpn"].map(PREFECTURE_JPN_TO_ENG)
        # Map English prefecture names to their corresponding ISO numbers using the PREFECTURE_NUMBER_MAP dictionary
        df["prefecture_num"] = df["prefecture_eng"].map(PREFECTURE_NUMBER_MAP)
        # Convert claim_count and claim_value to numeric, replacing "-" and anything unparseable with 0
        df["claim_count"] = pd.to_numeric(
            df["claim_count"].astype(str).str.replace("-", ""),
            errors="coerce",
        ).fillna(0)
        df["claim_value"] = pd.to_numeric(
            df["claim_value"].astype(str).str.replace("-", ""),
            errors="coerce",
        ).fillna(0)

        # Unlike for fire insurance, auto insurance claims are already aggregated by prefecture in the raw CSV
        # So we can directly broadcast and/or compute the required columns without further grouping
        df["auto_url"] = csv_metadata["url"]
        df["auto_link_text"] = csv_metadata["link_text"]
        df["year"] = csv_metadata["year"]
        # Run a for loop for each key-value pair in the event metadata dictionary to broadcast the value to a new column across all prefecture rows
        for k, v in event_metadata.items():
            df[k] = v
        df["auto_claim_value"] = df["claim_value"] / THOUSAND_YEN_TO_MN # Total auto insurance claim value in millions of yen
        df["auto_claim_count"] = df["claim_count"].astype(int) # Total auto insurance claim count
        df = df.drop(columns=["claim_count", "claim_value"]) # Drop the original claim_count and claim_value columns as they are no longer needed

        parsed_df = df.copy()

        # Log a warning if there are any prefectures in the parsed DataFrame that could not be mapped to English names
        unmapped_prefectures = parsed_df.loc[parsed_df["prefecture_eng"].isna(), "prefecture_jpn"].unique()
        if len(unmapped_prefectures) > 0:
            logger.warning(
                f"Unmapped prefectures in {csv_metadata['url']}: {unmapped_prefectures}"
            )
        # Filter out rows where the English prefecture name is NaN, as these represent unmapped prefectures
        parsed_df = parsed_df[parsed_df["prefecture_eng"].notna()]
        parsed_df["prefecture_num"] = parsed_df["prefecture_num"].astype(int)

        return parsed_df

    def build_giroj_claims(self, output_path="pipeline/io/giroj_claims.csv"):
        """
        Orchestrate download + parse across all discovered CSVs, merge fire and
        auto claims into one row per prefecture per event, and persist the merged
        panel to CSV for the offline serve path (``ClaimsLoader``) to consume.

        Parameters
        ----------
        output_path : str
            Destination CSV path for the merged prefecture × event panel. Written
            with ``utf-8-sig`` so the Japanese ``prefecture_jpn`` column renders
            correctly in Excel. Resolved relative to the current working
            directory, so run callers from the repo root.

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
            ``(giroj_df, fire_df, auto_df)``:

            - ``giroj_df`` — one row per prefecture × event, with the six fire
              claim-value columns and ``auto_claim_value`` side by side, plus the
              combined ``giroj_claim_value`` and ``giroj_claim_count`` (fire + auto), per-source
              counts and provenance (``fire_*`` / ``auto_*``). Sorted by year (descending),
              typhoon number, event name, then prefecture number. Prefecture-events
              present in only one source have NaN in the other source's columns
              (outer join). Also written to ``output_path``.
            - ``fire_df`` / ``auto_df`` — the intermediate per-source frames
              before merging, one row per prefecture per event.
        """
        # Build the index (metadata) of all available GIROJ CSVs, preferring a live scrape and falling back to a local directory on network failure
        csv_metadata_lst = self.build_index()
        # Intialise empty lists to store the parsed DataFrames for fire and auto insurance claims
        fire_df_lst = []
        auto_df_lst = []

        # Run a for loop for each CSV metadata dictionary to download and parse the corresponding CSV file
        # Each parsed DataFrame should have one row per prefecture, with aggregated claim values and counts for a specific event
        for csv_metadata in csv_metadata_lst:
            title_row, df = self.download_csv(url=csv_metadata["url"])

            # For fire insurance claims
            if csv_metadata["insurance_type"] == "fire":
                parsed_df = self.parse_fire_csv(csv_metadata, title_row, df)
                fire_df_lst.append(parsed_df)
            # For auto insurance claims
            else:
                parsed_df = self.parse_auto_csv(csv_metadata, title_row, df)
                auto_df_lst.append(parsed_df)

        # Concatenate the parsed DataFrames across all events with fire and auto insurance claims, respectively, into two master DataFrames
        fire_df = pd.concat(fire_df_lst, ignore_index=True)
        auto_df = pd.concat(auto_df_lst, ignore_index=True)

        # Merge fire and auto insurance claims into one row per prefecture × event
        merge_cols = ["prefecture_jpn", "prefecture_eng", "prefecture_num", "year", "event_name", "event_type", "typhoon_num", "typhoon_name"]
        # Outer-join the master DataFrames, also keeping prefecture-events that appear in only one source (fire or auto) and filling the other source's columns with NaN
        giroj_df = pd.merge(
            fire_df, auto_df, on=merge_cols, how="outer",
            suffixes=("_fire", "_auto")
        )
        # Combine GIROJ claim payments and counts per prefecture × event across fire and auto insurance (NaNs are treated as 0)
        giroj_df["giroj_claim_value"] = (
            giroj_df["fire_claim_value"].fillna(0) + giroj_df["auto_claim_value"].fillna(0)
        )
        giroj_df["giroj_claim_count"] = (
            giroj_df["fire_claim_count"].fillna(0) + giroj_df["auto_claim_count"].fillna(0)
        )
        # Reorder columns
        ordered_cols = (
            merge_cols
            + ["fire_url", "fire_link_text", "auto_url", "auto_link_text",
               "wind_residential_claim_value", "flood_residential_claim_value",
               "wind_commercial_claim_value", "flood_commercial_claim_value",
                "wind_industrial_claim_value", "flood_industrial_claim_value",
                "fire_claim_value", "fire_claim_count",
                "auto_claim_value", "auto_claim_count",
                "giroj_claim_value", "giroj_claim_count"]
        )
        giroj_df = giroj_df[ordered_cols]
        # Sort the DataFrame within each year by typhoon number, event name (relevant for non-typhoon events like rail/hail), and prefecture number
        sort_cols = ["year", "typhoon_num", "event_name", "prefecture_num"]
        giroj_df = giroj_df.sort_values(sort_cols, ascending=[False, True, True, True]).reset_index(drop=True)

        # Normalise typhoon_num to a decimal-free nullable integer so it exports as, for example "202410" and not "202410.0"
        # Allows consistent joins across the GIROJ/GIAJ claims files
        giroj_df["typhoon_num"] = pd.to_numeric(giroj_df["typhoon_num"], errors="coerce").astype("Int64")

        # utf-8-sig so the Japanese titles render correctly when opened in Excel
        giroj_df.to_csv(output_path, index=False, encoding="utf-8-sig")
        logger.info(f"Exported GIROJ claims file to {output_path}")

        # Log the number of unique events
        event_cols = ["year", "event_name"]
        logger.info(
            f"Number of unique events (GIROJ) — merged claims: {giroj_df[event_cols].drop_duplicates().shape[0]}, "
            f"fire claims: {fire_df[event_cols].drop_duplicates().shape[0]}, "
            f"auto claims: {auto_df[event_cols].drop_duplicates().shape[0]}"
            )

        return giroj_df, fire_df, auto_df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _scrape_index(self):
        """
        Discover GIROJ wind/water disaster CSVs by scraping the live Data
        Space page.

        Parses the data space HTML and extracts every fire/auto claims CSV
        link with its metadata. Used as the primary discovery strategy by
        ``build_index()``.

        Returns
        -------
        list[dict]
            One dict per CSV, each with keys: ``url``, ``link_text``,
            ``year``, and ``insurance_type`` ("fire" or "auto").
        """
        logger.info(f"Scraping GIROJ data space page at {DATA_SPACE_URL}")

        # Fetch GIROJ's data space page and parse it with BeautifulSoup
        response = self.session.get(DATA_SPACE_URL, timeout=self.timeout)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, "html.parser")

        # Initialise an empty list to store the discovered CSV links and their metadata
        csv_metadata_lst = []
        # Run a for loop for each <a> tag (link) in the parsed HTML tree that has an href attribute
        for link in soup.find_all("a", href=True):
            # Extract the href attribute of the link
            href = link["href"]
            # Skip any link that does not contain "fusuisai" or does not end with ".csv", such as navigation, footer etc.
            # "fusuisai" is a keyword indicating that the link is related to wind/flood disaster claims data
            if "fusuisai" not in href or not href.endswith(".csv"):
                continue

            # Construct the full URL for the CSV file, handling relative paths
            url = BASE_URL + href if href.startswith("/") else href
            # Extract the visible clickable text of the link and strip whitespace
            link_text = link.get_text(strip=True)
            # Extract the year from the full URL
            year = self._extract_year_from_url(url=url)
            # Determine the insurance type based on keywords in the full URL
            if "kasai" in url:
                insurance_type = "fire"
            elif "jidosha" in url:
                insurance_type = "auto"
            else:
                continue

            # Create a dictionary with the CSV file's metadata
            csv_metadata = {
                "url": url,
                "link_text": link_text,
                "year": year,
                "insurance_type": insurance_type
            }
            csv_metadata_lst.append(csv_metadata)
        logger.info(f"Discovered {len(csv_metadata_lst)} GIROJ CSVs via scraping")

        return csv_metadata_lst

    def _local_index(self, dir="pipeline/io/giroj_input_files"):
        """
        Discover GIROJ CSVs from a local directory as an offline fallback.

        Used by ``build_index()`` when the live scrape fails (e.g. proxy/SSL
        issues). Builds the same metadata list as ``_scrape_index()`` but from
        pre-downloaded files, deriving year and insurance type from each
        filename.

        Parameters
        ----------
        dir : str
            Directory containing pre-downloaded GIROJ CSV files.

        Returns
        -------
        list[dict]
            One dict per CSV, each with keys: ``url`` (local path),
            ``link_text`` (None), ``year``, and ``insurance_type``
            ("fire" or "auto").
        """
        logger.info(f"Discovering GIROJ CSVs from local directory in {dir}")

        # Initialise an empty list to store the local CSV files and their metadata
        csv_metadata_lst = []
        # Run a for loop for each CSV file path in the local directory that contains "fusuisai"
        # "fusuisai" is a keyword indicating that the link is related to wind/flood disaster claims data
        for path in sorted(Path(dir).glob("*fusuisai*.csv")):
            # Store the full CSV file path
            url = str(path)
            # Extract the year from the full path
            year = self._extract_year_from_url(url=url)
            # Determine the insurance type based on keywords in the CSV file path
            if "kasai" in url:
                insurance_type = "fire"
            elif "jidosha" in url:
                insurance_type = "auto"
            else:
                continue

            # Create a dictionary with the CSV file's metadata
            csv_metadata = {
                "url": url,
                "link_text": None,
                "year": year,
                "insurance_type": insurance_type
            }
            csv_metadata_lst.append(csv_metadata)
        logger.info(f"Discovered {len(csv_metadata_lst)} GIROJ CSVs in {dir}")

        return csv_metadata_lst

    def _extract_year_from_url(self, url):
        """
        Extract the fiscal year from a GIROJ CSV URL or filename.

        Parameters
        ----------
        url : str
            CSV URL or path, e.g. ``.../kasai_fusuisai_2022_3.csv``.

        Returns
        -------
        int or None
            The 4-digit year from the ``fusuisai_YYYY_`` pattern, or None if
            the pattern is absent.
        """
        # Search the URL for a regex pattern that matches "fusuisai_YYYY_"
        # The 4-digit year is captured in a group for extraction by wrapping it in ()
        year_match = re.search(r"fusuisai_(\d{4})_", url)
        # If the pattern is found, convert the captured group to an integer; otherwise, return None
        year = int(year_match.group(1)) if year_match else None

        return year

    def _parse_event_metadata(self, title_row, year):
        """
        Extract event metadata from a GIROJ CSV title row.

        Normalises the title to ASCII (NFKC), extracts the bracketed event
        name, classifies the event type, and — for typhoons — derives the JMA
        number and international name.

        Parameters
        ----------
        title_row : str
            Title string from row 0 of the CSV.
        year : int
            Fiscal year, used to build the JMA typhoon number (``{year}{NN}``).

        Returns
        -------
        dict
            Keys: ``event_name``, ``event_type`` ("typhoon"/"rain"/"hail"/
            "other"), ``typhoon_num`` (``{year}{NN}`` string, or None for
            non-typhoons), and ``typhoon_name`` (international name, or None).
        """
        # GIROJ CSV title rows use full-width forms
        # Normalise full-width characters to ASCII (e.g. digits ５=>5, parentheses （）=>(), angle brackets ＜＞=><>)
        title_row = unicodedata.normalize("NFKC", title_row)
        # Search the CSV's title row for a regex pattern that matches "<xxx>" (the brackets are ASCII after NFKC normalisation above)
        # The text between the brackets is captured in a group for extraction by wrapping it in ()
        event_name_match = re.search(r"<(.+?)>", title_row)
        # If the pattern is found, extract the event name from the captured group; otherwise, return the full title row
        event_name = event_name_match.group(1) if event_name_match else title_row

        # Classify event type based on keywords within the event name
        if "台風" in event_name:
            event_type = "typhoon"
        elif any(kw in event_name for kw in ["豪雨", "大雨", "前線"]):
            event_type = "rain"
        elif "雹" in event_name:
            event_type = "hail"
        else:
            event_type = "other"

        # Initialise the JMA number and international name as None as only typhoon events carry them
        typhoon_num = None
        typhoon_name = None
        if event_type == "typhoon":
            # Search the event name for a regex pattern that matches "台風第XX号" or "台風XX号"
            # The number between 台風第/台風 and 号 is captured in a group for extraction by wrapping it in ()
            typhoon_num_match = re.search(r"台風第?(\d+)号", event_name)
            # Search the event name for a regex pattern that matches an English name found inside both Japanese and ASCII parentheses
            # The English name is captured in a group for extraction by wrapping it in ()
            typhoon_name_match = re.search(r"[（(]([A-Za-z][\w-]*)[)）]", event_name)

            # If the pattern is found, extract the typhoon number from the captured group and pad to 2 digits to match the JMA convention
            if typhoon_num_match:
                jma_num = typhoon_num_match.group(1).zfill(2)
                typhoon_num = f"{year}{jma_num}"
            # If the pattern is found, extract the typhoon name from the captured group
            if typhoon_name_match:
                typhoon_name = typhoon_name_match.group(1)

        # Create a dictionary with the event's metadata
        event_metadata = {
            "event_name": event_name,
            "event_type": event_type,
            "typhoon_num": typhoon_num,
            "typhoon_name": typhoon_name
        }

        return event_metadata

    def _restore_jpn_suffix(self, name):
        """
        Restore the full-form Japanese prefecture name.

        GIROJ's auto CSVs report prefectures without their 都/府/県 suffix
        (e.g. "東京", "石川"), whereas fire CSVs use the full form. This
        normalises the auto form up to the full form so both sources share
        one prefecture key. Full-form names (and 北海道) pass straight through.

        Parameters
        ----------
        name : str
            Prefecture name, either full-form (fire) or suffix-stripped (auto).

        Returns
        -------
        str
            Full-form Japanese prefecture name.
        """
        name = str(name).strip()
        # If the prefecture name is already full-form or 北海道, retain as it is
        if name in PREFECTURE_JPN_TO_ENG:
            return name
        # If the prefecture name is one of the special cases (東京, 大阪, 京都), restore its full-form suffix
        if name in SPECIAL_SUFFIX:
            return SPECIAL_SUFFIX[name]
        # For all other prefectures, append the 県 suffix to restore the full-form name
        return name + "県"
