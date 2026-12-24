# pipeline/io/giaj_scraper.py
import re
import unicodedata
from pathlib import Path
import requests
from bs4 import BeautifulSoup
import pandas as pd
import pymupdf
import logging
from pipeline.setup.network import PROXIES, CA_BUNDLE, DEFAULT_TIMEOUT

logger = logging.getLogger(__name__)

BASE_URL = "https://www.sonpo.or.jp"
WEATHER_URL = f"{BASE_URL}/report/statistics/disaster/weather.html"

# Substring shared by every per-event payment PDF link; reliably separates them
# from navigation/footer/unrelated links on the weather disaster page
PDF_MARKER = "ctuevu000000j470-att/"
# Japanese monetary units -> multiplier that normalises a figure to millions of yen (matching GIROJ's unit)
UNIT_TO_MN = {"億円": 100, "百万円": 1, "万円": 0.01, "千円": 0.001, "円": 1e-6}
# Grammatical connectives that link the event to the report in a GIAJ PDF file's title
# Table rows and the snapshot line do not use these, so the first line containing one is the event title
TITLE_CONNECTIVES = ("による", "に係る", "にかかる", "に関する")

class GiajScraper:
    """
    Compile the GIAJ (Sonpo) industry-total scaling source from the weather
    disaster payment PDFs into a reviewable table.

    Discovers the per-event PDFs published at
    sonpo.or.jp/report/statistics/disaster/weather.html, downloads and reads
    them, parses each event title into a typhoon number (flagging bundled /
    non-typhoon events that cannot be attributed to a single typhoon), and
    surfaces best-effort candidate payment figures from the PDF text. The output
    is a review sheet for human validation; the validated subset becomes
    ``giaj_claims.csv``, the per-typhoon industry total consumed by
    ``ClaimsLoader``'s GIROJ→GIAJ scaling.

    Parameters
    ----------
    None
        This class requires no constructor arguments. Proxy, CA bundle, and
        request timeout are read from ``pipeline.setup.network`` at
        instantiation.

    Usage
    -----
    >>> scraper = GiajScraper()
    >>> review_df = scraper.build_review_sheet() # Download + parse -> pipeline/io/giaj_review.csv
    >>> # ...human fills reviewed_figure (as reported) in pipeline/io/giaj_review.csv...
    >>> giaj_claims = scraper.build_giaj_claims() # Validated subset -> pipeline/io/giaj_claims.csv

    Workflow
    --------
    1. ``build_index()`` — discover the event PDFs, preferring a live scrape
       (``_scrape_index()``) and falling back to a local directory
       (``_local_index()``) on network failure.
    2. ``download_pdf()`` — fetch/open a single PDF (web URL or local path) and
       return its full text.
    3. ``parse_pdf()`` — turn one PDF's text into a review row: locate the title
       line, derive its ``event_type`` and typhoon number, and surface best-effort
       candidate payment figures (via ``_extract_title_line`` /
       ``_parse_event_metadata`` / ``_extract_candidate_figures``).
    4. ``build_review_sheet()`` — orchestrate the above into a human-review CSV;
       ``build_giaj_claims()`` exports the validated single-typhoon subset.

    Returns
    -------
    pd.DataFrame
        ``build_review_sheet()`` returns one row per event PDF (as-reported
        candidate figures + ``best_guess_figure``/``best_guess_unit`` + a blank
        ``reviewed_figure`` for the reviewer); ``build_giaj_claims()`` returns
        the typhoon-only subset of the review sheet — all its columns plus
        ``giaj_claim_value`` (the industry total in millions of yen).
    """
    def __init__(self):
        self.session = requests.Session() # Create a persistent session for HTTP requests
        self.session.proxies.update(PROXIES) # Apply proxy configuration
        self.session.verify = CA_BUNDLE # Apply CA bundle for SSL verification
        self.timeout = DEFAULT_TIMEOUT # Set default timeout for requests

    def build_index(self):
        """
        Discover the available GIAJ PDFs, preferring a live scrape and
        falling back to the local directory on network failure.

        Only network-level errors (``requests.RequestException``) trigger the
        fallback; any other error (e.g. a parsing bug) propagates so it is not
        silently masked.

        Returns
        -------
        list[dict]
            PDF metadata list, from either the live scrape or local disk.
            See ``_scrape_index`` for the dict schema.
        """
        try:
            pdf_metadata_lst = self._scrape_index()
            return pdf_metadata_lst

        except requests.RequestException as e:
            logger.warning(f"Live scraping failed ({e}); falling back to local directory")
            pdf_metadata_lst = self._local_index()
            return pdf_metadata_lst

    def download_pdf(self, url):
        """
        Load a single GIAJ PDF and return the concatenated text of all pages.

        Handles both web URLs (fetched via the session, opened in-memory) and
        local file paths (opened from disk), so the same method serves live and
        offline modes. The returned text feeds ``_parse_event_metadata`` (via
        its title line) and ``_extract_candidate_figures``.

        Parameters
        ----------
        url : str
            Web URL or local file path to the PDF.

        Returns
        -------
        str
            The concatenated text of every page.
        """
        logger.info(f"Downloading claims PDF from {url}")

        if url.startswith("http"):
            # Fetch the PDF over HTTP and open the bytes in-memory
            response = self.session.get(url, timeout=self.timeout)
            response.raise_for_status()
            doc = pymupdf.open(stream=response.content, filetype="pdf")
        else:
            # Read a pre-downloaded PDF from local disk
            doc = pymupdf.open(url)

        # Read each page of the PDF file and extract its text (already \n-separated by pymupdf)
        # Then concatenate them across all pages into a single string with an empty delimiter
        with doc:
            pdf_text = "".join(page.get_text() for page in doc)
            return pdf_text

    def parse_pdf(self, pdf_metadata, pdf_text):
        """
        Turn one PDF's text into a single human-review row.

        Locates the event title line by its connective (``_extract_title_line``),
        parses it into an ``event_type`` + ``typhoon_num``
        (``_parse_event_metadata``), and surfaces best-effort candidate payment
        figures (``_extract_candidate_figures``). Bundled / non-typhoon events
        are retained (with a ``None`` typhoon number) and labelled via
        ``event_type`` rather than being dropped.

        Parameters
        ----------
        pdf_metadata : dict
            Index metadata for this PDF, with keys ``url``, ``link_text``,
            ``year``, ``insurance_type``.
        pdf_text : str
            The PDF's full text (from ``download_pdf``).

        Returns
        -------
        dict
            One review-sheet row: ``giaj_url`` / ``giaj_link_text`` / ``year``,
            the event fields (``event_name`` / ``event_type`` / ``typhoon_num`` /
            ``typhoon_name``), the as-reported candidate-figure summary,
            ``best_guess_figure`` + ``best_guess_unit`` (as reported,
            un-normalised), and a blank ``reviewed_figure`` for the reviewer to
            confirm.
        """
        # Extract the title line from the PDF text based on the presence of TITLE_CONNECTIVES
        title_line = self._extract_title_line(pdf_text)
        # Extract event metadata based on the corresponding PDF title line and year
        event_metadata = self._parse_event_metadata(title_line, year=pdf_metadata["year"])
        # Surface all candidate claim payment figures (as reported) + reporting unit
        figures, unit = self._extract_candidate_figures(pdf_text)

        # Compact, human-readable candidate summary (top 5 largest figures as reported)
        candidate_figures = "; ".join(f"{n:,}" for n in figures[:5])
        # The largest figure typically corresponds to the grand total claim payment across all insurance types, so offer it as a best guess
        # Normalisation to millions of yen is deferred to build_giaj_claims (needs the unit)
        best_guess_figure = figures[0] if figures else None

        # Build the review row corresponding to this PDF with all relevant metadata, candidate claim payment figures, and a blank field for the reviewer to fill in
        review_row = {
            "giaj_url": pdf_metadata["url"],
            "giaj_link_text": pdf_metadata["link_text"],
            "year": pdf_metadata["year"],
            **event_metadata,
            "candidate_figures": candidate_figures, # Top-5 largest figures (in best_guess_unit)
            "best_guess_figure": best_guess_figure, # Largest figure (in best_guess_unit)
            "best_guess_unit": unit,
            "reviewed_figure": "" # Intentionally left blank for the reviewer to confirm
        }

        return review_row

    def build_review_sheet(self, output_path="pipeline/io/giaj_review.csv"):
        """
        Download and parse all discovered PDFs into a human-review CSV.

        One row per event PDF: the event's ``event_type``/``typhoon_num``,
        as-reported candidate payment figures with the detected unit, and a
        blank ``reviewed_figure`` for the reviewer to fill. Bundled / non-typhoon
        events are retained but flagged (a coverage record), not compiled.

        Parameters
        ----------
        output_path : str
            Path to write the review CSV to.

        Returns
        -------
        pd.DataFrame
            The review sheet, sorted by year (descending), typhoon number, then
            event name (also written to ``output_path``).
        """
        # Build the index (metadata) of all available GIAJ PDFs, preferring a live scrape and falling back to a local directory on network failure
        pdf_metadata_lst = self.build_index()

        # Initialise an empty list to store the review rows corresponding to each PDF
        review_rows = []
        # Run a for loop for each PDF metadata dictionary to download and parse the corresponding PDF file
        for pdf_metadata in pdf_metadata_lst:
            pdf_text = self.download_pdf(url=pdf_metadata["url"])
            review_row = self.parse_pdf(pdf_metadata, pdf_text)
            review_rows.append(review_row)

        review_df = pd.DataFrame(review_rows)
        # Sort the DataFrame within each year by typhoon number and event name (relevant for non-typhoon events like rail/hail)
        sort_cols = ["year", "typhoon_num", "event_name"]
        review_df = review_df.sort_values(sort_cols, ascending=[False, True, True]).reset_index(drop=True)

        # Normalise typhoon_num to a decimal-free nullable integer so it exports as, for example "202410" and not "202410.0"
        # Allows consistent joins across the GIROJ/GIAJ claims files
        review_df["typhoon_num"] = pd.to_numeric(review_df["typhoon_num"], errors="coerce").astype("Int64")

        # utf-8-sig so the Japanese titles render correctly when opened in Excel
        review_df.to_csv(output_path, index=False, encoding="utf-8-sig")
        logger.info(f"Exported GIAJ claims review sheet to {output_path}")

        return review_df

    def build_giaj_claims(self,
                          review_path="pipeline/io/giaj_review.csv",
                          output_path="pipeline/io/giaj_claims.csv"):
        """
        Export the validated single-typhoon subset of the review sheet.

        Reads the reviewer-filled review sheet and keeps only single-typhoon rows
        (``event_type == "typhoon"`` with a ``typhoon_num``) that have a confirmed
        as-reported ``reviewed_figure``. That figure is normalised to millions of
        yen in a new ``giaj_claim_value`` column (as-reported figure ×
        ``best_guess_unit`` multiplier) — the per-typhoon industry total consumed
        by ``ClaimsLoader``'s GIROJ→GIAJ scaling.

        Parameters
        ----------
        review_path : str
            Path to the reviewer-filled review CSV.
        output_path : str
            Path to write the compiled GIAJ claims CSV to.

        Returns
        -------
        pd.DataFrame
            The typhoon-only rows of the review sheet, carrying all review columns
            plus ``giaj_claim_value`` (millions of yen); also written to
            ``output_path``. Downstream scaling uses ``typhoon_num`` +
            ``giaj_claim_value``.
        """
        # Note that this DataFrame should already have been validated by a human reviewer, with the reviewed_figure column populated
        # The claim payment figures are still in the original reporting unit
        review_df = pd.read_csv(review_path)

        # Keep only clean single-typhoon events with a valid typhoon number (JMA) and a confirmed as-reported claims payment figure
        # Bundled / non-typhoon events are dropped
        giaj_df = review_df[
            (review_df["event_type"] == "typhoon")
            & review_df["typhoon_num"].notna()
            & review_df["reviewed_figure"].notna()
        ].copy()

        # Remove commas from the reviewed_figure column and convert it to numeric, coercing errors to NaN
        # Normalise the reviewer's raw figure to millions of yen using the report's
        # unit (comma-tolerant on the human-entered value)
        raw_value = pd.to_numeric(
            giaj_df["reviewed_figure"].astype(str).str.replace(",", ""), errors="coerce"
        )
        # Convert each event's grand total claim payment from the as-reported unit to millions of yen
        giaj_df["giaj_claim_value"] = raw_value * giaj_df["best_guess_unit"].map(UNIT_TO_MN)

        # Normalise typhoon_num to a decimal-free nullable integer so it exports as, for example "202410" and not "202410.0"
        # Allows consistent joins across the GIROJ/GIAJ claims files
        giaj_df["typhoon_num"] = pd.to_numeric(giaj_df["typhoon_num"], errors="coerce").astype("Int64")

        # utf-8-sig so the Japanese titles render correctly when opened in Excel
        giaj_df.to_csv(output_path, index=False, encoding="utf-8-sig")
        logger.info(f"Exported GIAJ claims file to {output_path}")

        logger.info(f"Number of single-typhoon events (GIAJ) - {len(giaj_df)}")

        return giaj_df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _scrape_index(self):
        """
        Discover GIAJ weather-disaster event PDFs by scraping the live page.

        Parses the weather disaster HTML and extracts every per-event payment
        PDF link with its visible title. Used as the primary discovery strategy
        by ``build_index()``.

        Returns
        -------
        list[dict]
            One dict per PDF, each with keys: ``url``, ``link_text`` (the event
            title), ``year`` (from the enclosing ``YYYY年度`` heading), and
            ``insurance_type`` ("all").
        """
        logger.info(f"Scraping GIAJ weather disaster page at {WEATHER_URL}")

        # Fetch the weather disaster page and parse it with BeautifulSoup
        response = self.session.get(WEATHER_URL, timeout=self.timeout)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, "html.parser")

        # Initialise an empty list to store the discovered PDF links and their titles
        pdf_metadata_lst = []
        # Run a for loop for each <a> tag (link) in the parsed HTML tree that has an href attribute
        for link in soup.find_all("a", href=True):
            # Extract the href attribute of the link
            href = link["href"]
            # Skip any link that is not an insurance claim payment PDF, such as navigation, footer etc.
            if PDF_MARKER not in href or not href.endswith(".pdf"):
                continue

            # Construct the full URL for the PDF file, handling relative paths
            url = BASE_URL + href if href.startswith("/") else href
            # Extract the visible clickable text of the link and strip whitespace
            link_text = link.get_text(strip=True)
            # Extract the year from the link's preceding "YYYY年度" <h2> heading
            year = self._extract_year_from_heading(link=link)

            # Create a dictionary with the PDF file's metadata
            pdf_metadata = {
                "url": url,
                "link_text": link_text,
                "year": year,
                "insurance_type": 'all' # GIAJ PDFs include fire, auto and new insurance claims
            }
            pdf_metadata_lst.append(pdf_metadata)
        logger.info(f"Discovered {len(pdf_metadata_lst)} GIAJ PDFs via scraping")

        return pdf_metadata_lst

    def _local_index(self, dir="pipeline/io/giaj_input_files"):
        """
        Discover GIAJ PDFs from a local directory as an offline fallback.

        Used by ``build_index()`` when the live scrape fails (e.g. proxy/SSL
        issues). There is no anchor offline, so ``link_text`` is None; the year
        is read from each PDF's own bracketed snapshot date instead of the page
        heading.

        Parameters
        ----------
        dir : str
            Directory containing pre-downloaded GIAJ PDF files.

        Returns
        -------
        list[dict]
            One dict per PDF, each with keys: ``url`` (local path),
            ``link_text`` (None — no anchor offline), ``year`` (from the
            PDF's snapshot date, or None if absent), and ``insurance_type``
            ("all").
        """
        logger.info(f"Discovering GIAJ PDFs from local directory in {dir}")

        # Initialise an empty list to store the local PDF files and their metadata
        pdf_metadata_lst = []
        # Run a for loop for each PDF file path in the local directory
        for path in sorted(Path(dir).glob("*.pdf")):
            # Store the full PDF file path
            url = str(path)
            # Extract the year based on the PDF file's own bracketed snapshot date
            year = self._extract_year_from_pdf(pdf_path=url)
            # Create a dictionary with the PDF file's metadata
            pdf_metadata = {
                "url": url,
                "link_text": None,
                "year": year,
                "insurance_type": 'all' # GIAJ PDFs include fire, auto and new insurance claims
            }
            pdf_metadata_lst.append(pdf_metadata)
        logger.info(f"Discovered {len(pdf_metadata_lst)} GIAJ PDFs in {dir}")

        return pdf_metadata_lst

    def _extract_year_from_heading(self, link):
        """
        Year of the ``YYYY年度`` <h2> heading a PDF link sits under.

        The weather page groups event links under H2 headings like
        "2025年度（2026年3月末時点）". Walking back to the nearest one gives the
        authoritative year — unlike the URL's filename prefix, which can be off
        by one. The pattern anchors on ``年度`` (so it takes 2025, not the
        snapshot-date 2026), and the page's only non-year H2 (its title) simply
        does not match.

        Parameters
        ----------
        link : bs4.element.Tag
            The <a> tag for a PDF link.

        Returns
        -------
        int or None
            The year, or None if the nearest H2 is not a year heading.
        """
        # Walk back the HTML tree to the nearest <h2> heading tag
        heading = link.find_previous("h2")
        # Extract the text and normalise full-width characters to ASCII
        heading_text = unicodedata.normalize("NFKC", heading.get_text())
        # Search the heading text for a regex pattern that matches "YYYY年度"
        # The 4-digit year is captured in a group for extraction by wrapping it in ()
        year_match = re.search(r"(\d{4})年度", heading_text)
        # If the pattern is found, convert the captured group to an integer; otherwise, return None
        year = int(year_match.group(1)) if year_match else None

        return year

    def _extract_year_from_pdf(self, pdf_path):
        """
        Year of a GIAJ PDF, read from its "as-of" snapshot date.

        Each report states its snapshot as a ``YYYY年M月...現在/時点`` date, e.g.
        "【2026年3月31日現在】", "[2025年3月末現在]" or "〔2013年3月31日時点〕". That
        date is the END of the fiscal year, so the year is the snapshot year
        minus one (2025年3月末 -> 2024) — the same value the ``YYYY年度`` heading
        gives online. Used offline, where the page heading is unavailable.

        Parameters
        ----------
        pdf_path : str
            Local path to the PDF.

        Returns
        -------
        int or None
            The year, or None if no snapshot date is found.
        """
        # Read each page of the PDF file and extract its text (already \n-separated by pymupdf)
        # Then concatenate them across all pages into a single string with an empty delimiter
        with pymupdf.open(pdf_path) as doc:
            pdf_text = "".join(page.get_text() for page in doc)
        # Normalise full-width characters to ASCII
        pdf_text = unicodedata.normalize("NFKC", pdf_text)

        # Search the PDF text for a regex pattern that matches "YYYY年M月...現在/時点", which indicates the snapshot date for the insurance claim payments
        # [\d日末]* matches any block made up of none, or at least one of the following characters: digits/日/末
        # The 4-digit year is captured in a group for extraction by wrapping it in ()
        year_match = re.search(r"(\d{4})年\d{1,2}月[\d日末]*(?:現在|時点)", pdf_text)
        # If the pattern is found, convert the captured group to an integer then minus 1; otherwise, return None
        year = int(year_match.group(1)) - 1 if year_match else None

        return year

    def _extract_title_line(self, pdf_text):
        """
        Recover the event-title line from PDF text.

        ``pymupdf`` returns text in storage order, not visual order, so the title
        cannot be taken by position (the snapshot box often comes first). Instead
        it is identified by content: across GIAJ reports the title links the event
        to its damage/payment via a connective in ``TITLE_CONNECTIVES`` (による /
        に係る / にかかる / に関する — e.g. "…台風26号にかかる被害", "…大雨に関する
        保険金支払状況…", "…台風第10号による支払保険金…"). The snapshot date and
        numeric table rows do not use these connectives, so the first line
        containing one is the title. This is robust to titles that carry an
        era-year, a Western year, or no year at all.

        Parameters
        ----------
        pdf_text : str
            The PDF's full text (from ``download_pdf``).

        Returns
        -------
        str
            The event-title line (stripped), or "" if none is found.
        """
        # Initialise an empty string to store the title line corresponding to the event in the PDF text
        title_line = ""
        # Run a for loop for each line in the PDF text (one big string), split by newlines
        for line in pdf_text.splitlines():
            line = line.strip()  # Trim surrounding whitespace
            # Check if the current line contains any of the substring in TITLE_CONNECTIVES
            # Based on manual inspection, the title line typically contains one of the TITLE_CONNECTIVES,
            # while the snapshot date and table rows do not
            if any(connective in line for connective in TITLE_CONNECTIVES):
                title_line = line
                break # Stop the loop once the first matching line is found
        # Otherwise, if no line contains any of the TITLE_CONNECTIVES, title_line remains an empty string

        return title_line

    def _parse_event_metadata(self, title_line, year):
        """
        Extract event metadata from a GIAJ title line.

        Mirrors ``GirojScraper._parse_event_metadata``'s schema. Classifies the
        event into an ``event_type`` and, for a clean single typhoon, builds the
        ``{year}{NN}`` number from the year supplied by the caller (the year is
        discovered upstream in the index — the ``YYYY年度`` heading online, the
        PDF snapshot date offline — NOT here).

        ``event_type`` is one of: ``"bundled"`` (the report combines ≥2 events —
        ≥2 typhoon numbers or an explicit 及び), ``"typhoon"``, ``"rain"``
        (豪雨/大雨/前線), ``"hail"`` (雹), or ``"other"``. ``bundled`` is checked
        first because such a title also contains 台風.

        Parameters
        ----------
        title_line : str
            The event-title line (from ``_extract_title_line``; may be "").
        year : int or None
            Year from the index, used to build the typhoon number.

        Returns
        -------
        dict
            Keys: ``event_name`` (the normalised title), ``event_type``,
            ``typhoon_num`` (``{year}{NN}`` or None), ``typhoon_name``
            (international name, or None — usually absent in GIAJ titles).
        """
        # Normalise full-width characters to ASCII (e.g. digits ５->5)
        title_line = unicodedata.normalize("NFKC", title_line)
        event_name = title_line

        # Search the event name for a regex pattern that matches "台風第XX号" or "台風XX号"
        # Note that all matches are returned, and not just the first match like in re.search() since a bundled event may contain multiple typhoon numbers
        # The number between 台風第/台風 and 号 is captured in a group for extraction by wrapping it in ()
        # For each match, the captured group (typhoon number) is stored in a list
        typhoon_num_lst = re.findall(r"台風第?(\d+)号", event_name)

        # Classify event type based on keywords within the event name
        # Check for bundled events first which possibly contain the keyword "及び" or multiple typhoon numbers
        if "及び" in event_name or len(typhoon_num_lst) > 1:
            event_type = "bundled"
        elif "台風" in event_name:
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
        # If the event is a clean single typhoon, extract the typhoon number and pad to 2 digits to match the JMA convention
        if event_type == "typhoon" and typhoon_num_lst and year is not None:
            typhoon_num = f"{year}{typhoon_num_lst[0].zfill(2)}"
            # typhoon_name is intentionally left as None because GIAJ PDF titles rarely carry the typhoon's international name

        # Create a dictionary with the event's metadata
        event_metadata = {
            "event_name": event_name,
            "event_type": event_type,
            "typhoon_num": typhoon_num,
            "typhoon_name": typhoon_name
        }

        return event_metadata

    def _extract_candidate_figures(self, pdf_text):
        """
        Surface candidate payment figures (as reported) and the report's monetary unit.

        GIAJ reports are tables: the unit is declared once in a column header
        (e.g. ``(千円)``) and every value is a bare comma-number, so numbers and
        units are never adjacent. This detects the unit from the header and
        returns the as-reported figures (largest first) — the largest is the
        ``合計`` grand total. Figures are NOT normalised here; the caller keeps
        them as reported and ``build_giaj_claims`` converts to millions of yen
        using the unit.

        Parameters
        ----------
        pdf_text : str
            The PDF's full text (from ``download_pdf``).

        Returns
        -------
        tuple[list[int], str or None]
            ``(figures, unit)`` — as-reported integer figures sorted descending,
            and the detected unit (e.g. ``"千円"``, or None if no header unit is found /
            the PDF has no extractable text).
        """
        # Normalise full-width characters to ASCII
        pdf_text = unicodedata.normalize("NFKC", pdf_text)

        # Search the PDF text for a regex pattern that matches integers in two forms - thousands-separated integers (eg. 1,234,567) or plain digit runs (e.g. 1234567)
        # Note that all matches are returned, and not just the first match like in re.search()
        # For each match, the entire matched string is stored in a list since we did not use any capturing groups in the regex pattern
        # The matched strings are then converted to integers by removing any commas and casting to int, and sorted in descending order
        figures = sorted(
            (int(n.replace(",", "")) for n in re.findall(r"\d{1,3}(?:,\d{3})+|\d+", pdf_text)),
            reverse=True
        )
        # The largest figure typically corresponds to the grand total claim payment across all insurance types

        # Search the PDF text for a regex pattern that matches "(X円)", where X is one of the Japanese monetary units
        # The text between the brackets is captured in a group for extraction by wrapping it in ()
        unit_match = re.search(r"[（(](億円|百万円|万円|千円|円)[)）]", pdf_text)
        # If the pattern is found, extract the unit from the captured group; otherwise, return None
        unit = unit_match.group(1) if unit_match else None

        return figures, unit
