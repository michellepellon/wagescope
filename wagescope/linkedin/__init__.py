# Copyright (c) 2025 Michelle Pellon. All rights reserved.

"""wagescope.linkedin.

This module contains the LinkedIn scraper implementation. It provides functionality
for scraping job listings from LinkedIn with support for filtering, pagination,
and job detail extraction.
"""

from __future__ import annotations

import logging
import math
import time
from datetime import datetime
from typing import Any, ClassVar
from urllib.parse import unquote, urlparse, urlunparse

import regex as re
from bs4 import BeautifulSoup
from bs4.element import Tag

from wagescope.exception import LinkedInException, SignupWallException
from wagescope.linkedin.constant import headers
from wagescope.linkedin.util import job_type_code, parse_company_industry, parse_job_level, parse_job_type
from wagescope.model import (
    Compensation,
    DescriptionFormat,
    JobPost,
    JobResponse,
    Location,
    Scraper,
    ScraperInput,
    Site,
)
from wagescope.normalization import is_my_company, normalize_company_name, normalize_job_title
from wagescope.util import (
    create_session,
    currency_parser,
    extract_emails_from_text,
    is_remote_job,
    markdown_converter,
    remove_attributes,
)

logger = logging.getLogger(__name__)


class LinkedIn(Scraper):
    """LinkedIn job scraper implementation.

    Provides functionality for scraping job listings from LinkedIn with support
    for filtering, pagination, job detail extraction, and company matching.

    Attributes:
        base_url: Base URL for LinkedIn job searches
        delay: Delay between paginated requests in seconds
        jobs_per_page: Number of jobs per search results page (25)

    Note:
        This scraper uses pre-compiled regex patterns for optimal performance
        when extracting salary information from job descriptions.
    """

    base_url = "https://www.linkedin.com"
    delay = 3
    jobs_per_page = 25

    # Pre-compiled regex patterns for salary extraction (compiled once, reused many times)
    _HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
    _401K_PATTERN = re.compile(r"401\s*\(?k\)?", re.IGNORECASE)

    # Salary range patterns (ordered by specificity - most specific first)
    _SALARY_RANGE_PATTERNS: ClassVar[list[re.Pattern[str]]] = [
        # $65.00 - $70.00 per hour or $65,000 - $70,000 per year
        re.compile(
            r"\$?([\d,]+(?:\.\d{2})?)\s*[-–]\s*\$?([\d,]+(?:\.\d{2})?)\s*(?:per|/)\s*(hour|hr|year|yr|annually)",  # noqa: RUF001  # en dash intentionally matched in salary ranges
            re.IGNORECASE,
        ),
        # Pay: $X - $Y or Salary: $X to $Y
        re.compile(
            r"(?:Pay|Salary|Compensation|Base pay range)[:\s]+\$?([\d,]+(?:\.\d{2})?)\s*(?:[-–]"  # noqa: RUF001  # en dash intentionally matched in salary ranges
            r"|to)\s*\$?([\d,]+(?:\.\d{2})?)",
            re.IGNORECASE,
        ),
        # $65-$70 (with explicit $/hour or per year nearby)
        re.compile(
            r"\$?([\d,]+(?:\.\d{2})?)\s*[-–]\s*\$?([\d,]+(?:\.\d{2})?)\s*(?=/|\s*(?:hour|hr|year|yr|annually))",  # noqa: RUF001  # en dash intentionally matched in salary ranges
            re.IGNORECASE,
        ),
    ]

    # Single salary amount patterns
    _SALARY_SINGLE_PATTERNS: ClassVar[list[re.Pattern[str]]] = [
        # "Up to $120,000 per year"
        re.compile(
            r"(?:up to|salary of|compensation of)\s*\$?([\d,]+(?:\.\d{2})?)\s*(?:per|/)\s*(hour|hr|year|yr|annually)",
            re.IGNORECASE,
        ),
        # "$120,000 per year" or "$50/hour"
        re.compile(r"\$?([\d,]+(?:\.\d{2})?)\s*(?:per|/)\s*(hour|hr|year|yr|annually)", re.IGNORECASE),
    ]

    def __init__(self, ca_cert: str | None = None):
        """Initialize LinkedIn scraper with optional certificate settings.

        Args:
            ca_cert: Optional path to custom CA certificate bundle for SSL verification

        Note:
            Creates a session with retry logic and cookie clearing between
            requests.
        """
        super().__init__(Site.LINKEDIN, ca_cert=ca_cert)
        self.session = create_session(
            ca_cert=ca_cert,
            is_tls=False,
            has_retry=True,
            delay=5,
            clear_cookies=True,
        )
        self.session.headers.update(headers)
        self.scraper_input: ScraperInput | None = None
        self.job_url_direct_regex = re.compile(r'(?<=\?url=)[^"]+')

    def scrape(self, scraper_input: ScraperInput) -> JobResponse:
        """Scrape LinkedIn for jobs matching the provided criteria.

        This method implements a two-pass strategy:
        1. First pass: Extract basic job information from search results
        2. Second pass: Batch fetch full descriptions if requested

        Args:
            scraper_input: Search criteria including location, keywords, filters,
                job type, remote preferences, and result limits

        Returns:
            JobResponse object containing list of JobPost objects matching criteria

        Note:
            Implements pagination with delays between requests. Tracks seen job IDs
            to avoid duplicates. Company matching is applied when company names are
            provided via scraper_input.
        """
        self.scraper_input = scraper_input
        job_list: list[JobPost] = []
        seen_ids = set()
        start = scraper_input.offset // 10 * 10 if scraper_input.offset else 0
        request_count = 0
        seconds_old = scraper_input.hours_old * 3600 if scraper_input.hours_old else None

        # Normalize company names for matching
        normalized_my_companies = set()
        if scraper_input.my_company_names:
            normalized_my_companies = {normalize_company_name(name) for name in scraper_input.my_company_names}

        def should_continue_search() -> bool:
            return len(job_list) < scraper_input.results_wanted and start < 1000

        while should_continue_search():
            request_count += 1
            logger.info(f"search page: {request_count} / {math.ceil(scraper_input.results_wanted / 10)}")

            # Build search parameters and fetch page
            params = self._build_search_params(start, seconds_old)
            soup = self._fetch_search_page(params)

            # Early return if fetch failed
            if soup is None:
                return JobResponse(jobs=job_list)

            # Extract job cards
            job_cards = soup.find_all("div", class_="base-search-card")
            if not job_cards:
                return JobResponse(jobs=job_list)

            # First pass: create basic job posts from cards (no descriptions yet)
            page_jobs: list[JobPost] = []
            for job_card in job_cards:
                # Extract job ID (skip if not found)
                job_id = self._extract_job_id(job_card)
                if not job_id:
                    continue

                # Skip duplicates
                if job_id in seen_ids:
                    continue
                seen_ids.add(job_id)

                # Process job card
                try:
                    job_post = self._process_job(job_card, job_id, fetch_desc=False)
                    if not job_post:
                        continue

                    # Add company matching and title normalization data
                    self._enrich_job(job_post, normalized_my_companies)

                    page_jobs.append(job_post)

                    # Check if we should stop processing
                    if not should_continue_search():
                        break

                except Exception as e:
                    raise LinkedInException(str(e)) from e

            # Second pass: batch fetch descriptions if requested
            if scraper_input.linkedin_fetch_description and page_jobs:
                logger.debug(f"Batch fetching descriptions for {len(page_jobs)} jobs")
                self._batch_fetch_descriptions(page_jobs)

            # Add page jobs to the main list
            job_list.extend(page_jobs)

            if should_continue_search():
                # Brief delay between paginated requests
                time.sleep(self.delay)
                start += len(job_list)

        job_list = job_list[: scraper_input.results_wanted]
        return JobResponse(jobs=job_list)

    def _build_search_params(self, start: int, seconds_old: int | None) -> dict[str, Any]:
        """Build search parameters for LinkedIn API request.

        Constructs query parameters based on scraper_input settings including
        keywords, location, distance, remote work filter, job type, easy apply
        filter, company IDs, and time posted filter.

        Args:
            start: Pagination offset for search results (typically multiples of 10)
            seconds_old: Filter for jobs posted within last N seconds, if provided

        Returns:
            Dictionary of query parameters with None values filtered out

        Note:
            Uses job_type_code() utility to convert JobType enum to LinkedIn's
            internal filter codes.
        """
        params = {
            "keywords": self.scraper_input.search_term if self.scraper_input else None,
            "location": self.scraper_input.location if self.scraper_input else None,
            "distance": self.scraper_input.distance if self.scraper_input else None,
            "f_WT": 2 if self.scraper_input and self.scraper_input.is_remote else None,
            "f_JT": (
                job_type_code(self.scraper_input.job_type)
                if self.scraper_input and self.scraper_input.job_type
                else None
            ),
            "pageNum": 0,
            "start": start,
            "f_C": (
                ",".join(map(str, self.scraper_input.linkedin_company_ids))
                if self.scraper_input and self.scraper_input.linkedin_company_ids
                else None
            ),
        }
        if seconds_old is not None:
            params["f_TPR"] = f"r{seconds_old}"

        # Filter out None values
        return {k: v for k, v in params.items() if v is not None}

    def _fetch_search_page(self, params: dict[str, Any]) -> BeautifulSoup | None:
        """Fetch and parse a LinkedIn search results page.

        Makes GET request to LinkedIn's guest job search API and parses the
        response HTML into a BeautifulSoup object for further processing.

        Args:
            params: Query parameters for the search request

        Returns:
            BeautifulSoup object containing parsed HTML if successful, None otherwise

        Note:
            Handles common error cases including 429 (rate limiting).
            Logs specific error messages for debugging. Uses 10-second timeout for requests.
        """
        try:
            response = self.session.get(
                f"{self.base_url}/jobs-guest/jobs/api/seeMoreJobPostings/search?",
                params=params,
                timeout=10,
            )
            if response.status_code not in range(200, 400):
                if response.status_code == 429:
                    logger.error("429 Response - Blocked by LinkedIn for too many requests")
                else:
                    logger.error(f"LinkedIn response status code {response.status_code} - {response.text}")
                return None

            return BeautifulSoup(response.text, "html.parser")

        except Exception as e:
            logger.error(f"LinkedIn: {e!s}")
            return None

    def _extract_job_id(self, job_card: Tag) -> str | None:
        """Extract job ID from a job card element.

        Locates the job ID by parsing the href attribute of the full-link anchor
        element within the job card. The job ID is the last segment of the URL
        after splitting by hyphens.

        Args:
            job_card: BeautifulSoup Tag containing job card HTML

        Returns:
            Job ID string if found, None otherwise

        Note:
            Returns None if job_card is not a Tag, if no link is found, or if
            the link lacks a proper href attribute.
        """
        if not isinstance(job_card, Tag):
            return None

        href_tag = job_card.find("a", class_="base-card__full-link")
        if not href_tag or not hasattr(href_tag, "attrs") or "href" not in href_tag.attrs:
            return None

        href_value = href_tag.attrs["href"]
        if not isinstance(href_value, str):
            return None

        href = href_value.split("?")[0]
        return href.split("-")[-1]

    def _enrich_job(self, job_post: JobPost, normalized_my_companies: set[str]) -> None:
        """Add company matching and title normalization data to a job post.

        Normalizes company names and checks if the company matches
        user-specified companies of interest, then normalizes the job title
        to a canonical form.

        Args:
            job_post: JobPost object to enrich in-place
            normalized_my_companies: Set of normalized company names to match against

        Note:
            Modifies job_post in-place. Company normalization removes common
            suffixes like Inc., LLC, etc.
        """
        # Add company matching
        if job_post.company_name:
            job_post.company_normalized = normalize_company_name(job_post.company_name)
            job_post.is_my_company = is_my_company(job_post.company_name, normalized_my_companies)

        # Add job title normalization
        if job_post.title:
            job_post.title_normalized, job_post.title_confidence = normalize_job_title(job_post.title)

    def _process_job(self, job_card: Tag, job_id: str, fetch_desc: bool) -> JobPost | None:
        """Process a job card and extract job information.

        Parses job card HTML to extract title, company, location, salary,
        date posted, and other metadata. Optionally fetches full job details
        including description if requested.

        Args:
            job_card: BeautifulSoup Tag containing job card HTML
            job_id: LinkedIn job ID for the job posting
            fetch_desc: If True, fetches full job details including description

        Returns:
            JobPost object containing extracted job information, or None if
            processing fails

        Note:
            Parses salary information from card if available. Falls back to
            extracting compensation from full description if card lacks salary
            data. Uses utility functions to parse company URL, location, and
            remote status indicators.
        """
        salary_tag = job_card.find("span", class_="job-search-card__salary-info")

        compensation = description = None
        if salary_tag:
            salary_text = salary_tag.get_text(separator=" ").strip()
            salary_values = [currency_parser(value) for value in salary_text.split("-")]
            salary_min = salary_values[0]
            salary_max = salary_values[1]
            currency = salary_text[0] if salary_text[0] != "$" else "USD"

            compensation = Compensation(
                min_amount=int(salary_min),
                max_amount=int(salary_max),
                currency=currency,
            )

        title_tag = job_card.find("span", class_="sr-only")
        title = title_tag.get_text(strip=True) if title_tag else "N/A"

        company_tag = job_card.find("h4", class_="base-search-card__subtitle")
        company_a_tag = company_tag.find("a") if company_tag else None
        company_href = (
            company_a_tag.get("href") if isinstance(company_a_tag, Tag) and company_a_tag.has_attr("href") else None
        )
        company_url = urlunparse(urlparse(company_href)._replace(query="")) if isinstance(company_href, str) else ""
        company = company_a_tag.get_text(strip=True) if company_a_tag else "N/A"

        metadata_card = job_card.find("div", class_="base-search-card__metadata")
        metadata_card_tag: Tag | None = metadata_card if isinstance(metadata_card, Tag) else None
        location = self._get_location(metadata_card_tag)

        datetime_tag = metadata_card_tag.find("time", class_="job-search-card__listdate") if metadata_card_tag else None
        date_posted = None
        if (
            datetime_tag
            and hasattr(datetime_tag, "get")
            and hasattr(datetime_tag, "attrs")
            and "datetime" in datetime_tag.attrs
        ):
            datetime_str = str(datetime_tag.get("datetime", ""))
            try:
                date_posted = datetime.strptime(datetime_str, "%Y-%m-%d")
            except ValueError:
                date_posted = None
        job_details: dict[str, Any] = {}
        if fetch_desc:
            job_details = self._get_job_details(job_id)
            description = job_details.get("description")
            # Use extracted compensation if no salary tag was found
            if not compensation and job_details.get("extracted_compensation"):
                compensation = job_details.get("extracted_compensation")
        location_str = location.display_location() if location else ""
        is_remote = is_remote_job(title, description or "", location_str)

        return JobPost(
            id=f"li-{job_id}",
            title=title,
            company_name=company,
            company_url=company_url,
            location=location,
            is_remote=is_remote,
            date_posted=date_posted,
            job_url=f"{self.base_url}/jobs/view/{job_id}",
            compensation=compensation,
            job_type=job_details.get("job_type"),
            job_level=job_details.get("job_level", "").lower(),
            company_industry=job_details.get("company_industry"),
            description=job_details.get("description"),
            job_url_direct=job_details.get("job_url_direct"),
            emails=extract_emails_from_text(description or ""),
            company_logo=job_details.get("company_logo"),
            job_function=job_details.get("job_function"),
        )

    def _get_job_details(self, job_id: str) -> dict[str, Any]:
        """Retrieve job description and additional details from job page.

        Makes GET request to the individual job posting page to extract full
        description, job level, company industry, job type, direct application
        URL, company logo, job function, and salary information extracted from
        the description text.

        Args:
            job_id: LinkedIn job ID for the specific posting

        Returns:
            Dictionary containing job details with keys: description, job_level,
            company_industry, job_type, job_url_direct, company_logo, job_function,
            and extracted_compensation. Returns empty dict if fetch fails or hits
            signup wall.

        Note:
            Uses 5-second timeout for requests. Returns empty dict on failure rather
            than raising exception to allow graceful degradation. Converts HTML
            description to markdown if requested via scraper_input settings.
        """
        try:
            response = self.session.get(f"{self.base_url}/jobs/view/{job_id}", timeout=5)
            response.raise_for_status()

            # Early detection: Check for signup wall redirect before parsing
            if "linkedin.com/signup" in response.url or "authwall" in response.url:
                logger.warning(f"Hit signup wall for job {job_id}, URL: {response.url}")
                raise SignupWallException(redirect_url=response.url)

        except SignupWallException:
            # Re-raise signup wall exceptions
            raise
        except Exception as e:
            logger.debug(f"Failed to fetch job details for {job_id}: {e}")
            return {}

        soup = BeautifulSoup(response.text, "html.parser")
        div_content = soup.find("div", class_=lambda x: x and "show-more-less-html__markup" in x)
        description = None
        if div_content is not None:
            div_content = remove_attributes(div_content)
            description = div_content.prettify(formatter="html")
            if self.scraper_input and self.scraper_input.description_format == DescriptionFormat.MARKDOWN:
                description = markdown_converter(description)

        h3_tag = soup.find("h3", text=lambda text: text and "Job function" in text.strip())

        job_function = None
        if h3_tag:
            job_function_span = h3_tag.find_next("span", class_="description__job-criteria-text")
            if job_function_span:
                job_function = job_function_span.text.strip()

        logo_image = soup.find("img", {"class": "artdeco-entity-image"})
        company_logo = logo_image.get("data-delayed-url") if logo_image and hasattr(logo_image, "get") else None
        # Try to extract salary from description if available
        extracted_compensation = None
        if description:
            extracted_compensation = self._extract_salary_from_description(description)

        return {
            "description": description,
            "job_level": parse_job_level(soup),
            "company_industry": parse_company_industry(soup),
            "job_type": parse_job_type(soup),
            "job_url_direct": self._parse_job_url_direct(soup),
            "company_logo": company_logo,
            "job_function": job_function,
            "extracted_compensation": extracted_compensation,
        }

    def _extract_salary_from_description(self, description: str) -> Compensation | None:
        """Extract salary information from job description text.

        Uses pre-compiled regex patterns for optimal performance when parsing
        common salary formats. Handles both hourly and annual rates, converting
        hourly to annual using standard 2080 hours/year.

        Looks for common salary patterns like:
        - $X - $Y per hour/year
        - Pay: $X to $Y
        - Salary: $X-$Y
        - Base pay range: $X-$Y
        - Up to $X per year

        Args:
            description: Job description text (HTML or plain text)

        Returns:
            Compensation object with min_amount, max_amount, and currency (USD)
            if salary information found, None otherwise

        Note:
            Filters 401k mentions to avoid false matches. Applies sanity checks
            to ensure extracted amounts are reasonable (between $20k-$500k annual).
            For single salary amounts, uses 90% of value as min_amount. Skips
            processing entirely if no dollar signs or salary keywords found.
        """
        # Early bailout: Skip if no dollar signs or salary keywords (fast check)
        if "$" not in description and "salary" not in description.lower() and "compensation" not in description.lower():
            return None

        # Remove HTML tags if present (using pre-compiled pattern)
        text = self._HTML_TAG_PATTERN.sub(" ", description)

        # Remove 401k mentions to avoid false matches (using pre-compiled pattern)
        text = self._401K_PATTERN.sub("", text)

        # Look for salary ranges first (more specific patterns)
        for pattern in self._SALARY_RANGE_PATTERNS:
            matches = pattern.search(text)
            if matches:
                try:
                    # Extract the numbers
                    min_str = matches.group(1).replace(",", "")
                    max_str = matches.group(2).replace(",", "")

                    min_amount = float(min_str)
                    max_amount = float(max_str)

                    # Check if it's hourly and convert to annual (assuming 2080 hours/year)
                    if len(matches.groups()) > 2 and matches.group(3):
                        period = matches.group(3)
                        if period.lower() in ["hour", "hr", "hourly"]:
                            min_amount = min_amount * 2080
                            max_amount = max_amount * 2080

                    # Only return if values seem reasonable
                    if min_amount > 10 and max_amount > 10:  # Basic sanity check
                        # If values are under 200, likely hourly - convert to annual
                        if max_amount < 200:
                            min_amount = min_amount * 2080
                            max_amount = max_amount * 2080

                        # Final reasonableness check for annual salary
                        if 20000 <= max_amount <= 500000:
                            return Compensation(min_amount=int(min_amount), max_amount=int(max_amount), currency="USD")
                except (ValueError, IndexError):
                    continue

        # Look for single salary amounts (less specific)
        for pattern in self._SALARY_SINGLE_PATTERNS:
            matches = pattern.search(text)
            if matches:
                try:
                    amount_str = matches.group(1).replace(",", "")
                    amount = float(amount_str)

                    # Check if it's hourly and convert to annual
                    if len(matches.groups()) > 1 and matches.group(2):
                        period = matches.group(2)
                        if period.lower() in ["hour", "hr", "hourly"]:
                            amount = amount * 2080

                    # If value is under 200, likely hourly - convert to annual
                    elif amount < 200:
                        amount = amount * 2080

                    # Final reasonableness check
                    if 20000 <= amount <= 500000:
                        # For single amounts, use same value for min and max
                        return Compensation(
                            min_amount=int(amount * 0.9),  # Use 90% as min
                            max_amount=int(amount),
                            currency="USD",
                        )
                except (ValueError, IndexError):
                    continue

        return None

    def _get_location(self, metadata_card: Tag | None) -> Location:
        """Extract location data from the job metadata card.

        Parses location string from metadata card and constructs Location object
        with city, state, and country components based on comma-separated format.

        Args:
            metadata_card: BeautifulSoup Tag containing job metadata, or None

        Returns:
            Location object with parsed city, state, and country. Returns an
            empty Location if metadata_card is None or location not found.

        Note:
            Handles two formats: "City, State" (2 parts) and "City, State, Country"
            (3 parts).
        """
        location = Location()
        if metadata_card is not None:
            location_tag = metadata_card.find("span", class_="job-search-card__location")
            location_string = location_tag.text.strip() if location_tag else "N/A"
            parts = location_string.split(", ")
            if len(parts) == 2:
                city, state = parts
                location = Location(city=city, state=state)
            elif len(parts) == 3:
                city, state, country = parts
                location = Location(city=city, state=state, country=country)
        return location

    def _parse_job_url_direct(self, soup: BeautifulSoup) -> str | None:
        """Extract the direct application URL from job page.

        Searches for the direct application URL encoded in the job page HTML,
        typically found in a code element with id "applyUrl". The URL is
        URL-encoded and needs to be decoded.

        Args:
            soup: BeautifulSoup object of the job page HTML

        Returns:
            Direct application URL as string if found and decoded successfully,
            None otherwise

        Note:
            Uses pre-compiled regex pattern to extract URL from encoded content.
            The URL is typically embedded in JavaScript code on the page.
        """
        job_url_direct = None
        job_url_direct_content = soup.find("code", id="applyUrl")
        if job_url_direct_content and hasattr(job_url_direct_content, "decode_contents"):
            job_url_direct_match = self.job_url_direct_regex.search(job_url_direct_content.decode_contents().strip())
            if job_url_direct_match:
                job_url_direct = unquote(job_url_direct_match.group())

        return job_url_direct

    def _batch_fetch_descriptions(self, jobs: list[JobPost]) -> None:
        """Fetch job descriptions for a batch of jobs.

        Fetches full job details for each job in turn. Concurrency across
        searches is handled by the Prefect flow, not within this method.

        Args:
            jobs: List of JobPost objects to enrich with descriptions

        Note:
            This method modifies the JobPost objects in place by adding:
            - description (full HTML or markdown)
            - job_type (full-time, part-time, etc.)
            - job_level (entry, mid, senior)
            - company_industry
            - job_url_direct (external application URL)
            - company_logo (image URL)
            - job_function (engineering, sales, etc.)
            - compensation (if extracted from description and not already set)
            - emails (extracted from description text)
            - is_remote (re-evaluated with full description)

            Failed fetches are logged but don't stop processing of other jobs.
        """

        def fetch_and_update(job: JobPost) -> None:
            """Fetch details for a single job and update it in place."""
            if not job.id:
                return

            # Extract job_id from the id field (format: "li-{job_id}")
            job_id = job.id.replace("li-", "")
            details = self._get_job_details(job_id)

            if details:
                # Update job post with fetched details
                job.description = details.get("description")
                job.job_type = details.get("job_type")
                job.job_level = details.get("job_level", "").lower() if details.get("job_level") else None
                job.company_industry = details.get("company_industry")
                job.job_url_direct = details.get("job_url_direct")
                job.company_logo = details.get("company_logo")
                job.job_function = details.get("job_function")

                # Update compensation if extracted and not already set
                if not job.compensation and details.get("extracted_compensation"):
                    job.compensation = details.get("extracted_compensation")

                # Update emails from description
                if job.description:
                    job.emails = extract_emails_from_text(job.description)

                    # Re-evaluate is_remote with full description
                    location_str = job.location.display_location() if job.location else ""
                    job.is_remote = is_remote_job(job.title, job.description, location_str)

        # Fetch descriptions serially
        for job in jobs:
            try:
                fetch_and_update(job)
            except Exception as e:
                logger.debug(f"Failed to fetch description for job {job.id}: {e}")
