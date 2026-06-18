# Copyright (c) 2025 Michelle Pellon. All rights reserved.

"""wagescope.util.

This module contains utility functions and classes used throughout the wagescope package.
It provides HTTP session management, data parsing, and various helper functions
for processing job data.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pricetag
import requests
import tls_client
import urllib3
from markdownify import markdownify as md
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from wagescope.model import CompensationInterval, JobType, Site

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Salary processing constants
HOURS_PER_YEAR = 2080
MONTHS_PER_YEAR = 12
WEEKS_PER_YEAR = 52
DAYS_PER_YEAR = 260
HOURLY_THRESHOLD = 350
MONTHLY_THRESHOLD = 30000
MIN_SALARY_LIMIT = 1000
MAX_SALARY_LIMIT = 700000


class RequestsSession(requests.Session):
    """Requests session with optional retry logic.

    Extends requests.Session with optional retry logic for failed requests and
    cookie clearing between requests.
    """

    def __init__(self, has_retry: bool = False, delay: int = 1, clear_cookies: bool = False) -> None:
        """Initialize RequestsSession.

        Args:
            has_retry: If True, enables automatic retry logic.
            delay: Delay in seconds for retry backoff.
            clear_cookies: If True, clears cookies between requests.
        """
        requests.Session.__init__(self)
        self.clear_cookies = clear_cookies
        self.allow_redirects = True
        self.setup_session(has_retry, delay)

    def setup_session(self, has_retry: bool, delay: int) -> None:
        """Set up session with retry configuration.

        Configures HTTP adapters with retry logic for common transient failures.

        Args:
            has_retry: Whether to enable retry logic.
            delay: Base delay for exponential backoff.
        """
        if has_retry:
            retries = Retry(
                total=3,
                connect=3,
                status=3,
                status_forcelist=[500, 502, 503, 504, 429],
                backoff_factor=delay,
            )
            adapter = HTTPAdapter(max_retries=retries)
            self.mount("http://", adapter)
            self.mount("https://", adapter)

    def request(self, method: str, url: str, **kwargs: Any) -> requests.Response:  # type: ignore[override]
        """Make HTTP request, optionally clearing cookies first.

        Args:
            method: HTTP method (GET, POST, etc.).
            url: Target URL.
            **kwargs: Additional arguments passed to requests.Session.request.

        Returns:
            Response object from the request.
        """
        if self.clear_cookies:
            self.cookies.clear()
        return requests.Session.request(self, method, url, **kwargs)


class TLSSession(tls_client.Session):  # type: ignore[misc]
    """TLS client session with browser emulation.

    Uses tls_client library for advanced TLS fingerprinting and browser
    emulation.
    """

    def __init__(self) -> None:
        """Initialize TLSSession."""
        tls_client.Session.__init__(self, random_tls_extension_order=True)

    def execute_request(self, *args: Any, **kwargs: Any) -> Any:
        """Execute TLS request, adding an 'ok' attribute for status checking.

        Args:
            *args: Positional arguments passed to tls_client.Session.execute_request.
            **kwargs: Keyword arguments passed to tls_client.Session.execute_request.

        Returns:
            Response object with added 'ok' attribute for status checking.
        """
        response = tls_client.Session.execute_request(self, *args, **kwargs)
        response.ok = response.status_code in range(200, 400)
        return response


def create_session(
    *,
    ca_cert: str | None = None,
    is_tls: bool = True,
    has_retry: bool = False,
    delay: int = 1,
    clear_cookies: bool = False,
) -> requests.Session | TLSSession:
    """Create an HTTP session with optional TLS and retry settings.

    Factory function that creates either a standard requests session or TLS
    client session with configurable retry logic.

    Args:
        ca_cert: Path to CA certificate file for custom SSL verification.
        is_tls: If True, uses tls_client for advanced TLS fingerprinting.
        has_retry: If True, enables automatic retry logic for transient failures.
        delay: Base delay in seconds for retry backoff.
        clear_cookies: If True, clears cookies between requests.

    Returns:
        Configured session object (RequestsSession or TLSSession).
    """
    session: requests.Session | TLSSession
    if is_tls:  # noqa: SIM108  # ternary would inline the multi-kwarg RequestsSession call and hurt readability
        session = TLSSession()
    else:
        session = RequestsSession(
            has_retry=has_retry,
            delay=delay,
            clear_cookies=clear_cookies,
        )

    if ca_cert:
        session.verify = ca_cert

    return session


def markdown_converter(description_html: str | None) -> str | None:
    """Convert HTML description to markdown format.

    Args:
        description_html: HTML string to convert, or None.

    Returns:
        Markdown string with whitespace stripped, or None if input is None.
    """
    if description_html is None:
        return None
    markdown = md(description_html)
    return str(markdown).strip()


def extract_emails_from_text(text: str) -> list[str] | None:
    """Extract email addresses from text using regex.

    Args:
        text: Text to search for email addresses.

    Returns:
        List of email addresses found, or None if text is empty or no emails found.
    """
    if not text:
        return None
    email_regex = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
    return email_regex.findall(text)


def parse_job_type_enum(job_type_str: str | None) -> JobType | None:
    """Parse a job type string into a JobType enum.

    Normalizes the input string by converting to lowercase and removing hyphens
    and spaces, then searches for a matching JobType enum value including
    international variants.

    Args:
        job_type_str: Job type string to parse (e.g., "full-time", "part time").

    Returns:
        Matching JobType enum member, or None if no match found or input is None.
    """
    if not job_type_str:
        return None

    job_type_str = job_type_str.lower().replace("-", "").replace(" ", "")
    for job_type in JobType:
        if job_type_str in job_type.value:
            return job_type
    return None


def currency_parser(cur_str: str) -> float:
    """Parse currency string to float value.

    Handles various currency formats including different thousand separators
    (comma or period) and decimal separators. Removes currency symbols and
    non-numeric characters.

    Args:
        cur_str: Currency string (e.g., "$1,234.56", "1.234,56 EUR").

    Returns:
        Parsed currency value as float, rounded to 2 decimal places.
    """
    # Remove any non-numerical characters
    # except for ',' '.' or '-' (e.g. EUR)
    cur_str = re.sub("[^-0-9.,]", "", cur_str)
    # Remove any 000s separators (either , or .)
    cur_str = re.sub("[.,]", "", cur_str[:-3]) + cur_str[-3:]

    if "." in list(cur_str[-3:]):
        num = float(cur_str)
    elif "," in list(cur_str[-3:]):
        num = float(cur_str.replace(",", "."))
    else:
        num = float(cur_str)

    return float(np.round(num, 2))


def remove_attributes(tag: Any) -> Any:
    """Remove all attributes from a BeautifulSoup tag.

    Args:
        tag: BeautifulSoup tag element.

    Returns:
        The same tag with all attributes removed.
    """
    for attr in list(tag.attrs):
        del tag[attr]
    return tag


def extract_salary(
    salary_str: str | None,
    lower_limit: float = MIN_SALARY_LIMIT,
    upper_limit: float = MAX_SALARY_LIMIT,
    hourly_threshold: float = HOURLY_THRESHOLD,
    monthly_threshold: float = MONTHLY_THRESHOLD,
    enforce_annual_salary: bool = False,
) -> tuple[str | None, float | None, float | None, str | None]:
    """Extract salary information from a string using pricetag library.

    Parses salary data from text including ranges, single values, and various
    pay period indicators. Validates extracted values against reasonable limits
    and optionally converts all salaries to annual amounts.

    Args:
        salary_str: Text containing salary information.
        lower_limit: Minimum acceptable annual salary equivalent.
        upper_limit: Maximum acceptable annual salary equivalent.
        hourly_threshold: Below this an unlabeled value is assumed hourly.
        monthly_threshold: At/above this an unlabeled value is assumed annual;
            values between the two thresholds are rejected as ambiguous.
        enforce_annual_salary: If True, converts all salaries to annual amounts.

    Returns:
        Tuple of (interval, min_amount, max_amount, currency). Returns
        (None, None, None, None) if no valid salary found or if extracted
        values fail validation.

    Example:
        >>> extract_salary("$50,000 - $70,000 per year")
        ('yearly', 50000.0, 70000.0, 'USD')
        >>> extract_salary("$25/hr", enforce_annual_salary=True)
        ('hourly', 52000.0, 52000.0, 'USD')
    """
    if not salary_str:
        return None, None, None, None

    # Create pricetag extractor with configuration
    extractor = pricetag.PriceExtractor(
        normalize_to_annual=False,  # We'll handle normalization ourselves
        min_salary=lower_limit,
        max_salary=upper_limit,
        assume_hours_per_year=HOURS_PER_YEAR,
    )

    # Extract price information
    results = extractor.extract(salary_str)

    if not results:
        return None, None, None, None

    # Get the first extracted price
    result = results[0]

    # Extract values from pricetag result
    if isinstance(result["value"], tuple):
        min_salary = result["value"][0]
        max_salary = result["value"][1]
    else:
        min_salary = result["value"]
        max_salary = result["value"]

    currency = result.get("currency", "USD")

    # Determine interval based on type from pricetag
    type_mapping = {
        "hourly": CompensationInterval.HOURLY.value,
        "daily": CompensationInterval.DAILY.value,
        "weekly": CompensationInterval.WEEKLY.value,
        "monthly": CompensationInterval.MONTHLY.value,
        "yearly": CompensationInterval.YEARLY.value,
        "annual": CompensationInterval.YEARLY.value,
    }

    # Get interval from pricetag type
    interval = type_mapping.get(result.get("type", ""))

    if not interval:
        # Magnitude-based fallback when the pay period is unknown. Only the
        # unambiguous extremes are classified: small values are clearly hourly
        # rates and large values are clearly annual salaries. A mid-range value
        # (e.g. $2,005) is ambiguous between weekly, biweekly, and monthly pay,
        # so it is rejected rather than guessed — a wrong interval corrupts the
        # annualized salary and can drop a valid figure as an outlier.
        if min_salary is None:
            interval = CompensationInterval.YEARLY.value
        elif min_salary < hourly_threshold:
            interval = CompensationInterval.HOURLY.value
        elif min_salary >= monthly_threshold:
            interval = CompensationInterval.YEARLY.value
        else:
            return None, None, None, None

    # Convert to annual if requested
    if enforce_annual_salary:
        # Check for None values before calculations
        if min_salary is None or max_salary is None:
            return None, None, None, None

        annual_min_salary = min_salary
        annual_max_salary = max_salary

        if interval == CompensationInterval.HOURLY.value:
            annual_min_salary = min_salary * HOURS_PER_YEAR
            annual_max_salary = max_salary * HOURS_PER_YEAR
        elif interval == CompensationInterval.DAILY.value:
            annual_min_salary = min_salary * DAYS_PER_YEAR
            annual_max_salary = max_salary * DAYS_PER_YEAR
        elif interval == CompensationInterval.WEEKLY.value:
            annual_min_salary = min_salary * WEEKS_PER_YEAR
            annual_max_salary = max_salary * WEEKS_PER_YEAR
        elif interval == CompensationInterval.MONTHLY.value:
            annual_min_salary = min_salary * MONTHS_PER_YEAR
            annual_max_salary = max_salary * MONTHS_PER_YEAR

        # Validate against limits
        if (
            lower_limit <= annual_min_salary <= upper_limit
            and lower_limit <= annual_max_salary <= upper_limit
            and annual_min_salary <= annual_max_salary
        ):
            return interval, annual_min_salary, annual_max_salary, currency
        else:
            return None, None, None, None
    else:
        # Check for None values before calculations
        if min_salary is None or max_salary is None:
            return None, None, None, None

        # Validate against limits (check annualized values)
        check_min = min_salary
        check_max = max_salary

        if interval == CompensationInterval.HOURLY.value:
            check_min = min_salary * HOURS_PER_YEAR
            check_max = max_salary * HOURS_PER_YEAR
        elif interval == CompensationInterval.DAILY.value:
            check_min = min_salary * DAYS_PER_YEAR
            check_max = max_salary * DAYS_PER_YEAR
        elif interval == CompensationInterval.WEEKLY.value:
            check_min = min_salary * WEEKS_PER_YEAR
            check_max = max_salary * WEEKS_PER_YEAR
        elif interval == CompensationInterval.MONTHLY.value:
            check_min = min_salary * MONTHS_PER_YEAR
            check_max = max_salary * MONTHS_PER_YEAR

        if (
            lower_limit <= check_min <= upper_limit
            and lower_limit <= check_max <= upper_limit
            and check_min <= check_max
        ):
            return interval, min_salary, max_salary, currency
        else:
            return None, None, None, None


def is_remote_job(title: str = "", description: str = "", location: str = "") -> bool:
    """Detect if a job is remote based on title, description, and location.

    Searches for remote work keywords in job metadata.

    Args:
        title: Job title.
        description: Job description text.
        location: Job location string.

    Returns:
        True if remote keywords found, False otherwise.
    """
    remote_keywords = ["remote", "work from home", "wfh"]
    combined_text = f"{title} {description} {location}".lower()
    return any(keyword in combined_text for keyword in remote_keywords)


def map_str_to_site(site_name: str) -> Site:
    """Map string to Site enum value.

    Args:
        site_name: Site name string (case-insensitive).

    Returns:
        Corresponding Site enum value.

    Raises:
        KeyError: If site_name is not a valid site.
    """
    return Site[site_name.upper()]


def convert_to_annual(job_data: dict[str, Any]) -> None:
    """Convert job salary data to annual amounts in-place.

    Modifies the job_data dictionary by converting min_amount and max_amount
    to annual equivalents based on the interval field, and updates interval
    to "yearly".

    Args:
        job_data: Dictionary containing "interval", "min_amount", and "max_amount"
            keys. Modified in-place.
    """
    if job_data["interval"] == "hourly":
        job_data["min_amount"] *= HOURS_PER_YEAR
        job_data["max_amount"] *= HOURS_PER_YEAR
    if job_data["interval"] == "monthly":
        job_data["min_amount"] *= MONTHS_PER_YEAR
        job_data["max_amount"] *= MONTHS_PER_YEAR
    if job_data["interval"] == "weekly":
        job_data["min_amount"] *= WEEKS_PER_YEAR
        job_data["max_amount"] *= WEEKS_PER_YEAR
    if job_data["interval"] == "daily":
        job_data["min_amount"] *= DAYS_PER_YEAR
        job_data["max_amount"] *= DAYS_PER_YEAR
    job_data["interval"] = "yearly"


desired_order = [
    "id",
    "site",
    "job_url",
    "job_url_direct",
    "title",
    "company",
    "company_normalized",
    "is_my_company",
    "location",
    "date_posted",
    "job_type",
    "salary_source",
    "interval",
    "min_amount",
    "max_amount",
    "currency",
    "is_remote",
    "confidence_score",
    "job_level",
    "job_function",
    "listing_type",
    "emails",
    "description",
    "company_industry",
    "company_url",
    "company_logo",
    "company_url_direct",
    "company_addresses",
    "company_num_employees",
    "company_revenue",
    "company_description",
]
