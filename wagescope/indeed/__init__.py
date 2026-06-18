# Copyright (c) 2025 Michelle Pellon. All rights reserved.

"""wagescope.indeed.

This module contains the Indeed scraper implementation. It provides functionality
for scraping job listings from Indeed using their GraphQL API with support for
filtering, pagination, and job detail extraction.
"""

from __future__ import annotations

import logging
import math
import time
from datetime import datetime
from typing import Any

from wagescope.exception import APIResponseException
from wagescope.indeed.constant import api_headers, job_search_query
from wagescope.indeed.util import get_compensation, get_job_type
from wagescope.model import (
    DescriptionFormat,
    JobPost,
    JobResponse,
    JobType,
    Location,
    Scraper,
    ScraperInput,
    Site,
)
from wagescope.normalization import is_my_company, normalize_company_name, normalize_job_title
from wagescope.util import (
    create_session,
    extract_emails_from_text,
    is_remote_job,
    markdown_converter,
)

logger = logging.getLogger(__name__)


class Indeed(Scraper):
    """Indeed job scraper implementation.

    Provides functionality for scraping job listings from Indeed using their
    GraphQL API. Supports filtering by location, keywords, job type, remote
    work preferences, and date posted. Includes company matching and title
    normalization capabilities.

    Attributes:
        jobs_per_page: Number of jobs requested per API call (100)
        api_url: Indeed GraphQL API endpoint URL

    Note:
        Uses Indeed's GraphQL API which requires proper headers including
        the country-specific domain code. Automatically handles pagination
        via cursor-based navigation.
    """

    def __init__(self, ca_cert: str | None = None):
        """Initialize Indeed scraper with optional certificate settings.

        Args:
            ca_cert: Optional path to custom CA certificate bundle for SSL verification

        Note:
            Creates a session with TLS disabled for compatibility with Indeed's API.
            Sets up tracking for seen URLs to avoid duplicate results across pages.
        """
        super().__init__(Site.INDEED, ca_cert=ca_cert)

        self.session = create_session(
            ca_cert=ca_cert,
            is_tls=False,
        )
        self.scraper_input: ScraperInput | None = None
        self.jobs_per_page = 100
        self.seen_urls: set[str] = set()
        self.headers: dict[str, str] | None = None
        self.api_country_code: str | None = None
        self.base_url: str | None = None
        self.api_url = "https://apis.indeed.com/graphql"

    def scrape(self, scraper_input: ScraperInput) -> JobResponse:
        """Scrape Indeed for jobs matching the provided criteria.

        Makes paginated requests to Indeed's GraphQL API, processes job results,
        and enriches with company matching and title normalization data.

        Args:
            scraper_input: Search criteria including location, keywords, filters,
                job type, remote preferences, hours_old filter, and result limits

        Returns:
            JobResponse object containing list of JobPost objects matching criteria,
            sliced to respect offset and results_wanted parameters

        Note:
            Uses the US Indeed domain (www.indeed.com). Continues fetching pages
            until reaching results_wanted + offset count or until no more results
            available. Tracks seen URLs to prevent duplicates across pagination.
        """
        self.scraper_input = scraper_input
        assert self.scraper_input is not None  # Type narrowing for mypy
        self.api_country_code = "US"
        self.base_url = "https://www.indeed.com"
        self.headers = api_headers.copy()
        self.headers["indeed-co"] = self.api_country_code
        job_list: list[JobPost] = []
        page = 1

        cursor = None

        # Normalize company names for matching
        normalized_my_companies = set()
        if scraper_input.my_company_names:
            normalized_my_companies = {normalize_company_name(name) for name in scraper_input.my_company_names}

        while len(self.seen_urls) < scraper_input.results_wanted + scraper_input.offset:
            logger.info(f"search page: {page} / {math.ceil(scraper_input.results_wanted / self.jobs_per_page)}")
            jobs, cursor = self._scrape_page(cursor, normalized_my_companies)
            if not jobs:
                logger.info(f"found no jobs on page: {page}")
                break
            job_list += jobs
            page += 1
        return JobResponse(jobs=job_list[scraper_input.offset : scraper_input.offset + scraper_input.results_wanted])

    def _scrape_page(self, cursor: str | None, normalized_my_companies: set[str]) -> tuple[list[JobPost], str | None]:
        """Scrape a single page of Indeed results using GraphQL API.

        Constructs GraphQL query with filters, makes POST request to API,
        processes results, and enriches with company matching and title
        normalization data.

        Args:
            cursor: Pagination cursor from previous page, None for first page
            normalized_my_companies: Set of normalized company names for matching

        Returns:
            Tuple of (list of JobPost objects, next page cursor string or None)

        Note:
            Returns empty list and None cursor if API request fails or returns
            non-200 status. Escapes search term quotes for GraphQL query.
            Includes distance radius in miles for location-based searches.
        """
        jobs: list[JobPost] = []
        new_cursor = None
        filters = self._build_filters()
        search_term = (
            self.scraper_input.search_term.replace('"', '\\"')
            if self.scraper_input and self.scraper_input.search_term
            else ""
        )
        query = job_search_query.format(
            what=(f'what: "{search_term}"' if search_term else ""),
            location=(
                f'location: {{where: "{self.scraper_input.location if self.scraper_input else ""}", '
                f"radius: {self.scraper_input.distance if self.scraper_input else 0}, radiusUnit: MILES}}"
                if self.scraper_input and self.scraper_input.location
                else ""
            ),
            dateOnIndeed=self.scraper_input.hours_old if self.scraper_input else None,
            cursor=f'cursor: "{cursor}"' if cursor else "",
            filters=filters,
        )
        payload = {
            "query": query,
        }
        api_headers_temp = api_headers.copy()
        api_headers_temp["indeed-co"] = self.api_country_code or ""

        # Exponential backoff for 403 errors
        max_retries = 3
        for attempt in range(max_retries):
            response = self.session.post(
                self.api_url,
                headers=api_headers_temp,
                json=payload,
                timeout=10,
                verify=self.ca_cert if self.ca_cert else True,
            )

            if response.status_code == 403 and attempt < max_retries - 1:
                wait_time = (2**attempt) * 60  # 1min, 2min, 4min
                logger.warning(f"Indeed 403 on attempt {attempt + 1}/{max_retries}, waiting {wait_time}s before retry")
                time.sleep(wait_time)
                continue

            break  # Success or final retry

        if not response.ok:
            logger.error(f"Indeed API responded with status code: {response.status_code}")
            if response.status_code == 403:
                from ..exception import RateLimitException

                raise RateLimitException("Indeed API rate limit exceeded", retry_after=1800)  # 30 min
            return jobs, new_cursor

        # Validate API response structure
        try:
            data = response.json()
        except ValueError as e:
            logger.error(f"Failed to parse Indeed API response as JSON: {e}")
            raise APIResponseException("Invalid JSON response from Indeed API", status_code=response.status_code) from e

        if "data" not in data:
            logger.error("Indeed API response missing 'data' field")
            raise APIResponseException("Unexpected API response structure: missing 'data' field")

        if "jobSearch" not in data.get("data", {}):
            logger.error("Indeed API response missing 'jobSearch' field")
            raise APIResponseException("Unexpected API response structure: missing 'jobSearch' field")

        job_search_data = data["data"]["jobSearch"]
        job_results: list[dict[str, Any]] = job_search_data.get("results", [])

        page_info = job_search_data.get("pageInfo", {})
        new_cursor = page_info.get("nextCursor")

        job_list: list[JobPost] = []
        for job_result in job_results:
            job = job_result["job"]
            processed_job = self._process_job(job)
            if processed_job:
                # Add company matching
                if processed_job.company_name:
                    processed_job.company_normalized = normalize_company_name(processed_job.company_name)
                    processed_job.is_my_company = is_my_company(processed_job.company_name, normalized_my_companies)

                # Add job title normalization
                if processed_job.title:
                    processed_job.title_normalized, processed_job.title_confidence = normalize_job_title(
                        processed_job.title
                    )

                job_list.append(processed_job)

        return job_list, new_cursor

    def _is_job_remote_indeed(self, job: dict[str, Any], description: str) -> bool:
        """Check if a job is remote using Indeed-specific data sources.

        Examines multiple fields including job attributes, location text, and
        title for remote work indicators, then uses the common is_remote_job
        utility for final determination.

        Args:
            job: Job dictionary from Indeed API containing attributes, location, and title
            description: Job description text to check for remote keywords

        Returns:
            True if job is determined to be remote, False otherwise

        Note:
            Indeed provides remote indicators in multiple places: attributes array
            (with labels), location.formatted.long field, and job title. Combines
            all sources for more accurate detection.
        """
        # Check attributes for remote indicators
        attributes_text = " ".join(attr["label"] for attr in job.get("attributes", []))

        # Check location for remote indicators
        location_text = job.get("location", {}).get("formatted", {}).get("long", "")

        # Check title for remote indicators
        title = job.get("title", "")

        return is_remote_job(title, description or "", f"{attributes_text} {location_text}")

    def _build_filters(self) -> str:
        """Build GraphQL filters string for job type, remote work, and date filters.

        Constructs the filters portion of the GraphQL query based on scraper_input
        settings. Different filter structures are used depending on which filters
        are active due to Indeed API limitations.

        Returns:
            GraphQL filters string to be inserted into query, or empty string if
            no filters needed

        Note:
            Indeed's API has limitations on filter combinations:
            - If hours_old is set, uses date filter (composite filters not possible)
            - Otherwise, can use composite filter for job_type and is_remote

            Job type keys: CF3CP (full-time), 75GKK (part-time), NJXCK (contract),
            VDTG7 (internship). Remote work key: DSQF7.
        """
        filters_str = ""
        if self.scraper_input and self.scraper_input.hours_old:
            filters_str = f"""
            filters: {{
                date: {{
                  field: "dateOnIndeed",
                  start: "{self.scraper_input.hours_old if self.scraper_input else ""}h"
                }}
            }}
            """
        elif self.scraper_input and (self.scraper_input.job_type or self.scraper_input.is_remote):
            job_type_key_mapping = {
                JobType.FULL_TIME: "CF3CP",
                JobType.PART_TIME: "75GKK",
                JobType.CONTRACT: "NJXCK",
                JobType.INTERNSHIP: "VDTG7",
            }

            keys = []
            if self.scraper_input and self.scraper_input.job_type:
                key = job_type_key_mapping[self.scraper_input.job_type]
                keys.append(key)

            if self.scraper_input and self.scraper_input.is_remote:
                keys.append("DSQF7")

            if keys:
                keys_str = '", "'.join(keys)
                filters_str = f"""
                filters: {{
                  composite: {{
                    filters: [{{
                      keyword: {{
                        field: "attributes",
                        keys: ["{keys_str}"]
                      }}
                    }}]
                  }}
                }}
                """
        return filters_str

    def _process_job(self, job: dict[str, Any]) -> JobPost | None:
        """Parse Indeed API job dictionary into JobPost model.

        Extracts all available job information from Indeed's GraphQL API response
        including job details, company information, location, compensation, and
        employer metadata.

        Args:
            job: Job dictionary from Indeed API containing all job fields

        Returns:
            JobPost object with extracted information, or None if job URL has
            already been seen (duplicate detection)

        Note:
            Automatically converts HTML descriptions to markdown if requested via
            scraper_input.description_format. Extracts emails from description text.
            Parses nested employer details including company addresses, industry,
            employee count, revenue, description, and logo. Uses Indeed-specific
            remote detection logic. Converts datePublished from milliseconds to
            datetime format.
        """
        job_url = f"{self.base_url}/viewjob?jk={job['key']}"
        if job_url in self.seen_urls:
            return None
        self.seen_urls.add(job_url)
        description = job["description"]["html"]
        if self.scraper_input and self.scraper_input.description_format == DescriptionFormat.MARKDOWN:
            description = markdown_converter(description)

        job_type = get_job_type(job["attributes"])
        timestamp_seconds = job["datePublished"] / 1000
        date_posted = datetime.fromtimestamp(timestamp_seconds).strftime("%Y-%m-%d")
        employer = job["employer"].get("dossier") if job["employer"] else None
        employer_details = employer.get("employerDetails", {}) if employer else {}
        rel_url = job["employer"]["relativeCompanyPageUrl"] if job["employer"] else None
        return JobPost(
            id=f"in-{job['key']}",
            title=job["title"],
            description=description,
            company_name=job["employer"].get("name") if job.get("employer") else None,
            company_url=(f"{self.base_url}{rel_url}" if job["employer"] else None),
            company_url_direct=(employer["links"]["corporateWebsite"] if employer else None),
            location=Location(
                city=job.get("location", {}).get("city"),
                state=job.get("location", {}).get("admin1Code"),
                country=job.get("location", {}).get("countryCode"),
            ),
            job_type=job_type,
            compensation=get_compensation(job["compensation"]),
            date_posted=date_posted,
            job_url=job_url,
            job_url_direct=(job["recruit"].get("viewJobUrl") if job.get("recruit") else None),
            emails=extract_emails_from_text(description) if description else None,
            is_remote=self._is_job_remote_indeed(job, description),
            company_addresses=(employer_details["addresses"][0] if employer_details.get("addresses") else None),
            company_industry=(
                employer_details["industry"].replace("Iv1", "").replace("_", " ").title().strip()
                if employer_details.get("industry")
                else None
            ),
            company_num_employees=employer_details.get("employeesLocalizedLabel"),
            company_revenue=employer_details.get("revenueLocalizedLabel"),
            company_description=employer_details.get("briefDescription"),
            company_logo=(employer["images"].get("squareLogoUrl") if employer and employer.get("images") else None),
        )
