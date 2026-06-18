"""wagescope.

This package provides a unified interface for scraping job listings from
multiple job boards with support for filtering, concurrent execution, and data
normalization.
"""

# Standard library dependencies
from __future__ import annotations

import logging
from typing import Any

# Third-party dependencies
import pandas as pd

# Internal dependencies
from wagescope.indeed import Indeed
from wagescope.linkedin import LinkedIn
from wagescope.model import JobResponse, Location, SalarySource, ScraperInput, Site
from wagescope.scoring import calculate_confidence_score
from wagescope.util import (
    convert_to_annual,
    desired_order,
    extract_salary,
    map_str_to_site,
    parse_job_type_enum,
)

logger = logging.getLogger(__name__)
logging.getLogger("wagescope").addHandler(logging.NullHandler())

# Hatch (or Bumpver) treats __version__ as the *single source of truth*.
# When you run `hatch version minor` (or similar), this value is bumped
# and committed automatically.
__version__: str = "0.1.0"

# Constants for DataFrame sorting and organization
SORT_COLUMNS = ["confidence_score", "site", "date_posted"]
SORT_ASCENDING = [False, True, False]  # confidence desc, site asc, date desc


def scrape_listings(
    site_name: str | list[str] | Site | list[Site] | None = None,
    search_term: str | None = None,
    location: str | None = None,
    distance: int | None = 50,
    is_remote: bool = False,
    job_type: str | None = None,
    results_wanted: int = 15,
    ca_cert: str | None = None,
    description_format: str = "markdown",
    linkedin_fetch_description: bool | None = False,
    linkedin_company_ids: list[int] | None = None,
    offset: int | None = 0,
    hours_old: int | None = None,
    enforce_annual_salary: bool = False,
    my_company_names: list[str] | None = None,
) -> pd.DataFrame:
    """Scrape job listings from multiple job boards concurrently.

    This is the main entry point for the wagescope package. It supports scraping
    from LinkedIn and Indeed with various filtering options, concurrent execution,
    and automatic data normalization. Results are scored for relevance and returned
    as a pandas DataFrame.

    Args:
        site_name: Job sites to scrape. Can be a string ("linkedin", "indeed"),
            Site enum value, or list of either. If None, scrapes all sites.
        search_term: Job title or keywords to search for. If None, performs a
            broad search based on other criteria.
        location: Geographic location for job search (e.g., "New York, NY").
        distance: Search radius in miles from the specified location.
        is_remote: If True, filters for remote job opportunities.
        job_type: Type of employment (e.g., "fulltime", "parttime", "contract").
        results_wanted: Maximum number of job results to return per site.
        ca_cert: Path to CA certificate file for SSL verification.
        description_format: Format for job descriptions ("markdown" or "html").
        linkedin_fetch_description: If True, fetches full LinkedIn job descriptions
            (requires additional API calls).
        linkedin_company_ids: List of LinkedIn company IDs to filter results.
        offset: Number of results to skip before starting collection.
        hours_old: If specified, only returns jobs posted within this many hours.
        enforce_annual_salary: If True, converts all salary data to annual amounts.
        my_company_names: List of company names to flag in results for competitive
            analysis.

    Returns:
        DataFrame with columns including job title, company, location, salary,
        description, confidence score, and other metadata. Returns empty DataFrame
        if no jobs found.

    Example:
        >>> import wagescope
        >>> jobs = wagescope.scrape_listings(
        ...     site_name=["linkedin", "indeed"],
        ...     search_term="python developer",
        ...     location="San Francisco, CA",
        ...     results_wanted=20,
        ...     is_remote=True
        ... )
        >>> print(f"Found {len(jobs)} jobs")
    """
    SCRAPER_MAPPING = {
        Site.LINKEDIN: LinkedIn,
        Site.INDEED: Indeed,
    }
    job_type_enum = parse_job_type_enum(job_type) if job_type else None
    if job_type and job_type_enum is None:
        raise ValueError(f"Invalid job type: {job_type}")

    def get_site_type() -> list[Site]:
        """Convert site_name parameter to list of Site enums.

        Returns:
            List of Site enums to scrape.
        """
        site_types = list(Site)
        if isinstance(site_name, str):
            site_types = [map_str_to_site(site_name)]
        elif isinstance(site_name, Site):
            site_types = [site_name]
        elif isinstance(site_name, list):
            site_types = [map_str_to_site(site) if isinstance(site, str) else site for site in site_name]
        return site_types

    scraper_input = ScraperInput(
        site_type=get_site_type(),
        search_term=search_term,
        location=location,
        distance=distance,
        is_remote=is_remote,
        job_type=job_type_enum,
        description_format=description_format,
        linkedin_fetch_description=linkedin_fetch_description,
        results_wanted=results_wanted,
        linkedin_company_ids=linkedin_company_ids,
        offset=offset,
        hours_old=hours_old,
        my_company_names=my_company_names,
    )

    def scrape_site(site: Site) -> tuple[str, JobResponse]:
        """Scrape jobs from a single site.

        Args:
            site: Site enum value to scrape.

        Returns:
            Tuple of (site_name_string, JobResponse object).
        """
        scraper_class = SCRAPER_MAPPING[site]
        scraper = scraper_class(ca_cert=ca_cert)
        scraped_data: JobResponse = scraper.scrape(scraper_input)
        site_label = site.value.capitalize()
        logger.info("Finished scraping %s — %d jobs found", site_label, len(scraped_data.jobs))
        return site.value, scraped_data

    site_to_jobs_dict = {}

    for site in scraper_input.site_type:
        site_value, scraped_data = scrape_site(site)
        site_to_jobs_dict[site_value] = scraped_data

    job_data_list: list[dict[str, Any]] = []

    for site_value, job_response in site_to_jobs_dict.items():
        for job in job_response.jobs:
            job_data = job.dict()
            job_data["site"] = site_value
            job_data["company"] = job_data["company_name"]
            job_data["job_type"] = (
                ", ".join(job_type.value[0] for job_type in job_data["job_type"]) if job_data["job_type"] else None
            )
            job_data["emails"] = ", ".join(job_data["emails"]) if job_data["emails"] else None
            if job_data["location"]:
                job_data["location"] = Location(**job_data["location"]).display_location()

            # Handle compensation
            compensation_obj = job_data.get("compensation")
            has_direct_salary = isinstance(compensation_obj, dict) and (
                compensation_obj.get("min_amount") or compensation_obj.get("max_amount")
            )

            if isinstance(compensation_obj, dict) and has_direct_salary:
                interval_obj = compensation_obj.get("interval")
                job_data["interval"] = interval_obj.value if interval_obj else None
                job_data["min_amount"] = compensation_obj.get("min_amount")
                job_data["max_amount"] = compensation_obj.get("max_amount")
                job_data["currency"] = compensation_obj.get("currency", "USD")
                job_data["salary_source"] = SalarySource.DIRECT_DATA.value
                if enforce_annual_salary and (
                    job_data["interval"]
                    and job_data["interval"] != "yearly"
                    and job_data["min_amount"]
                    and job_data["max_amount"]
                ):
                    convert_to_annual(job_data)
            else:
                # Only extract from description if no direct salary data
                (
                    job_data["interval"],
                    job_data["min_amount"],
                    job_data["max_amount"],
                    job_data["currency"],
                ) = extract_salary(
                    job_data["description"],
                    enforce_annual_salary=enforce_annual_salary,
                )
                job_data["salary_source"] = SalarySource.DESCRIPTION.value

            job_data["salary_source"] = job_data["salary_source"] if job_data.get("min_amount") else None

            # Calculate confidence score
            job_data["confidence_score"] = calculate_confidence_score(job, search_term or "", location)

            job_data_list.append(job_data)

    if job_data_list:
        # Create DataFrame from list of dicts (much faster than concatenating individual DataFrames)
        jobs_df = pd.DataFrame(job_data_list)

        # Ensure all desired columns are present, adding missing ones as empty
        for column in desired_order:
            if column not in jobs_df.columns:
                jobs_df[column] = None

        # Reorder the DataFrame according to the desired order
        jobs_df = jobs_df[desired_order]

        # Sort by confidence score (descending), then by site and date
        return jobs_df.sort_values(by=SORT_COLUMNS, ascending=SORT_ASCENDING).reset_index(drop=True)
    else:
        return pd.DataFrame()
