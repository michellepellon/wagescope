# Copyright (c) 2025 Michelle Pellon. All rights reserved.

"""wagescope.model.

This module contains the data models and base classes for the job scraping system.
It defines the core data structures for job postings, search inputs, and responses.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date
from enum import Enum

from pydantic import BaseModel


class JobType(Enum):
    """Enumeration of job types with international variants.

    Each enum value contains a tuple of strings representing the job type
    in different languages and regional variations. This enables matching
    job postings from various international job boards.
    """

    FULL_TIME = (
        "fulltime",
        "períodointegral",
        "estágio/trainee",
        "cunormăîntreagă",
        "tiempocompleto",
        "vollzeit",
        "voltijds",
        "tempointegral",
        "全职",
        "plnýúvazek",
        "fuldtid",
        "دوامكامل",
        "kokopäivätyö",
        "tempsplein",
        "vollzeit",
        "πλήρηςαπασχόληση",
        "teljesmunkaidő",
        "tempopieno",
        "tempsplein",
        "heltid",
        "jornadacompleta",
        "pełnyetat",
        "정규직",
        "100%",
        "全職",
        "งานประจำ",
        "tamzamanli",
        "повназайнятість",
        "toànthờigian",
    )
    PART_TIME = ("parttime", "teilzeit", "částečnýúvazek", "deltid")
    CONTRACT = ("contract", "contractor")
    TEMPORARY = ("temporary",)
    INTERNSHIP = (
        "internship",
        "prácticas",
        "ojt(onthejobtraining)",
        "praktikum",
        "praktik",
    )

    PER_DIEM = ("perdiem",)
    NIGHTS = ("nights",)
    OTHER = ("other",)
    SUMMER = ("summer",)
    VOLUNTEER = ("volunteer",)


class Location(BaseModel):
    """Represents a job location with city, state, and country.

    This model supports flexible location data from various job boards,
    allowing for partial location information when full details are not
    available.
    """

    country: str | None = None
    city: str | None = None
    state: str | None = None

    def display_location(self) -> str:
        """Format location as human-readable string.

        Combines city, state, and country into a comma-separated string,
        omitting any missing components.

        Returns:
            Formatted location string (e.g., "New York, NY, USA").
        """
        location_parts = []
        if self.city:
            location_parts.append(self.city)
        if self.state:
            location_parts.append(self.state)
        if self.country:
            location_parts.append(self.country)
        return ", ".join(location_parts)


class CompensationInterval(Enum):
    """Enumeration of compensation pay period intervals.

    Defines standard time intervals for salary and wage information,
    enabling normalization of compensation data across different job boards.
    """

    YEARLY = "yearly"
    MONTHLY = "monthly"
    WEEKLY = "weekly"
    DAILY = "daily"
    HOURLY = "hourly"


class Compensation(BaseModel):
    """Represents job compensation information.

    Contains salary or wage range data with pay period interval and currency.
    Supports both salary ranges (min/max) and single value compensation.
    """

    interval: CompensationInterval | None = None
    min_amount: float | None = None
    max_amount: float | None = None
    currency: str | None = "USD"


class DescriptionFormat(Enum):
    """Enumeration of job description output formats.

    Determines how job descriptions are formatted in the output, allowing
    users to choose between markdown (for readability) or HTML (for
    preserving original formatting).
    """

    MARKDOWN = "markdown"
    HTML = "html"


class JobPost(BaseModel):
    """Represents a complete job posting with all relevant information.

    This is the primary data model for job listings, containing standardized
    fields from various job boards including job details, company information,
    compensation, and metadata like confidence scores and company matching.
    """

    id: str | None = None
    title: str
    company_name: str | None
    job_url: str
    job_url_direct: str | None = None
    location: Location | None

    description: str | None = None
    company_url: str | None = None
    company_url_direct: str | None = None

    job_type: list[JobType] | None = None
    compensation: Compensation | None = None
    date_posted: date | None = None
    emails: list[str] | None = None
    is_remote: bool | None = None
    listing_type: str | None = None

    # LinkedIn specific
    job_level: str | None = None

    # LinkedIn and Indeed specific
    company_industry: str | None = None

    # Indeed specific
    company_addresses: str | None = None
    company_num_employees: str | None = None
    company_revenue: str | None = None
    company_description: str | None = None
    company_logo: str | None = None
    banner_photo_url: str | None = None

    # LinkedIn only atm
    job_function: str | None = None

    # Confidence score for search relevance
    confidence_score: float | None = None

    # Company matching fields
    company_normalized: str | None = None
    is_my_company: bool | None = None

    # Job title normalization fields
    title_normalized: str | None = None
    title_confidence: float | None = None


class JobResponse(BaseModel):
    """Response model containing a list of job postings.

    Returned by scraper implementations to encapsulate the results of a
    job search operation.
    """

    jobs: list[JobPost] = []


class Site(Enum):
    """Enumeration of supported job board sites.

    Defines which job boards are supported by the scraping system.
    """

    LINKEDIN = "linkedin"
    INDEED = "indeed"


class SalarySource(Enum):
    """Enumeration of salary data sources.

    Indicates where salary information was obtained:
    - DIRECT_DATA: From structured job board data (API, metadata)
    - DESCRIPTION: Extracted from job description text
    """

    DIRECT_DATA = "direct_data"
    DESCRIPTION = "description"


class ScraperInput(BaseModel):
    """Input parameters for job scraping operations.

    Contains all configuration and filter parameters needed to execute
    a job search across one or more job boards. This model is passed to
    individual scraper implementations.
    """

    site_type: list[Site]
    search_term: str | None = None
    location: str | None = None
    distance: int | None = None
    is_remote: bool = False
    job_type: JobType | None = None
    offset: int = 0
    linkedin_fetch_description: bool = False
    linkedin_company_ids: list[int] | None = None
    description_format: DescriptionFormat | None = DescriptionFormat.MARKDOWN

    results_wanted: int = 15
    hours_old: int | None = None

    # Company matching options
    my_company_names: list[str] | None = None


class Scraper(ABC):
    """Abstract base class for job board scrapers.

    Defines the interface that all site-specific scrapers must implement,
    including the core scraping method. Subclasses must implement the scrape()
    method for their specific job board.
    """

    def __init__(self, site: Site, ca_cert: str | None = None):
        """Initialize scraper with site and optional certificate configuration.

        Args:
            site: Site enum value identifying the job board.
            ca_cert: Optional path to CA certificate file for SSL verification.
        """
        self.site = site
        self.ca_cert = ca_cert

    @abstractmethod
    def scrape(self, scraper_input: ScraperInput) -> JobResponse:
        """Scrape jobs based on input parameters.

        Args:
            scraper_input: Configuration and filter parameters for the scraping
                operation.

        Returns:
            JobResponse containing list of job postings found.
        """
        ...
