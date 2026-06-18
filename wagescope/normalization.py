# Copyright (c) 2025 Michelle Pellon. All rights reserved.

"""wagescope.normalization.

This module contains helpers for normalizing job posting data, including
company-name normalization and matching for competitive analysis, and job
title normalization to a canonical taxonomy.
"""

from __future__ import annotations

from tidyname import Cleaner
from titleclean import TitleNormalizer


def normalize_company_name(company_name: str) -> str:
    """Normalize company name for matching using tidyname library.

    Uses tidyname to clean and standardize company names by removing legal
    suffixes (LLC, Inc., etc.), punctuation, and extra whitespace. Converts
    to lowercase for case-insensitive matching.

    Args:
        company_name: Raw company name from job posting.

    Returns:
        Normalized company name suitable for comparison and matching.

    Example:
        >>> normalize_company_name("Google, Inc.")
        'google'
        >>> normalize_company_name("Apple LLC")
        'apple'
    """
    if not company_name:
        return ""

    # Use tidyname to clean and normalize the company name
    # tidyname handles removal of legal suffixes, punctuation, and standardization
    cleaner = Cleaner()
    result = cleaner.clean(company_name)
    normalized = result.cleaned

    # Convert to lowercase for case-insensitive matching
    normalized = normalized.lower()

    # Remove extra whitespace
    normalized = " ".join(normalized.split())

    return normalized


def is_my_company(company_name: str, my_company_names: set[str]) -> bool:
    """Check if a company name matches any of the configured company names.

    Normalizes the input company name and compares it against a set of
    pre-normalized company names for competitive analysis and tracking.

    Args:
        company_name: Company name from job posting to check.
        my_company_names: Set of normalized company names to match against.
            These should already be normalized using normalize_company_name().

    Returns:
        True if the company matches any configured names, False otherwise.
    """
    if not company_name or not my_company_names:
        return False

    normalized = normalize_company_name(company_name)
    return normalized in my_company_names


# Module-level singleton for title normalizer
_title_normalizer: TitleNormalizer | None = None


def get_title_normalizer() -> TitleNormalizer:
    """Get or create the singleton TitleNormalizer instance.

    Lazy-loads the TitleNormalizer on first use to avoid initialization
    overhead if title normalization is not used. The normalizer is cached
    as a module-level singleton for reuse across all normalization calls.

    Note:
        First call will load the taxonomy and optionally pre-compute
        embeddings, which may take a few seconds.

    Returns:
        Shared TitleNormalizer instance for job title normalization.
    """
    global _title_normalizer
    if _title_normalizer is None:
        _title_normalizer = TitleNormalizer()
    return _title_normalizer


def normalize_job_title(title: str) -> tuple[str, float]:
    """Normalize a job title to canonical form using titleclean.

    Uses fuzzy matching, keyword matching, and semantic embeddings to map
    raw job titles to standardized taxonomy entries. Returns both the
    canonical title and a confidence score.

    Args:
        title: Raw job title from posting (e.g., "Sr. SW Eng", "RN - ICU").

    Returns:
        Tuple of (canonical_title, confidence_score) where:
            - canonical_title: Normalized job title string
            - confidence_score: Match confidence from 0.0 (no match) to 1.0 (exact match)

    Example:
        >>> normalize_job_title("Sr. Software Engineer")
        ('Senior Software Engineer', 0.95)
        >>> normalize_job_title("RN")
        ('Registered Nurse', 0.90)
    """
    if not title:
        return "", 0.0

    normalizer = get_title_normalizer()
    result = normalizer.normalize(title)
    return result.canonical, result.confidence
