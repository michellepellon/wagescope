# Copyright (c) 2025 Michelle Pellon. All rights reserved.

"""Data structures for market-analysis search work and results.

These dataclasses define the unit of search work (a role at a center) and the
result of executing it. They live in their own module so the search flow and
the downstream aggregator/report generator can share them without a circular
import.
"""

from dataclasses import dataclass

import pandas as pd

from wagescope.market_analysis.config_loader import Center, Role


@dataclass
class RoleSearchTask:
    """Represents a search task for a specific role at a specific center.

    This dataclass defines a single unit of work for the market-analysis flow,
    combining all necessary information to execute a job search.

    Attributes:
        role: The job role to search for
        center: The geographic center to search in
        market_name: Name of the market containing this center
        region_name: Name of the region containing this market
    """

    role: Role
    center: Center
    market_name: str
    region_name: str


@dataclass
class LocationResult:
    """Result from searching a single location for a specific role.

    This dataclass encapsulates all results and metadata from a job search
    executed for a specific role at a specific center location.

    Attributes:
        center: Center location that was searched
        role: Role that was searched for
        success: Whether the search completed successfully
        jobs_df: DataFrame containing job results (if successful)
        error: Error message if search failed
        jobs_found: Total number of jobs found
        jobs_with_salary: Number of jobs with salary information
        market_name: Name of the market this location belongs to
        region_name: Name of the region this location belongs to
    """

    center: Center
    role: Role
    success: bool
    jobs_df: pd.DataFrame | None = None
    error: str | None = None
    jobs_found: int = 0
    jobs_with_salary: int = 0
    market_name: str = ""
    region_name: str = ""
