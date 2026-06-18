# Copyright (c) 2025 Michelle Pellon. All rights reserved.

"""Location-based post-filtering for job search results.

This module filters job search results to only include jobs physically located
within a specified radius of a search center, using offline geographic distance
(GeoNames city coordinates) rather than curated per-metro city lists.
"""

import logging
import math
from dataclasses import dataclass
from typing import Any

import geonamescache
import pandas as pd

logger = logging.getLogger(__name__)

# Earth radius in miles, for great-circle distance.
_EARTH_RADIUS_MILES = 3958.7613

_us_city_coords_cache: dict[tuple[str, str], tuple[float, float]] | None = None


def _us_city_coords() -> dict[tuple[str, str], tuple[float, float]]:
    """Build and cache a US (city, state) -> (lat, lon) index from GeoNames.

    Returns:
        Mapping of (lowercased city name, two-letter state code) to coordinates.
    """
    global _us_city_coords_cache
    if _us_city_coords_cache is None:
        cache = geonamescache.GeonamesCache()
        index: dict[tuple[str, str], tuple[float, float]] = {}
        for city in cache.get_cities().values():
            if city["countrycode"] == "US":
                index[(city["name"].lower(), city["admin1code"])] = (city["latitude"], city["longitude"])
        _us_city_coords_cache = index
    return _us_city_coords_cache


def _geocode(city: str, state: str) -> tuple[float, float] | None:
    """Look up coordinates for a US city and state.

    Args:
        city: City name (any case).
        state: Two-letter state code (any case).

    Returns:
        (latitude, longitude) if known, otherwise None.
    """
    return _us_city_coords().get((city.strip().lower(), state.strip().upper()))


def _geocode_location_string(location: str) -> tuple[float, float] | None:
    """Geocode a "City, ST[, Country]" location string from a job posting.

    Args:
        location: Comma-separated location string.

    Returns:
        (latitude, longitude) if the city and state resolve, otherwise None.
    """
    parts = [p.strip() for p in str(location).split(",")]
    if len(parts) < 2:
        return None
    return _geocode(parts[0], parts[1])


def _haversine_miles(origin: tuple[float, float], dest: tuple[float, float]) -> float:
    """Great-circle distance in miles between two (lat, lon) points.

    Args:
        origin: First coordinate.
        dest: Second coordinate.

    Returns:
        Distance in miles.
    """
    lat1, lon1, lat2, lon2 = map(math.radians, (*origin, *dest))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * _EARTH_RADIUS_MILES * math.asin(math.sqrt(a))


@dataclass
class LocationFilter:
    """Configuration for geographic-distance location filtering."""

    center_city: str
    center_state: str
    radius_miles: float = 50.0


def filter_jobs_by_location(
    df: pd.DataFrame, location_filter: LocationFilter, location_column: str = "location"
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Filter a job DataFrame to jobs within the configured radius of the center.

    A job is local when its parsed "City, ST" location geocodes to within
    ``radius_miles`` of the center. Jobs whose location cannot be geocoded are
    treated as non-local (excluded), since their distance cannot be verified.

    Args:
        df: DataFrame with job data.
        location_filter: Center location and radius.
        location_column: Name of the column containing location strings.

    Returns:
        Tuple of (local_df, excluded_df, stats_dict).
    """
    if location_column not in df.columns:
        logger.warning(f"Location column '{location_column}' not found in DataFrame")
        return df, pd.DataFrame(), {"error": "No location column"}

    center_coords = _geocode(location_filter.center_city, location_filter.center_state)
    if center_coords is None:
        # Without center coordinates no distance can be computed; keep all jobs
        # rather than silently dropping everything, and surface the gap.
        logger.warning(
            "Could not geocode center %s, %s — keeping all jobs (no location filter applied)",
            location_filter.center_city,
            location_filter.center_state,
        )
        df["is_local"] = True
    else:
        origin = center_coords
        radius = location_filter.radius_miles

        def is_within_radius(location: Any) -> bool:
            """Return True when a job location resolves within radius of center."""
            if pd.isna(location):
                return False
            coords = _geocode_location_string(location)
            return coords is not None and _haversine_miles(origin, coords) <= radius

        logger.info(
            "Filtering %d jobs within %.0f miles of %s, %s...",
            len(df),
            radius,
            location_filter.center_city,
            location_filter.center_state,
        )
        df["is_local"] = df[location_column].apply(is_within_radius)

    # Split data
    df_local = df[df["is_local"]].copy()
    df_excluded = df[~df["is_local"]].copy()

    # Remove temporary column
    df_local = df_local.drop("is_local", axis=1)
    df_excluded = df_excluded.drop("is_local", axis=1)

    # Calculate statistics
    stats: dict[str, Any] = {
        "total_jobs": len(df),
        "local_jobs": len(df_local),
        "excluded_jobs": len(df_excluded),
        "local_percentage": len(df_local) / len(df) * 100 if len(df) > 0 else 0,
        "excluded_percentage": len(df_excluded) / len(df) * 100 if len(df) > 0 else 0,
    }

    # Add salary statistics
    if "min_amount" in df.columns:
        stats["total_with_salary"] = df["min_amount"].notna().sum()
        stats["local_with_salary"] = df_local["min_amount"].notna().sum()
        stats["excluded_with_salary"] = df_excluded["min_amount"].notna().sum()

        if len(df_local) > 0:
            local_salary_data = df_local[df_local["min_amount"].notna()]
            if len(local_salary_data) > 0:
                stats["local_median_salary"] = local_salary_data["min_amount"].median()
                stats["local_mean_salary"] = local_salary_data["min_amount"].mean()

    logger.info(
        f"Location filter: kept {stats['local_jobs']}/{stats['total_jobs']} jobs "
        f"({stats['local_percentage']:.1f}% local)"
    )

    return df_local, df_excluded, stats
