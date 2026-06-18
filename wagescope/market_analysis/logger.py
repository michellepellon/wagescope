# Copyright (c) 2025 Michelle Pellon. All rights reserved.

"""Logging configuration for market analysis tool.

This module follows the standard Python logging convention where library code
emits records via ``logging.getLogger(__name__)`` and the application configures
handlers, levels, and formatting. ``configure_logging`` is the single place that
attaches handlers to the top-level ``wagescope`` logger; the module-level
domain helpers emit pre-formatted messages on whatever logger they are given.
"""

import logging
import sys
from pathlib import Path


def configure_logging(output_dir: Path | None = None, verbose: bool = False) -> None:
    """Configure handlers and level for the top-level wagescope logger.

    This is the only place in the codebase that attaches handlers, formats, or
    levels. It is idempotent across runs: existing handlers are cleared before
    new ones are added.

    Args:
        output_dir: Directory to write ``execution_log.txt`` into. If None, no
            file handler is added and logging goes to stdout only.
        verbose: If True, sets the console and root level to DEBUG; otherwise INFO.
    """
    level = logging.DEBUG if verbose else logging.INFO

    root = logging.getLogger("wagescope")
    root.setLevel(level)
    root.handlers.clear()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(logging.Formatter("%(message)s"))
    root.addHandler(console_handler)

    if output_dir is not None:
        file_handler = logging.FileHandler(output_dir / "execution_log.txt")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        root.addHandler(file_handler)


def log_success(
    logger: logging.Logger,
    location_name: str,
    zip_code: str,
    jobs_found: int,
    jobs_with_salary: int,
) -> None:
    """Log a successful location search.

    Args:
        logger: Logger to emit the record on.
        location_name: Name of the location.
        zip_code: Zip code searched.
        jobs_found: Total jobs found.
        jobs_with_salary: Jobs with salary data.
    """
    message = f"SUCCESS | {location_name} ({zip_code}) - {jobs_found} jobs found, {jobs_with_salary} with salary"
    logger.info(message)


def log_failure(logger: logging.Logger, location_name: str, zip_code: str, error: str) -> None:
    """Log a failed location search.

    Args:
        logger: Logger to emit the record on.
        location_name: Name of the location.
        zip_code: Zip code searched.
        error: Error message.
    """
    message = f"ERROR | {location_name} ({zip_code}) - {error}"
    logger.error(message)


def log_market_summary(
    logger: logging.Logger,
    market_name: str,
    locations: int,
    total_jobs: int,
    jobs_with_salary: int,
    sufficient_data: bool,
) -> None:
    """Log a market summary.

    Args:
        logger: Logger to emit the record on.
        market_name: Name of the market.
        locations: Number of locations searched.
        total_jobs: Total jobs found.
        jobs_with_salary: Jobs with salary data.
        sufficient_data: Whether market has sufficient data.
    """
    status = "SUFFICIENT" if sufficient_data else "INSUFFICIENT"
    message = (
        f"Market Summary | {market_name}: {locations} locations, "
        f"{total_jobs} jobs, {jobs_with_salary} with salary - {status}"
    )
    logger.info(message)


def log_execution_summary(
    logger: logging.Logger,
    total_locations: int,
    successful_locations: int,
    total_jobs: int,
    jobs_with_salary: int,
    markets_with_data: int,
    total_markets: int,
    elapsed_time: float,
) -> None:
    """Log an execution summary banner.

    Args:
        logger: Logger to emit the records on.
        total_locations: Total locations attempted.
        successful_locations: Successful location searches.
        total_jobs: Total jobs found.
        jobs_with_salary: Jobs with salary data.
        markets_with_data: Markets with sufficient data.
        total_markets: Total markets processed.
        elapsed_time: Total execution time in seconds.
    """
    hours = int(elapsed_time // 3600)
    minutes = int((elapsed_time % 3600) // 60)
    seconds = int(elapsed_time % 60)

    logger.info("=" * 60)
    logger.info("EXECUTION SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Locations: {successful_locations}/{total_locations} successful")
    logger.info(f"Jobs Found: {total_jobs:,}")
    logger.info(f"Jobs with Salary: {jobs_with_salary:,}")
    logger.info(f"Markets with Data: {markets_with_data}/{total_markets}")
    logger.info(f"Execution Time: {hours:02d}:{minutes:02d}:{seconds:02d}")
    logger.info("=" * 60)
