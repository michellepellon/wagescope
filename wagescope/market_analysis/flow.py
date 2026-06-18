# Copyright (c) 2025 Michelle Pellon. All rights reserved.

"""Prefect flow for market-analysis compensation studies.

This module is the entry point for the market-analysis pipeline. It searches
job boards for each configured role at each center, aggregates the salary data
by market, and writes reports. Concurrency is handled by Prefect's task runner;
the configured ``search.batch_size`` sets the worker count.

Job-board load is additionally capped workspace-wide by the ``job-boards``
global concurrency limit (server-enforced). Create it once with::

    prefect gcl create job-boards --limit 4
"""

from __future__ import annotations

import logging
import sys
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd
from prefect import flow, task, unmapped
from prefect.concurrency.sync import concurrency
from prefect.task_runners import ThreadPoolTaskRunner

from wagescope import scrape_listings
from wagescope.market_analysis.config_loader import Config, load_config, validate_config
from wagescope.market_analysis.data_aggregator import DataAggregator
from wagescope.market_analysis.location_filter import LocationFilter, filter_jobs_by_location
from wagescope.market_analysis.logger import configure_logging, log_execution_summary, log_failure, log_success
from wagescope.market_analysis.report_generator import ReportGenerator
from wagescope.market_analysis.results import LocationResult, RoleSearchTask


@task(name="search-location")
def search_location(
    search_task: RoleSearchTask,
    config: Config,
    logger: logging.Logger,
    output_dir: str,
) -> LocationResult:
    """Search jobs for a specific role at a specific center.

    Searches every configured term for the role across LinkedIn and Indeed,
    combines and de-duplicates results, applies title filtering for specific
    roles (e.g. BCBA) and location filtering to enforce the search radius, then
    annotates each row with location/role metadata.

    Args:
        search_task: The role and center to search.
        config: Loaded configuration providing search radius and result limits.
        logger: Logger for progress and per-location success/failure reporting.
        output_dir: Directory to write the raw per-search CSV into.

    Returns:
        LocationResult with the filtered jobs DataFrame on success, or an error
        message on failure.
    """
    role = search_task.role
    center = search_task.center
    try:
        logger.debug(f"Searching {center.name} ({center.zip_code}) for role: {role.name}")

        if not role.search_terms:
            logger.error(f"No search terms configured for role {role.name} at {center.name}")
            return LocationResult(
                center=center,
                role=role,
                success=False,
                error=f"No search terms configured for role {role.name}",
                market_name=search_task.market_name,
                region_name=search_task.region_name,
            )

        logger.info(
            f"Using {len(role.search_terms)} search terms for {center.name}: {', '.join(role.search_terms[:2])}..."
        )

        # Search every term and combine results
        all_dfs = []
        for search_term in role.search_terms:
            try:
                # Cap concurrent job-board scrapes workspace-wide. Server-enforced;
                # with strict=False a missing limit is a no-op, so this is safe
                # before `prefect gcl create job-boards --limit N` is run.
                with concurrency("job-boards"):
                    df_term = scrape_listings(
                        site_name=["linkedin", "indeed"],
                        search_term=search_term,
                        location=center.search_location,
                        distance=config.search.radius_miles,
                        results_wanted=config.search.results_per_location,
                        is_remote=False,  # Only include jobs within the specified radius
                        linkedin_fetch_description=True,  # Fetch full job details from LinkedIn
                    )
                if not df_term.empty:
                    df_term["search_term_used"] = search_term
                    all_dfs.append(df_term)
            except Exception as e:
                logger.error(f"Error searching for '{search_term}': {e}")
                logger.error(f"Traceback: {traceback.format_exc()}")
                continue

        # Combine and de-duplicate by job URL
        if all_dfs:
            df = pd.concat(all_dfs, ignore_index=True)
            df = df.drop_duplicates(subset=["job_url"], keep="first")
        else:
            df = pd.DataFrame()

        if df.empty:
            return LocationResult(
                center=center,
                role=role,
                success=False,
                error="No jobs found",
                market_name=search_task.market_name,
                region_name=search_task.region_name,
            )

        # Title filtering for BCBA roles
        if role.id == "bcba" or "bcba" in role.name.lower():
            original_title_count = len(df)
            excluded_keywords = [
                "teacher",
                "specialist",
                "technician",
                "tech",
                "nurse",
                "rn",
                "therapist",
            ]
            title_mask = ~df["title"].str.lower().str.contains(
                "|".join(excluded_keywords), case=False, na=False, regex=True
            )
            df = df[title_mask].copy()
            excluded_count = original_title_count - len(df)
            if excluded_count > 0:
                logger.info(
                    f"Title filtering for BCBA role at {center.name}: "
                    f"excluded {excluded_count} jobs with unwanted titles "
                    f"({excluded_count / original_title_count * 100:.1f}% filtered)"
                )

        # Location filtering to remove remote/distant jobs
        original_count = len(df)
        if len(df) > 0:
            location_filter = LocationFilter(
                center_city=center.city,
                center_state=center.state,
                radius_miles=config.search.radius_miles,
            )
            df_filtered, df_excluded, filter_stats = filter_jobs_by_location(df, location_filter)
            logger.debug(f"Location filtering for {center.name}:")
            logger.debug(f"  - Original jobs: {original_count}")
            logger.debug(f"  - Local jobs: {len(df_filtered)} ({filter_stats['local_percentage']:.1f}%)")
            logger.debug(
                f"  - Excluded (remote/distant): {len(df_excluded)} ({filter_stats['excluded_percentage']:.1f}%)"
            )
            df = df_filtered

        # Count jobs with salary data (after filtering)
        salary_mask = df["min_amount"].notna() | df["max_amount"].notna()
        jobs_with_salary = int(salary_mask.sum())

        # Annotate with location and role metadata
        df["search_location"] = center.name
        df["search_zip"] = center.zip_code
        df["search_code"] = center.code
        df["market"] = search_task.market_name
        df["region"] = search_task.region_name
        df["role_id"] = role.id
        df["role_name"] = role.name
        df["role_pay_type"] = role.pay_type.value

        # Save raw data for debugging
        if output_dir:
            raw_file = Path(output_dir) / f"raw_jobs_{center.code}_{role.id}.csv"
            df.to_csv(raw_file, index=False)
            logger.debug(f"Saved raw job data to {raw_file}")

        log_success(logger, center.name, center.zip_code, len(df), jobs_with_salary)

        return LocationResult(
            center=center,
            role=role,
            success=True,
            jobs_df=df,
            jobs_found=len(df),
            jobs_with_salary=jobs_with_salary,
            market_name=search_task.market_name,
            region_name=search_task.region_name,
        )

    except Exception as e:
        error_msg = str(e)
        log_failure(logger, center.name, center.zip_code, error_msg)
        return LocationResult(
            center=center,
            role=role,
            success=False,
            error=error_msg,
            market_name=search_task.market_name,
            region_name=search_task.region_name,
        )


def _build_search_tasks(config: Config, role_id: str | None = None) -> list[RoleSearchTask]:
    """Build the list of role/center searches to run.

    Includes a role at a center only when a payband is defined for that role at
    the center or its market. When ``role_id`` is given, only that role is built.

    Args:
        config: Loaded configuration.
        role_id: Optional role to restrict the task list to.

    Returns:
        List of RoleSearchTask work items.
    """
    tasks: list[RoleSearchTask] = []
    for region in config.regions:
        for market in region.markets:
            for center in market.centers:
                for role in config.roles:
                    if role_id and role.id != role_id:
                        continue
                    if center.get_payband(role.id) or market.get_payband(role.id):
                        tasks.append(
                            RoleSearchTask(
                                role=role,
                                center=center,
                                market_name=market.name,
                                region_name=region.name,
                            )
                        )
    return tasks


@flow(name="wagescope-market-analysis")
def market_analysis(
    config_path: str,
    output_dir: str | None = None,
    role: str | None = None,
    min_sample: int = 100,
    dry_run: bool = False,
    verbose: bool = False,
) -> list[Path]:
    """Run a market-analysis compensation study.

    Loads configuration, searches every configured role/center, aggregates
    salary data by market, and writes reports. Searches run concurrently via
    the flow's task runner.

    Args:
        config_path: Path to the YAML configuration file.
        output_dir: Output directory for results (default: date-stamped).
        role: Analyze a single role by ID; omit to analyze all roles.
        min_sample: Minimum sample size for a market to be "sufficient".
        dry_run: Validate configuration and return without searching.
        verbose: Enable verbose logging.

    Returns:
        List of generated output file paths (empty for a dry run).

    Raises:
        ValueError: If ``role`` is given but not found in the configuration.
    """
    print(f"Loading configuration from: {config_path}")
    config = load_config(config_path)

    warnings = validate_config(config)
    if warnings:
        print("\nConfiguration warnings:")
        for warning in warnings:
            print(f"  - {warning}")

    print("\nConfiguration loaded:")
    print(f"  Version: {config.meta.version}")
    print(f"  Roles: {len(config.roles)}")
    for cfg_role in config.roles:
        print(f"    - {cfg_role.id}: {cfg_role.name} ({cfg_role.pay_type.value})")
    print(f"  Markets: {len(config.all_markets)}")
    print(f"  Total Centers: {config.total_locations}")
    print(f"  Search Radius: {config.search.radius_miles} miles")
    print(f"  Results per Location: {config.search.results_per_location}")
    print(f"  Batch Size: {config.search.batch_size}")

    if dry_run:
        print("\nDry run complete. Configuration is valid.")
        return []

    # Resolve role and output directory
    selected_role = config.get_role(role) if role else None
    if role and not selected_role:
        raise ValueError(f"Role '{role}' not found in configuration")

    if output_dir:
        out_dir = Path(output_dir)
    else:
        date_str = datetime.now().strftime("%Y-%m-%d")
        if selected_role:
            role_safe = selected_role.name.replace(" ", "_").replace("/", "-")
            out_dir = Path(f"{date_str}_{role_safe}_Analysis")
        else:
            out_dir = Path(f"{date_str}_Market_Analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {out_dir}")

    configure_logging(out_dir, verbose)
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info(
        f"Starting market analysis for role: {selected_role.name}"
        if selected_role
        else f"Starting market analysis for {len(config.roles)} roles"
    )
    logger.info("=" * 60)

    # Fan out the searches
    search_tasks = _build_search_tasks(config, role_id=role)
    logger.info(f"Total search tasks: {len(search_tasks)}")
    logger.info("Starting job searches...")
    futures = search_location.map(
        search_tasks,
        config=unmapped(config),
        logger=unmapped(logger),
        output_dir=unmapped(str(out_dir)),
    )
    results = [future.result() for future in futures]

    # Group results by market
    market_results: dict[str, list[LocationResult]] = {}
    for result in results:
        market_results.setdefault(result.market_name, []).append(result)

    # Aggregate
    logger.info("Aggregating market data...")
    aggregator = DataAggregator(config, logger, min_sample)
    aggregated_markets = aggregator.aggregate_all_markets(market_results)

    # Reports
    logger.info("Generating reports...")
    report_title = f"{selected_role.name} Market Analysis" if selected_role else "Multi-Role Market Analysis"
    report_gen = ReportGenerator(out_dir, report_title, logger, market_results)
    generated_files = report_gen.generate_all_reports(aggregated_markets)

    # Role-comparison CSVs (multi-role runs only)
    if not selected_role and len(config.roles) > 1:
        for cfg_role in config.roles:
            comparison_df = aggregator.get_role_comparison(cfg_role.id, aggregated_markets)
            if not comparison_df.empty:
                comparison_file = out_dir / f"role_comparison_{cfg_role.id}.csv"
                comparison_df.to_csv(comparison_file, index=False)
                generated_files.append(comparison_file)
                logger.info(f"Generated role comparison: {comparison_file}")

    # Summary
    total_jobs = sum(r.jobs_found for r in results)
    jobs_with_salary = sum(r.jobs_with_salary for r in results)
    successful = sum(1 for r in results if r.success)
    unique_centers = len({r.center.code for r in results})
    markets_with_data = sum(1 for m in aggregated_markets.values() if m.has_sufficient_data)

    log_execution_summary(
        logger,
        total_locations=unique_centers,
        successful_locations=unique_centers,
        total_jobs=total_jobs,
        jobs_with_salary=jobs_with_salary,
        markets_with_data=markets_with_data,
        total_markets=len(aggregated_markets),
        elapsed_time=0.0,
    )

    logger.info("=" * 60)
    logger.info("ANALYSIS COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Search Tasks: {successful}/{len(results)} successful")
    logger.info(f"Total Jobs Found: {total_jobs:,}")
    logger.info(f"Jobs with Salary: {jobs_with_salary:,}")
    logger.info(f"Markets with Data: {markets_with_data}/{len(aggregated_markets)}")
    logger.info(f"Reports Generated: {len(generated_files)}")
    logger.info(f"Output Directory: {out_dir}")

    return generated_files


def main() -> int:
    """Run the market-analysis flow from the command line.

    Usage: ``python -m wagescope.market_analysis.flow <config.yaml> [output_dir]``

    The configured ``search.batch_size`` sets the task runner's worker count.

    Returns:
        Process exit code (0 on success, 1 on error).
    """
    if len(sys.argv) < 2:
        print("Usage: python -m wagescope.market_analysis.flow <config.yaml> [output_dir]")
        return 1

    config_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None

    try:
        batch_size = load_config(config_path).search.batch_size
    except Exception as e:
        print(f"Error: {e}")
        return 1

    # Prefect's ThreadPoolTaskRunner infers an unbound generic (Never) at
    # construction, which with_options' TaskRunner[PrefectFuture[Any]] signature
    # cannot accept — a stub-level generics limitation, not a real mismatch.
    market_analysis.with_options(task_runner=ThreadPoolTaskRunner(max_workers=batch_size))(  # type: ignore[arg-type]
        config_path=config_path, output_dir=output_dir
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
