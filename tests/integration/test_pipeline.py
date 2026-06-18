# ABOUTME: Integration test for the market-analysis pipeline over captured real data.
# ABOUTME: Exercises filter -> aggregate -> annualize -> statistics without network.

import logging

import pandas as pd
import pytest

from wagescope.market_analysis.data_aggregator import DataAggregator
from wagescope.market_analysis.location_filter import LocationFilter, filter_jobs_by_location
from wagescope.market_analysis.results import LocationResult
from wagescope.market_analysis.statistics_calculator import StatisticsCalculator

PLAUSIBLE_ANNUAL = (10_000, 400_000)


def test_filter_aggregate_statistics(houston_jobs_df, bcba_role):
    """Real Houston BCBA jobs flow through filter, annualization, and statistics."""
    logger = logging.getLogger("test")

    # 1. Location filter: every fixture row is a real Houston-area posting.
    local, _, filter_stats = filter_jobs_by_location(houston_jobs_df, LocationFilter("Houston", "TX", 25))
    assert filter_stats["total_jobs"] == len(houston_jobs_df)
    assert len(local) >= 1

    # 2. Aggregate + annualize. Mixed hourly/yearly intervals must come out annual.
    aggregator = DataAggregator(config=None, logger=logger, min_sample_size=5)
    salary_df = aggregator.extract_salary_data(local, role=bcba_role)
    assert not salary_df.empty
    assert "salary" in salary_df.columns
    # Annualization sanity: no raw hourly rates ($/hr) survive as the salary value.
    assert salary_df["salary"].min() >= PLAUSIBLE_ANNUAL[0]
    assert salary_df["salary"].max() <= PLAUSIBLE_ANNUAL[1]

    # 3. Statistics on the annualized salaries.
    stats = StatisticsCalculator(min_sample_size=5).calculate_statistics(salary_df)
    assert stats is not None
    assert stats.sample_size == len(salary_df)
    assert PLAUSIBLE_ANNUAL[0] <= stats.mean <= PLAUSIBLE_ANNUAL[1]
    assert PLAUSIBLE_ANNUAL[0] <= stats.median <= PLAUSIBLE_ANNUAL[1]
    assert stats.min_value <= stats.median <= stats.max_value


def test_aggregate_market_over_real_results(houston_jobs_df, houston_config, bcba_role):
    """A LocationResult of real jobs aggregates into MarketData for the configured market."""
    center = houston_config.regions[0].markets[0].centers[0]
    salary_count = int(houston_jobs_df["min_amount"].notna().sum())
    result = LocationResult(
        center=center,
        role=bcba_role,
        success=True,
        jobs_df=houston_jobs_df,
        jobs_found=len(houston_jobs_df),
        jobs_with_salary=salary_count,
        market_name="Houston",
        region_name="Texas",
    )

    aggregator = DataAggregator(config=houston_config, logger=logging.getLogger("test"), min_sample_size=5)
    market_data = aggregator.aggregate_market("Houston", [result])

    assert market_data.market_name == "Houston"
    assert "bcba" in market_data.role_data
    assert market_data.total_jobs >= 1


def test_aggregate_unknown_market_raises(houston_config):
    """Aggregating a market absent from the config is a clear error."""
    aggregator = DataAggregator(config=houston_config, logger=logging.getLogger("test"))
    with pytest.raises(ValueError, match="Market not found"):
        aggregator.aggregate_market("Atlantis", [])


def test_empty_input_is_handled(bcba_role):
    """The pipeline degrades gracefully on an empty job set."""
    aggregator = DataAggregator(config=None, logger=logging.getLogger("test"), min_sample_size=5)
    empty = pd.DataFrame({"location": [], "min_amount": [], "max_amount": [], "interval": []})
    salary_df = aggregator.extract_salary_data(empty)
    assert salary_df.empty
    assert StatisticsCalculator().calculate_statistics(salary_df) is None
