# Copyright (c) 2025 Michelle Pellon. All rights reserved.

"""Data aggregator for market-level analysis with role-based support.

This module aggregates job search results by market and role, comparing actual
market compensation data against configured paybands.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from wagescope.market_analysis.config_loader import Config, Market, Payband, PayType, Role
from wagescope.market_analysis.logger import log_market_summary
from wagescope.market_analysis.results import LocationResult

# Salary outlier detection constants
IQR_MULTIPLIER = 1.5  # Standard IQR multiplier for outlier detection
QUANTILE_LOWER = 0.25  # First quartile
QUANTILE_UPPER = 0.75  # Third quartile

# Salary bounds for outlier removal (annual values in USD)
HOURLY_SALARY_MIN_ANNUAL = 31_000  # ~$15/hour minimum
HOURLY_SALARY_MAX_ANNUAL = 125_000  # ~$60/hour maximum
SALARIED_MIN_ANNUAL = 40_000  # Minimum salaried position
SALARIED_MAX_ANNUAL = 300_000  # Maximum salaried position
DEFAULT_SALARY_MIN_ANNUAL = 20_000  # Absolute minimum for any role
DEFAULT_SALARY_MAX_ANNUAL = 500_000  # Absolute maximum for any role


@dataclass
class RoleMarketData:
    """Aggregated data for a specific role in a market.

    This dataclass combines job search results for a specific role across all
    locations within a market, providing statistical summaries and payband
    comparisons for compensation analysis.

    Attributes:
        market_name: Name of the market
        role: Role definition
        payband: Configured payband for this role in this market
        total_locations: Total number of centers in this market
        successful_locations: Number of centers with successful searches
        total_jobs: Total number of jobs found
        jobs_with_salary: Number of jobs with salary information
        salary_data: DataFrame containing cleaned, annualized salary data
        has_sufficient_data: Whether sample size meets minimum threshold
    """

    market_name: str
    role: Role
    payband: Payband | None
    total_locations: int
    successful_locations: int
    total_jobs: int
    jobs_with_salary: int
    salary_data: pd.DataFrame
    has_sufficient_data: bool

    @property
    def median_salary(self) -> float | None:
        """Get median salary if data available.

        Returns:
            Median annual salary or None if no salary data available.
        """
        if not self.salary_data.empty:
            return self.salary_data["salary"].median()
        return None

    def get_percentile(self, percentile: int) -> float | None:
        """Get salary at specific percentile.

        Calculates the salary value at the specified percentile using linear
        interpolation between data points.

        Args:
            percentile: Percentile to calculate (0-100)

        Returns:
            Salary at specified percentile or None if no data available.
        """
        if not self.salary_data.empty:
            return self.salary_data["salary"].quantile(percentile / 100)
        return None

    def is_within_payband(self, percentile: int = 50) -> bool | None:
        """Check if market salary is within configured payband.

        Compares the market salary at a specified percentile (default median)
        against the configured payband range. Both values are annualized for
        comparison.

        Args:
            percentile: Percentile to compare (default: 50 for median)

        Returns:
            True if salary falls within payband range [min, max].
            False if salary falls outside payband range.
            None if no salary data or no payband configured.
        """
        if not self.payband or self.salary_data.empty:
            return None

        salary = self.get_percentile(percentile)
        if salary is None:
            return None

        # Convert payband to annual if needed
        payband_min = self._annualize_pay(self.payband.min, self.payband.pay_type)
        payband_max = self._annualize_pay(self.payband.max, self.payband.pay_type)

        return payband_min <= salary <= payband_max

    def _annualize_pay(self, amount: float, pay_type: PayType) -> float:
        """Convert pay amount to annual salary.

        Converts hourly rates to annual equivalents assuming standard full-time
        employment (40 hours/week, 52 weeks/year = 2080 hours/year).

        Args:
            amount: Pay amount to convert
            pay_type: Type of pay (hourly or salary)

        Returns:
            Annualized salary amount. Hourly rates are multiplied by 2080.
            Salaried amounts are returned unchanged.
        """
        if pay_type == PayType.HOURLY:
            return amount * 2080  # 40 hours/week * 52 weeks
        return amount  # Already annual


@dataclass
class MarketData:
    """Aggregated data for a market (backward compatibility).

    This dataclass provides a market-level view aggregated across all roles,
    maintaining backward compatibility with single-role configurations while
    supporting multi-role analysis through the role_data dictionary.

    Attributes:
        market_name: Name of the market
        total_locations: Total number of centers in this market
        successful_locations: Number of centers with successful searches
        total_jobs: Total jobs found across all roles
        jobs_with_salary: Total jobs with salary data across all roles
        salary_data: Combined DataFrame with all salary data from all roles
        has_sufficient_data: Whether any role has sufficient data
        role_data: Dictionary mapping role IDs to RoleMarketData objects
    """

    market_name: str
    total_locations: int
    successful_locations: int
    total_jobs: int
    jobs_with_salary: int
    salary_data: pd.DataFrame
    has_sufficient_data: bool
    role_data: dict[str, RoleMarketData] | None = None

    @classmethod
    def from_role_data(cls, market_name: str, role_data: dict[str, RoleMarketData]) -> "MarketData":
        """Create MarketData from role-specific data.

        Aggregates multiple RoleMarketData objects into a single MarketData
        object, combining statistics and salary data across all roles.

        Args:
            market_name: Name of the market
            role_data: Dictionary mapping role IDs to RoleMarketData objects

        Returns:
            MarketData instance with aggregated statistics from all roles.
        """
        # Aggregate across all roles
        total_locations = max((r.total_locations for r in role_data.values()), default=0)
        successful_locations = max((r.successful_locations for r in role_data.values()), default=0)
        total_jobs = sum(r.total_jobs for r in role_data.values())
        jobs_with_salary = sum(r.jobs_with_salary for r in role_data.values())

        # Combine all salary data
        salary_dfs = [r.salary_data for r in role_data.values() if not r.salary_data.empty]
        combined_salary_data = pd.concat(salary_dfs, ignore_index=True) if salary_dfs else pd.DataFrame()

        # Has sufficient data if any role has sufficient data
        has_sufficient_data = any(r.has_sufficient_data for r in role_data.values())

        return cls(
            market_name=market_name,
            total_locations=total_locations,
            successful_locations=successful_locations,
            total_jobs=total_jobs,
            jobs_with_salary=jobs_with_salary,
            salary_data=combined_salary_data,
            has_sufficient_data=has_sufficient_data,
            role_data=role_data,
        )


class DataAggregator:
    """Aggregates location results by market and role.

    This class processes raw job search results from multiple locations,
    cleaning and aggregating salary data to produce market-level and role-level
    statistics. It handles data normalization, outlier removal using IQR method,
    and statistical analysis for compensation comparison.

    The aggregator supports both role-based and market-based aggregation,
    enabling analysis of individual roles or combined market views.
    """

    def __init__(self, config: Config | None, logger: logging.Logger, min_sample_size: int = 100):
        """Initialize data aggregator.

        Args:
            config: Configuration with role and market definitions. May be None
                when the aggregator is used only for config-independent operations
                such as extract_salary_data.
            logger: Logger instance for progress tracking
            min_sample_size: Minimum number of jobs with salary data required
                for a market/role combination to be considered sufficient for
                statistical analysis (default: 100)
        """
        self.config = config
        self.logger = logger
        self.min_sample_size = min_sample_size

    def extract_salary_data(self, df: pd.DataFrame, role: Role | None = None) -> pd.DataFrame:
        """Extract and clean salary data from jobs dataframe.

        Processes raw job data to extract clean, annualized salary values.
        The process includes:
        1. Filter to jobs with salary information
        2. Calculate midpoint of salary ranges
        3. Annualize based on payment interval
        4. Remove statistical outliers using IQR method
        5. Apply role-specific bounds

        Args:
            df: Jobs DataFrame with columns: min_amount, max_amount, interval
            role: Optional role for pay-type-specific processing and bounds

        Returns:
            DataFrame with cleaned salary data. Contains all original columns
            plus a 'salary' column with annualized values. Rows without valid
            salary data or identified as outliers are removed.

        Note:
            Uses vectorized operations for performance on large datasets.
        """
        # Filter for jobs with salary data
        salary_mask = df["min_amount"].notna() | df["max_amount"].notna()
        salary_df = df[salary_mask].copy()

        if salary_df.empty:
            return salary_df

        # Calculate average salary for each job (midpoint of range) using vectorized operations
        min_amt = salary_df["min_amount"].fillna(0)
        max_amt = salary_df["max_amount"].fillna(0)

        # Use numpy.where for conditional logic (much faster than apply)
        salary_df["salary"] = np.where(
            (min_amt > 0) & (max_amt > 0), (min_amt + max_amt) / 2, np.where(min_amt > 0, min_amt, max_amt)
        )

        # Remove invalid salaries
        salary_df = salary_df[salary_df["salary"] > 0]

        # Ensure all salaries are annualized
        salary_df = self._annualize_salaries(salary_df, role)

        # Remove outliers (using IQR method)
        salary_df = self._remove_outliers(salary_df, role)

        return salary_df

    def _annualize_salaries(self, df: pd.DataFrame, role: Role | None = None) -> pd.DataFrame:
        """Ensure all salaries are annualized.

        Converts all salary values to annual equivalents based on the payment
        interval. Applies standard conversion factors and includes special
        handling for hourly rates that may not be properly labeled.

        Conversion factors:
        - hourly: multiply by 2080 (40 hours/week * 52 weeks)
        - weekly: multiply by 52
        - monthly: multiply by 12
        - yearly: no conversion (already annual)

        Args:
            df: DataFrame with 'salary' and 'interval' columns
            role: Optional role for pay type context to handle edge cases

        Returns:
            DataFrame with all salary values converted to annual equivalents.

        Note:
            Includes heuristic to catch unlabeled hourly rates (values < $500)
            when role pay type is hourly.
        """
        df = df.copy()

        # Define conversion factors
        conversions = {
            "hourly": 2080,  # 40 hours/week * 52 weeks
            "weekly": 52,
            "monthly": 12,
            "yearly": 1,
        }

        # Apply conversions based on interval
        for interval, factor in conversions.items():
            mask = df["interval"] == interval
            if mask.any():
                df.loc[mask, "salary"] *= factor

        # If role specified and hourly, ensure hourly rates are annualized
        if role and role.pay_type == PayType.HOURLY:
            # Ensure any remaining hourly rates are converted
            hourly_mask = df["salary"] < 500  # Likely hourly if under $500
            if hourly_mask.any():
                df.loc[hourly_mask, "salary"] *= 2080

        return df

    def _aggregate_market_payband(self, market: Market, role_id: str) -> Payband | None:
        """Aggregate center-level paybands to market level.

        Creates a market-level payband by combining center-level paybands.
        First attempts to use a direct market-level payband (for backward
        compatibility), then aggregates from center-level paybands if needed.

        The aggregation uses conservative bounds:
        - Minimum: lowest min across all centers
        - Maximum: highest max across all centers

        Args:
            market: Market configuration containing centers
            role_id: ID of the role to aggregate paybands for

        Returns:
            Aggregated Payband with min/max bounds encompassing all centers,
            or None if no paybands are defined at either market or center level.
        """
        # Try market-level payband first (for backward compatibility)
        market_payband = market.get_payband(role_id)
        if market_payband:
            return market_payband

        # Aggregate from center-level paybands
        center_paybands = []
        for center in market.centers:
            if hasattr(center, "get_payband"):
                center_payband = center.get_payband(role_id)
                if center_payband:
                    center_paybands.append(center_payband)

        if not center_paybands:
            return None

        # Aggregate: use min of mins and max of maxs
        min_values = [pb.min for pb in center_paybands]
        max_values = [pb.max for pb in center_paybands]

        # Use the first payband as template for other fields
        template = center_paybands[0]

        from wagescope.market_analysis.config_loader import Payband

        return Payband(
            min=min(min_values),
            max=max(max_values),
            currency=template.currency,
            unit=template.unit,
            pay_type=template.pay_type,
        )

    def _remove_outliers(
        self, df: pd.DataFrame, role: Role | None = None, iqr_multiplier: float = IQR_MULTIPLIER
    ) -> pd.DataFrame:
        """Remove salary outliers using IQR method.

        Applies the Interquartile Range (IQR) method to identify and remove
        statistical outliers from salary data. The IQR method calculates:
        - Q1: 25th percentile
        - Q3: 75th percentile
        - IQR: Q3 - Q1
        - Lower bound: Q1 - (multiplier * IQR)
        - Upper bound: Q3 + (multiplier * IQR)

        Additionally applies role-specific absolute bounds to filter obviously
        invalid data (e.g., $1/year salaries, unrealistic maximums).

        Args:
            df: DataFrame with 'salary' column containing annual values
            role: Optional role for context-specific bounds
            iqr_multiplier: Multiplier for IQR (default: 1.5 for standard
                outlier detection, corresponding to approximately 99.3%
                coverage for normal distributions)

        Returns:
            DataFrame with outliers removed. Returns original DataFrame if
            fewer than 4 data points (IQR calculation requires at least 4).

        Note:
            Absolute bounds applied:
            - Hourly roles: $31,000 - $125,000 annual (~$15-60/hour)
            - Salaried roles: $40,000 - $300,000 annual
            - Default: $20,000 - $500,000 annual
        """
        if len(df) < 4:  # Need at least 4 points for IQR
            return df

        q1 = df["salary"].quantile(QUANTILE_LOWER)
        q3 = df["salary"].quantile(QUANTILE_UPPER)
        iqr = q3 - q1

        lower_bound = q1 - (iqr_multiplier * iqr)
        upper_bound = q3 + (iqr_multiplier * iqr)

        # Adjust bounds based on role if provided
        if role:
            if role.pay_type == PayType.HOURLY:
                # Hourly roles typically $15-60/hour annualized
                lower_bound = max(lower_bound, HOURLY_SALARY_MIN_ANNUAL)
                upper_bound = min(upper_bound, HOURLY_SALARY_MAX_ANNUAL)
            else:
                # Salaried roles
                lower_bound = max(lower_bound, SALARIED_MIN_ANNUAL)
                upper_bound = min(upper_bound, SALARIED_MAX_ANNUAL)
        else:
            # Default reasonable bounds
            lower_bound = max(lower_bound, DEFAULT_SALARY_MIN_ANNUAL)
            upper_bound = min(upper_bound, DEFAULT_SALARY_MAX_ANNUAL)

        return df[(df["salary"] >= lower_bound) & (df["salary"] <= upper_bound)]

    def aggregate_role_market(
        self, market: Market, role: Role, location_results: list[LocationResult]
    ) -> RoleMarketData:
        """Aggregate data for a specific role in a market.

        Combines job search results from multiple locations within a market
        for a specific role, producing statistical summaries and payband
        comparisons. This is the primary aggregation method for role-based
        analysis.

        The process:
        1. Filter results to specified role
        2. Aggregate payband from market/center configurations
        3. Combine job DataFrames from all locations
        4. Remove duplicate jobs (by URL)
        5. Extract and clean salary data
        6. Calculate summary statistics
        7. Compare against configured payband

        Args:
            market: Market configuration with centers and paybands
            role: Role to aggregate data for
            location_results: List of location search results, may include
                multiple roles (will be filtered to specified role)

        Returns:
            RoleMarketData with aggregated statistics, cleaned salary data,
            and payband comparison. Returns empty result if no successful
            searches found for this role.
        """
        # Filter results for this role
        role_results = [r for r in location_results if r.role.id == role.id]

        # Count locations
        total_locations = len(role_results)
        successful_locations = sum(1 for r in role_results if r.success)

        # Aggregate paybands from centers in this market for this role
        payband = self._aggregate_market_payband(market, role.id)

        # Combine all job dataframes
        job_dfs = [r.jobs_df for r in role_results if r.success and r.jobs_df is not None]

        if not job_dfs:
            # No data for this role/market
            return RoleMarketData(
                market_name=market.name,
                role=role,
                payband=payband,
                total_locations=total_locations,
                successful_locations=successful_locations,
                total_jobs=0,
                jobs_with_salary=0,
                salary_data=pd.DataFrame(),
                has_sufficient_data=False,
            )

        # Concatenate all job data
        combined_df = pd.concat(job_dfs, ignore_index=True)

        # Remove duplicates based on job URL
        if "job_url" in combined_df.columns:
            combined_df = combined_df.drop_duplicates(subset=["job_url"])

        # Extract salary data with role context
        salary_df = self.extract_salary_data(combined_df, role)

        # Determine if we have sufficient data
        has_sufficient_data = len(salary_df) >= self.min_sample_size

        # Create role market data
        role_data = RoleMarketData(
            market_name=market.name,
            role=role,
            payband=payband,
            total_locations=total_locations,
            successful_locations=successful_locations,
            total_jobs=len(combined_df),
            jobs_with_salary=len(salary_df),
            salary_data=salary_df,
            has_sufficient_data=has_sufficient_data,
        )

        # Log role market summary
        self.logger.info(
            f"Market '{market.name}' - Role '{role.name}': "
            f"{successful_locations} locations, {role_data.total_jobs} jobs, "
            f"{role_data.jobs_with_salary} with salary"
        )

        if has_sufficient_data and payband:
            within_band = role_data.is_within_payband()
            if within_band is not None:
                status = "within" if within_band else "outside"
                self.logger.info(
                    f"  Median salary ${role_data.median_salary:,.0f} is {status} "
                    f"payband ${payband.min:,.0f}-${payband.max:,.0f}"
                )

        return role_data

    def aggregate_market(self, market_name: str, location_results: list[LocationResult]) -> MarketData:
        """Aggregate data for a single market across all roles.

        Creates a complete market analysis by aggregating data for all roles
        configured for this market. Produces both role-specific statistics
        (via RoleMarketData) and combined market-level statistics.

        Args:
            market_name: Name of the market to aggregate
            location_results: List of location search results from all centers
                and roles in this market

        Returns:
            MarketData with market-level aggregation and dictionary of
            role-specific data.

        Raises:
            ValueError: If the market is not found in the configuration.
        """
        if self.config is None:
            raise ValueError("Configuration is required for market aggregation")

        # Find market configuration
        market = None
        for m in self.config.all_markets:
            if m.name == market_name:
                market = m
                break

        if not market:
            raise ValueError(f"Market not found in configuration: {market_name}")

        # Aggregate by role
        role_data = {}
        for role in self.config.roles:
            # Check if any center in this market has a payband for this role
            has_role_payband = any(
                hasattr(center, "get_payband") and center.get_payband(role.id) for center in market.centers
            )
            if has_role_payband or market.get_payband(role.id):
                role_market_data = self.aggregate_role_market(market, role, location_results)
                role_data[role.id] = role_market_data

        # Create combined market data
        market_data = MarketData.from_role_data(market_name, role_data)

        # Log market summary
        log_market_summary(
            self.logger,
            market_name,
            market_data.successful_locations,
            market_data.total_jobs,
            market_data.jobs_with_salary,
            market_data.has_sufficient_data,
        )

        return market_data

    def aggregate_all_markets(self, market_results: dict[str, list[LocationResult]]) -> dict[str, MarketData]:
        """Aggregate data for all markets.

        Batch processes multiple markets, producing complete market analysis
        for each.

        Args:
            market_results: Dictionary mapping market names to lists of
                LocationResult objects from that market

        Returns:
            Dictionary mapping market names to MarketData objects with
            complete aggregation and statistics.
        """
        aggregated_markets = {}

        for market_name, location_results in market_results.items():
            market_data = self.aggregate_market(market_name, location_results)
            aggregated_markets[market_name] = market_data

        return aggregated_markets

    def get_role_comparison(self, role_id: str, aggregated_markets: dict[str, MarketData]) -> pd.DataFrame:
        """Compare a specific role across all markets.

        Creates a comparison table showing how a single role performs across
        multiple markets, including salary statistics and payband compliance.

        Args:
            role_id: ID of the role to compare (e.g., 'rbt', 'bcba')
            aggregated_markets: Dictionary of market names to MarketData
                objects with role-level data

        Returns:
            DataFrame with one row per market containing:
            - Market name
            - Jobs found and jobs with salary
            - Salary percentiles (25th, 50th/median, 75th)
            - Payband min/max (if configured)
            - Payband compliance status (if applicable)
            - Data sufficiency indicator

            Empty DataFrame if no markets have data for this role.
        """
        comparison_data = []

        for market_name, market_data in aggregated_markets.items():
            if market_data.role_data and role_id in market_data.role_data:
                role_data = market_data.role_data[role_id]

                row = {
                    "Market": market_name,
                    "Jobs Found": role_data.total_jobs,
                    "Jobs with Salary": role_data.jobs_with_salary,
                    "Median Salary": role_data.median_salary,
                    "25th Percentile": role_data.get_percentile(25),
                    "75th Percentile": role_data.get_percentile(75),
                    "Has Sufficient Data": role_data.has_sufficient_data,
                }

                if role_data.payband:
                    row["Payband Min"] = role_data.payband.min
                    row["Payband Max"] = role_data.payband.max
                    row["Within Payband"] = role_data.is_within_payband()

                comparison_data.append(row)

        return pd.DataFrame(comparison_data)
