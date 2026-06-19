# ABOUTME: Characterization tests for DataAggregator salary extraction and helpers.
# ABOUTME: Pin midpoint, interval annualization, IQR outlier removal, and MarketData helpers.

import logging

import pandas as pd
import pytest

from wagescope.market_analysis.config_loader import Payband, PayType, Role
from wagescope.market_analysis.data_aggregator import (
    DataAggregator,
    MarketData,
    RoleMarketData,
)


@pytest.fixture
def aggregator() -> DataAggregator:
    """Config-free aggregator with a small minimum sample size."""
    return DataAggregator(config=None, logger=logging.getLogger("test"), min_sample_size=5)


def _job_row(min_amount, max_amount, interval, location="Houston, TX"):
    """Build a single job-row dict with the columns extract_salary_data needs."""
    return {
        "min_amount": min_amount,
        "max_amount": max_amount,
        "interval": interval,
        "location": location,
    }


class TestExtractSalaryMidpoint:
    """Midpoint of the min/max range becomes the salary; missing salary drops the row."""

    def test_midpoint_of_range(self, aggregator: DataAggregator):
        df = pd.DataFrame([_job_row(70000, 90000, "yearly")])
        result = aggregator.extract_salary_data(df)
        assert result["salary"].tolist() == [80000.0]

    def test_only_min_uses_min(self, aggregator: DataAggregator):
        df = pd.DataFrame([_job_row(70000, None, "yearly")])
        assert aggregator.extract_salary_data(df)["salary"].tolist() == [70000.0]

    def test_only_max_uses_max(self, aggregator: DataAggregator):
        df = pd.DataFrame([_job_row(None, 90000, "yearly")])
        assert aggregator.extract_salary_data(df)["salary"].tolist() == [90000.0]

    def test_rows_without_salary_dropped(self, aggregator: DataAggregator):
        df = pd.DataFrame(
            [
                _job_row(70000, 90000, "yearly"),
                _job_row(None, None, "yearly"),
            ]
        )
        result = aggregator.extract_salary_data(df)
        assert len(result) == 1
        assert result["salary"].tolist() == [80000.0]


class TestAnnualization:
    """Each interval scales the midpoint salary by its documented factor."""

    @pytest.mark.parametrize(
        ("interval", "amount", "expected"),
        [
            ("hourly", 30, 30 * 2080),  # 62400
            ("weekly", 1500, 1500 * 52),  # 78000
            ("monthly", 6000, 6000 * 12),  # 72000
            ("yearly", 80000, 80000),  # unchanged
        ],
    )
    def test_interval_conversion(self, aggregator: DataAggregator, interval: str, amount: float, expected: float):
        # min == max so the midpoint equals the raw amount; single row skips IQR removal.
        df = pd.DataFrame([_job_row(amount, amount, interval)])
        result = aggregator.extract_salary_data(df)
        assert result["salary"].tolist() == [pytest.approx(float(expected))]

    def test_mixed_intervals_all_annualized(self, aggregator: DataAggregator):
        df = pd.DataFrame(
            [
                _job_row(30, 30, "hourly"),
                _job_row(6000, 6000, "monthly"),
                _job_row(80000, 80000, "yearly"),
            ]
        )
        result = aggregator.extract_salary_data(df).sort_values("salary")
        assert result["salary"].tolist() == [
            pytest.approx(62400.0),
            pytest.approx(72000.0),
            pytest.approx(80000.0),
        ]


class TestOutlierRemoval:
    """IQR-based removal drops an obvious outlier from a tight cluster."""

    def test_outlier_dropped(self, aggregator: DataAggregator):
        # Tight cluster around 80k plus a clear high outlier; >= 4 rows triggers IQR.
        rows = [
            _job_row(80000, 80000, "yearly"),
            _job_row(81000, 81000, "yearly"),
            _job_row(82000, 82000, "yearly"),
            _job_row(83000, 83000, "yearly"),
            _job_row(250000, 250000, "yearly"),
        ]
        result = aggregator.extract_salary_data(pd.DataFrame(rows))
        salaries = result["salary"].tolist()
        assert 250000.0 not in salaries
        assert set(salaries) == {80000.0, 81000.0, 82000.0, 83000.0}

    def test_below_four_rows_keeps_outlier(self, aggregator: DataAggregator):
        # Fewer than 4 points: IQR removal is skipped, so the outlier survives.
        rows = [
            _job_row(80000, 80000, "yearly"),
            _job_row(81000, 81000, "yearly"),
            _job_row(250000, 250000, "yearly"),
        ]
        result = aggregator.extract_salary_data(pd.DataFrame(rows))
        assert 250000.0 in result["salary"].tolist()


class TestEmptyInput:
    """Empty input returns empty without error or warning."""

    def test_empty_dataframe(self, aggregator: DataAggregator):
        empty = pd.DataFrame({"min_amount": [], "max_amount": [], "interval": [], "location": []})
        result = aggregator.extract_salary_data(empty)
        assert result.empty


def _role_market_data(salaries: list[float], payband: Payband | None) -> RoleMarketData:
    """Build a RoleMarketData around a salary list for helper tests."""
    role = Role(id="bcba", name="BCBA", pay_type=PayType.SALARY, search_terms=["BCBA"])
    df = pd.DataFrame({"salary": salaries}) if salaries else pd.DataFrame()
    return RoleMarketData(
        market_name="Houston",
        role=role,
        payband=payband,
        total_locations=1,
        successful_locations=1,
        total_jobs=len(salaries),
        jobs_with_salary=len(salaries),
        salary_data=df,
        has_sufficient_data=len(salaries) >= 5,
    )


class TestRoleMarketDataHelpers:
    """median_salary, get_percentile, and is_within_payband on minimal instances."""

    def test_median_salary(self):
        rmd = _role_market_data([70000.0, 80000.0, 90000.0], payband=None)
        assert rmd.median_salary == pytest.approx(80000.0)

    def test_median_salary_none_when_empty(self):
        rmd = _role_market_data([], payband=None)
        assert rmd.median_salary is None

    def test_get_percentile(self):
        rmd = _role_market_data([60000.0, 70000.0, 80000.0, 90000.0, 100000.0], payband=None)
        assert rmd.get_percentile(50) == pytest.approx(80000.0)
        assert rmd.get_percentile(25) == pytest.approx(70000.0)

    def test_get_percentile_none_when_empty(self):
        assert _role_market_data([], payband=None).get_percentile(50) is None

    def test_within_payband_true(self):
        payband = Payband(min=70000, max=95000, currency="USD", pay_type=PayType.SALARY)
        rmd = _role_market_data([80000.0, 82000.0, 84000.0], payband=payband)
        # Returns a numpy bool (from the quantile comparison), not a Python bool;
        # compare by value rather than identity.
        assert bool(rmd.is_within_payband()) is True

    def test_within_payband_false_when_above(self):
        payband = Payband(min=70000, max=95000, currency="USD", pay_type=PayType.SALARY)
        rmd = _role_market_data([100000.0, 110000.0, 120000.0], payband=payband)
        assert bool(rmd.is_within_payband()) is False

    def test_within_payband_none_without_payband(self):
        rmd = _role_market_data([80000.0], payband=None)
        assert rmd.is_within_payband() is None

    def test_within_payband_hourly_annualized(self):
        # Hourly payband 35-45/hr -> 72800-93600 annual; salary 80000 falls inside.
        payband = Payband(min=35, max=45, currency="USD", pay_type=PayType.HOURLY)
        rmd = _role_market_data([80000.0, 82000.0], payband=payband)
        assert bool(rmd.is_within_payband()) is True


class TestMarketDataFromRoleData:
    """from_role_data aggregates role-level salary frames into one market view."""

    def test_combines_salary_data(self):
        rmd = _role_market_data([70000.0, 80000.0, 90000.0], payband=None)
        market = MarketData.from_role_data("Houston", {"bcba": rmd})
        assert market.market_name == "Houston"
        assert market.total_jobs == 3
        assert market.jobs_with_salary == 3
        assert market.salary_data["salary"].tolist() == [70000.0, 80000.0, 90000.0]
        assert market.role_data == {"bcba": rmd}

    def test_empty_when_no_salary_rows(self):
        rmd = _role_market_data([], payband=None)
        market = MarketData.from_role_data("Houston", {"bcba": rmd})
        assert market.salary_data.empty
        assert market.has_sufficient_data is False
