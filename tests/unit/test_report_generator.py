# ABOUTME: Characterization tests for ReportGenerator CSV output.
# ABOUTME: Builds real MarketData from the aggregator and asserts files are written and parseable.

import csv
import logging

import pandas as pd
import pytest

from wagescope.market_analysis.data_aggregator import DataAggregator, MarketData
from wagescope.market_analysis.report_generator import ReportGenerator


def _read_csv_rows(filepath) -> list[list[str]]:
    """Parse a report CSV into rows. Reports have ragged rows (section headers
    are single-column, data rows are multi-column), so use the csv module
    rather than pandas, which assumes a fixed column count."""
    with filepath.open(newline="") as f:
        return list(csv.reader(f))


@pytest.fixture
def market_data(houston_jobs_df: pd.DataFrame) -> MarketData:
    """A MarketData with real cleaned salary data derived from the fixture jobs."""
    logger = logging.getLogger("test_report_generator")
    aggregator = DataAggregator(None, logger, min_sample_size=10)
    salary_df = aggregator.extract_salary_data(houston_jobs_df)
    return MarketData(
        market_name="Houston",
        total_locations=1,
        successful_locations=1,
        total_jobs=len(houston_jobs_df),
        jobs_with_salary=len(salary_df),
        salary_data=salary_df,
        has_sufficient_data=False,
    )


@pytest.fixture
def generator(tmp_path) -> ReportGenerator:
    return ReportGenerator(
        output_dir=tmp_path,
        job_title="BCBA",
        logger=logging.getLogger("test_report_generator"),
    )


class TestGenerateMarketReport:
    def test_writes_parseable_csv(self, generator, market_data, tmp_path):
        filepath = generator.generate_market_report("Houston", market_data)

        assert filepath is not None
        assert filepath.exists()
        assert filepath.parent == tmp_path
        assert filepath.name == "Houston_stats.csv"

        rows = _read_csv_rows(filepath)
        assert len(rows) > 1
        assert rows[0] == ["Market Analysis Report"]

    def test_market_name_sanitized_in_filename(self, generator, market_data):
        filepath = generator.generate_market_report("New York/NJ Metro", market_data)
        assert filepath is not None
        assert filepath.name == "New_York-NJ_Metro_stats.csv"

    def test_no_salary_data_returns_none(self, generator):
        empty = MarketData(
            market_name="Empty",
            total_locations=0,
            successful_locations=0,
            total_jobs=0,
            jobs_with_salary=0,
            salary_data=pd.DataFrame(),
            has_sufficient_data=False,
        )
        assert generator.generate_market_report("Empty", empty) is None


class TestGenerateSummaryReport:
    def test_writes_summary_csv(self, generator, market_data, tmp_path):
        filepath = generator.generate_summary_report({"Houston": market_data})

        assert filepath.exists()
        assert filepath.parent == tmp_path
        assert filepath.name == "summary_all_markets.csv"

        rows = _read_csv_rows(filepath)
        assert len(rows) > 1
        assert rows[0] == ["Market Analysis Summary Report"]


class TestGenerateAllReports:
    def test_writes_market_and_summary_files(self, generator, market_data, tmp_path):
        files = generator.generate_all_reports({"Houston": market_data})

        # One per-market report plus the summary report.
        assert len(files) == 2
        names = {f.name for f in files}
        assert "Houston_stats.csv" in names
        assert "summary_all_markets.csv" in names
        for f in files:
            assert f.exists()
            assert len(_read_csv_rows(f)) > 1
