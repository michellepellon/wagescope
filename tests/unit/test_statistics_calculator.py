# ABOUTME: Characterization tests for the compensation StatisticsCalculator.
# ABOUTME: Pin descriptive stats, percentiles, safe shape metrics, and interpretation strings.

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

from wagescope.market_analysis.statistics_calculator import (
    CompensationStatistics,
    StatisticsCalculator,
)

# A fixed list of annual salaries with hand/numpy-verified summary statistics.
FIXED_SALARIES = [
    60000.0,
    65000.0,
    70000.0,
    72000.0,
    75000.0,
    80000.0,
    85000.0,
    90000.0,
    95000.0,
    120000.0,
]


@pytest.fixture
def fixed_salary_df() -> pd.DataFrame:
    """DataFrame of the fixed salary list above."""
    return pd.DataFrame({"salary": FIXED_SALARIES})


@pytest.fixture
def fixed_stats(fixed_salary_df: pd.DataFrame) -> CompensationStatistics:
    """Statistics computed over the fixed salary list (min_sample_size=5)."""
    return StatisticsCalculator(min_sample_size=5).calculate_statistics(fixed_salary_df)


class TestCalculateStatisticsValues:
    """Pin the descriptive numbers against numpy-computed expectations."""

    def test_returns_compensation_statistics(self, fixed_stats: CompensationStatistics):
        assert isinstance(fixed_stats, CompensationStatistics)

    def test_central_tendency(self, fixed_stats: CompensationStatistics):
        assert fixed_stats.mean == pytest.approx(81200.0)
        assert fixed_stats.median == pytest.approx(77500.0)
        assert fixed_stats.p50 == pytest.approx(77500.0)

    def test_extremes_and_range(self, fixed_stats: CompensationStatistics):
        assert fixed_stats.min_value == pytest.approx(60000.0)
        assert fixed_stats.max_value == pytest.approx(120000.0)
        assert fixed_stats.range_value == pytest.approx(60000.0)

    def test_spread(self, fixed_stats: CompensationStatistics):
        expected_std = float(np.std(np.array(FIXED_SALARIES)))
        assert fixed_stats.std_dev == pytest.approx(expected_std)
        assert fixed_stats.coeff_variation == pytest.approx(expected_std / 81200.0)

    @pytest.mark.parametrize(
        ("attr", "expected"),
        [
            ("p10", 64500.0),
            ("p25", 70500.0),
            ("p75", 88750.0),
            ("p90", 97500.0),
        ],
    )
    def test_percentiles(self, fixed_stats: CompensationStatistics, attr: str, expected: float):
        assert getattr(fixed_stats, attr) == pytest.approx(expected)

    def test_iqr(self, fixed_stats: CompensationStatistics):
        assert fixed_stats.iqr == pytest.approx(88750.0 - 70500.0)

    def test_sample_size(self, fixed_stats: CompensationStatistics):
        assert fixed_stats.sample_size == len(FIXED_SALARIES)

    def test_shape_metrics_match_scipy(self, fixed_stats: CompensationStatistics):
        arr = np.array(FIXED_SALARIES)
        assert fixed_stats.skewness == pytest.approx(float(scipy_stats.skew(arr)))
        assert fixed_stats.kurtosis == pytest.approx(float(scipy_stats.kurtosis(arr)))


class TestCalculateStatisticsEdgeCases:
    """None returns and data-sufficiency boundaries."""

    def test_empty_dataframe_returns_none(self):
        assert StatisticsCalculator().calculate_statistics(pd.DataFrame({"salary": []})) is None

    def test_missing_salary_column_returns_none(self):
        df = pd.DataFrame({"pay": [50000.0, 60000.0]})
        assert StatisticsCalculator().calculate_statistics(df) is None

    @pytest.mark.parametrize(
        ("min_sample_size", "expected"),
        [
            (5, True),  # 10 rows >= 5
            (10, True),  # exactly at threshold
            (11, False),  # one above the sample size
            (100, False),  # well above
        ],
    )
    def test_sufficient_data_boundary(self, fixed_salary_df: pd.DataFrame, min_sample_size: int, expected: bool):
        stats = StatisticsCalculator(min_sample_size=min_sample_size).calculate_statistics(fixed_salary_df)
        assert stats.sufficient_data is expected


class TestSafeShapeMetricsAndMode:
    """Small-sample shape metrics return documented defaults without raising."""

    @pytest.mark.parametrize("salaries", [[70000.0], [70000.0, 80000.0]])
    def test_skewness_defaults_to_zero_below_three(self, salaries: list[float]):
        df = pd.DataFrame({"salary": salaries})
        stats = StatisticsCalculator(min_sample_size=1).calculate_statistics(df)
        assert stats.skewness == 0.0

    @pytest.mark.parametrize(
        "salaries",
        [[70000.0], [70000.0, 80000.0], [70000.0, 80000.0, 90000.0]],
    )
    def test_kurtosis_defaults_to_zero_below_four(self, salaries: list[float]):
        df = pd.DataFrame({"salary": salaries})
        stats = StatisticsCalculator(min_sample_size=1).calculate_statistics(df)
        assert stats.kurtosis == 0.0

    def test_mode_none_when_all_unique(self, fixed_stats: CompensationStatistics):
        # Every rounded value appears once, so there is no clear mode.
        assert fixed_stats.mode is None

    def test_mode_returned_when_repeated(self):
        # Three salaries round to 60000; mode count > 1 so it is returned.
        df = pd.DataFrame({"salary": [60000.0, 60000.0, 60000.0, 70000.0, 80000.0]})
        stats = StatisticsCalculator(min_sample_size=1).calculate_statistics(df)
        assert stats.mode == pytest.approx(60000.0)


class TestInterpretStatistics:
    """Interpretation strings keyed off skewness / coeff_variation / kurtosis."""

    def test_fixed_sample_interpretation(self, fixed_stats: CompensationStatistics):
        interp = StatisticsCalculator().interpret_statistics(fixed_stats)
        # skew ~1.0 > 0.5 -> right-skewed; cv ~0.20 -> moderate; kurtosis ~0.44 -> normal tails.
        assert interp["distribution"] == "Right-skewed (long tail of high salaries)"
        assert interp["spread"] == "Moderate variation"
        assert interp["tails"] == "Normal tail behavior"

    @pytest.mark.parametrize(
        ("skewness", "expected"),
        [
            (1.0, "Right-skewed (long tail of high salaries)"),
            (-1.0, "Left-skewed (long tail of low salaries)"),
            (0.0, "Approximately symmetric"),
        ],
    )
    def test_distribution_thresholds(self, skewness: float, expected: str):
        stats = _stats(skewness=skewness)
        assert StatisticsCalculator().interpret_statistics(stats)["distribution"] == expected

    @pytest.mark.parametrize(
        ("coeff_variation", "expected"),
        [
            (0.10, "Low variation (compressed salary range)"),
            (0.20, "Moderate variation"),
            (0.40, "High variation (wide salary range)"),
        ],
    )
    def test_spread_thresholds(self, coeff_variation: float, expected: str):
        stats = _stats(coeff_variation=coeff_variation)
        assert StatisticsCalculator().interpret_statistics(stats)["spread"] == expected

    @pytest.mark.parametrize(
        ("kurtosis", "expected"),
        [
            (2.0, "Heavy tails (more extreme salaries)"),
            (0.0, "Normal tail behavior"),
            (-2.0, "Light tails (fewer extreme salaries)"),
        ],
    )
    def test_tails_thresholds(self, kurtosis: float, expected: str):
        stats = _stats(kurtosis=kurtosis)
        assert StatisticsCalculator().interpret_statistics(stats)["tails"] == expected

    def test_salary_bands_formatting(self, fixed_stats: CompensationStatistics):
        interp = StatisticsCalculator().interpret_statistics(fixed_stats)
        bands = interp["salary_bands"]
        assert "Entry Level: $64,500 - $70,500" in bands
        assert "Mid Level: $70,500 - $88,750" in bands
        assert "Senior Level: $88,750 - $97,500" in bands
        assert "Top Tier: $97,500 - $120,000" in bands


def _stats(
    *,
    skewness: float = 0.0,
    coeff_variation: float = 0.20,
    kurtosis: float = 0.0,
) -> CompensationStatistics:
    """Build a CompensationStatistics with only the interpreted fields varied."""
    return CompensationStatistics(
        mean=80000.0,
        median=78000.0,
        mode=None,
        min_value=60000.0,
        max_value=120000.0,
        range_value=60000.0,
        std_dev=16000.0,
        coeff_variation=coeff_variation,
        p10=64500.0,
        p25=70500.0,
        p50=78000.0,
        p75=88750.0,
        p90=97500.0,
        iqr=18250.0,
        skewness=skewness,
        kurtosis=kurtosis,
        sample_size=10,
        sufficient_data=False,
    )
