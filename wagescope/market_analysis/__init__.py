# Copyright (c) 2025 Michelle Pellon. All rights reserved.

"""Market analysis module for wagescope.

This module provides tools for analyzing job market compensation data
across multiple geographic locations, organized by markets and regions.
"""

from wagescope.market_analysis.config_loader import load_config
from wagescope.market_analysis.data_aggregator import DataAggregator
from wagescope.market_analysis.flow import market_analysis
from wagescope.market_analysis.report_generator import ReportGenerator
from wagescope.market_analysis.statistics_calculator import StatisticsCalculator

__all__ = [
    "DataAggregator",
    "ReportGenerator",
    "StatisticsCalculator",
    "load_config",
    "market_analysis",
]
