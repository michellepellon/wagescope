# ABOUTME: Unit tests for the market-analysis logging configuration and helpers.
# ABOUTME: Verifies handler setup, file output, and the summary-helper messages.

import logging

import pytest

from wagescope.market_analysis.logger import (
    configure_logging,
    log_execution_summary,
    log_failure,
    log_market_summary,
    log_success,
)


@pytest.fixture
def _reset_wagescope_logging():
    """Restore the wagescope root logger's handlers/level after a test mutates them."""
    root = logging.getLogger("wagescope")
    saved_handlers, saved_level = root.handlers[:], root.level
    yield
    for handler in root.handlers:
        if handler not in saved_handlers:
            handler.close()  # release the FileHandler opened by configure_logging
    root.handlers[:] = saved_handlers
    root.setLevel(saved_level)


class TestConfigureLogging:
    def test_child_logger_propagates_to_file(self, tmp_path, _reset_wagescope_logging):
        configure_logging(tmp_path, verbose=False)
        logging.getLogger("wagescope.scraper").info("a captured line")
        content = (tmp_path / "execution_log.txt").read_text()
        assert "a captured line" in content

    def test_verbose_sets_debug_level(self, tmp_path, _reset_wagescope_logging):
        configure_logging(tmp_path, verbose=True)
        assert logging.getLogger("wagescope").level == logging.DEBUG

    def test_no_output_dir_skips_file_handler(self, _reset_wagescope_logging):
        configure_logging(output_dir=None, verbose=False)
        handlers = logging.getLogger("wagescope").handlers
        assert not any(isinstance(h, logging.FileHandler) for h in handlers)


class TestSummaryHelpers:
    def test_log_success(self, caplog):
        logger = logging.getLogger("wagescope.test")
        with caplog.at_level(logging.INFO, logger="wagescope.test"):
            log_success(logger, "Houston", "77002", 42, 30)
        assert "SUCCESS | Houston (77002) - 42 jobs found, 30 with salary" in caplog.text

    def test_log_failure_is_error_level(self, caplog):
        logger = logging.getLogger("wagescope.test")
        with caplog.at_level(logging.ERROR, logger="wagescope.test"):
            log_failure(logger, "Houston", "77002", "no jobs found")
        assert caplog.records[-1].levelno == logging.ERROR
        assert "ERROR | Houston (77002) - no jobs found" in caplog.text

    @pytest.mark.parametrize(("sufficient", "marker"), [(True, "SUFFICIENT"), (False, "INSUFFICIENT")])
    def test_log_market_summary(self, caplog, sufficient, marker):
        logger = logging.getLogger("wagescope.test")
        with caplog.at_level(logging.INFO, logger="wagescope.test"):
            log_market_summary(logger, "Houston", 3, 100, 80, sufficient)
        assert "Houston" in caplog.text
        assert marker in caplog.text

    def test_log_execution_summary(self, caplog):
        logger = logging.getLogger("wagescope.test")
        with caplog.at_level(logging.INFO, logger="wagescope.test"):
            log_execution_summary(
                logger,
                total_locations=5,
                successful_locations=5,
                total_jobs=100,
                jobs_with_salary=80,
                markets_with_data=3,
                total_markets=4,
                elapsed_time=12.0,
            )
        assert "EXECUTION SUMMARY" in caplog.text
        assert "100" in caplog.text
