# ABOUTME: Unit tests for wagescope.util parsing and salary helpers.
# ABOUTME: Includes the regression test for ambiguous-salary rejection.

from contextlib import closing

import pytest
import requests
from hypothesis import given
from hypothesis import strategies as st

from wagescope.model import JobType, Site
from wagescope.util import (
    RequestsSession,
    TLSSession,
    convert_to_annual,
    create_session,
    currency_parser,
    extract_emails_from_text,
    extract_salary,
    is_remote_job,
    map_str_to_site,
    markdown_converter,
    parse_job_type_enum,
)


class TestExtractSalary:
    def test_explicit_yearly(self):
        assert extract_salary("$80,000 per year") == ("yearly", 80000.0, 80000.0, "USD")

    def test_explicit_hourly(self):
        assert extract_salary("$30 per hour") == ("hourly", 30.0, 30.0, "USD")

    def test_yearly_range(self):
        interval, lo, hi, _ = extract_salary("$50,000 - $70,000 per year")
        assert interval == "yearly"
        assert (lo, hi) == (50000.0, 70000.0)

    @pytest.mark.parametrize("value", [None, "", "no salary here"])
    def test_no_salary(self, value):
        assert extract_salary(value) == (None, None, None, None)

    def test_ambiguous_midrange_rejected(self):
        # Regression: a bare mid-range figure (e.g. a weekly $2,005) must NOT be
        # guessed as monthly — that mis-annualized valid data and dropped it.
        assert extract_salary("$2,005") == (None, None, None, None)
        assert extract_salary("$5,000") == (None, None, None, None)

    def test_unlabeled_extremes_still_classified(self):
        # Clearly-hourly (small) and clearly-annual (large) remain classified.
        assert extract_salary("$30")[0] == "hourly"
        assert extract_salary("$85,000")[0] == "yearly"

    @pytest.mark.parametrize("text", ["$500 per year", "$5,000,000 per year"])
    def test_out_of_bounds_rejected(self, text):
        # Values failing the min/max annual validation are dropped.
        assert extract_salary(text) == (None, None, None, None)

    def test_enforce_annual_converts_hourly(self):
        interval, lo, _, _ = extract_salary("$30 per hour", enforce_annual_salary=True)
        assert interval == "hourly"
        assert lo == 30.0 * 2080  # HOURS_PER_YEAR

    @given(n=st.integers(min_value=40_000, max_value=600_000))
    def test_explicit_annual_roundtrips(self, n):
        assert extract_salary(f"${n} per year") == ("yearly", float(n), float(n), "USD")


class TestCreateSession:
    def test_requests_session_default(self):
        with closing(create_session(is_tls=False)) as session:
            assert isinstance(session, RequestsSession)
            assert isinstance(session, requests.Session)

    def test_requests_session_with_retry_mounts_adapter(self):
        with closing(create_session(is_tls=False, has_retry=True, delay=2)) as session:
            adapter = session.get_adapter("https://example.com")
            assert adapter.max_retries.total == 3

    def test_tls_session(self):
        with closing(create_session(is_tls=True)) as session:
            assert isinstance(session, TLSSession)

    def test_ca_cert_sets_verify(self):
        with closing(create_session(is_tls=False, ca_cert="/etc/ssl/custom.pem")) as session:
            assert session.verify == "/etc/ssl/custom.pem"


class TestCurrencyParser:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [("$1,234.56", 1234.56), ("1.234,56 EUR", 1234.56), ("$50,000", 50000.0)],
    )
    def test_parses_separators(self, text, expected):
        assert currency_parser(text) == pytest.approx(expected)


class TestParseJobTypeEnum:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("fulltime", JobType.FULL_TIME),
            ("full-time", JobType.FULL_TIME),
            ("part time", JobType.PART_TIME),
            ("contract", JobType.CONTRACT),
        ],
    )
    def test_known_types(self, text, expected):
        assert parse_job_type_enum(text) == expected

    @pytest.mark.parametrize("text", [None, "", "wizard"])
    def test_unknown(self, text):
        assert parse_job_type_enum(text) is None


class TestConvertToAnnual:
    def test_hourly_to_annual(self):
        job = {"interval": "hourly", "min_amount": 30.0, "max_amount": 40.0}
        convert_to_annual(job)
        assert job == {"interval": "yearly", "min_amount": 30.0 * 2080, "max_amount": 40.0 * 2080}

    def test_monthly_to_annual(self):
        job = {"interval": "monthly", "min_amount": 5000.0, "max_amount": 6000.0}
        convert_to_annual(job)
        assert job["interval"] == "yearly"
        assert job["min_amount"] == 60000.0


class TestMiscHelpers:
    def test_extract_emails(self):
        assert extract_emails_from_text("reach me at a.b@x.io please") == ["a.b@x.io"]

    def test_extract_emails_no_match_returns_empty(self):
        # Non-empty text with no emails yields [], only falsy input yields None.
        assert extract_emails_from_text("no address") == []
        assert extract_emails_from_text("") is None

    @pytest.mark.parametrize(
        ("title", "expected"),
        [("Remote BCBA", True), ("BCBA - Work From Home", True), ("On-site BCBA", False)],
    )
    def test_is_remote_job(self, title, expected):
        assert is_remote_job(title=title) is expected

    def test_markdown_converter(self):
        assert markdown_converter("<p>Hello</p>") == "Hello"
        assert markdown_converter(None) is None

    @pytest.mark.parametrize(("name", "site"), [("linkedin", Site.LINKEDIN), ("INDEED", Site.INDEED)])
    def test_map_str_to_site(self, name, site):
        assert map_str_to_site(name) == site

    def test_map_str_to_site_invalid(self):
        with pytest.raises(KeyError):
            map_str_to_site("monster")
