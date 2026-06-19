# ABOUTME: Characterization tests for wagescope.model data structures and enums.
# ABOUTME: Pins Location formatting, enum values, and pydantic model defaults.

import pytest

from wagescope.model import (
    Compensation,
    CompensationInterval,
    DescriptionFormat,
    JobPost,
    JobType,
    Location,
    SalarySource,
    ScraperInput,
    Site,
)


class TestLocationDisplay:
    def test_full(self):
        loc = Location(city="New York", state="NY", country="USA")
        assert loc.display_location() == "New York, NY, USA"

    def test_city_only(self):
        assert Location(city="Houston").display_location() == "Houston"

    def test_city_and_state(self):
        assert Location(city="Houston", state="TX").display_location() == "Houston, TX"

    def test_empty(self):
        assert Location().display_location() == ""

    def test_string_country_appended(self):
        loc = Location(city="Toronto", state="ON", country="Canada")
        assert loc.display_location() == "Toronto, ON, Canada"

    def test_none_country_omitted(self):
        loc = Location(city="Houston", state="TX", country=None)
        assert loc.display_location() == "Houston, TX"

    def test_state_and_country_no_city(self):
        loc = Location(state="TX", country="USA")
        assert loc.display_location() == "TX, USA"


class TestSiteEnum:
    @pytest.mark.parametrize(
        ("member", "value"),
        [(Site.LINKEDIN, "linkedin"), (Site.INDEED, "indeed")],
    )
    def test_values(self, member, value):
        assert member.value == value

    def test_members(self):
        assert {s.name for s in Site} == {"LINKEDIN", "INDEED"}


class TestCompensationIntervalEnum:
    @pytest.mark.parametrize(
        ("member", "value"),
        [
            (CompensationInterval.YEARLY, "yearly"),
            (CompensationInterval.MONTHLY, "monthly"),
            (CompensationInterval.WEEKLY, "weekly"),
            (CompensationInterval.DAILY, "daily"),
            (CompensationInterval.HOURLY, "hourly"),
        ],
    )
    def test_values(self, member, value):
        assert member.value == value


class TestDescriptionFormatEnum:
    @pytest.mark.parametrize(
        ("member", "value"),
        [(DescriptionFormat.MARKDOWN, "markdown"), (DescriptionFormat.HTML, "html")],
    )
    def test_values(self, member, value):
        assert member.value == value


class TestSalarySourceEnum:
    @pytest.mark.parametrize(
        ("member", "value"),
        [(SalarySource.DIRECT_DATA, "direct_data"), (SalarySource.DESCRIPTION, "description")],
    )
    def test_values(self, member, value):
        assert member.value == value


class TestJobTypeEnum:
    def test_full_time_contains_fulltime(self):
        assert "fulltime" in JobType.FULL_TIME.value

    def test_contract_value(self):
        assert JobType.CONTRACT.value == ("contract", "contractor")

    def test_part_time_contains_parttime(self):
        assert "parttime" in JobType.PART_TIME.value


class TestCompensation:
    def test_defaults(self):
        comp = Compensation()
        assert comp.interval is None
        assert comp.min_amount is None
        assert comp.max_amount is None
        assert comp.currency == "USD"

    def test_populated(self):
        comp = Compensation(
            interval=CompensationInterval.YEARLY,
            min_amount=70000.0,
            max_amount=95000.0,
            currency="USD",
        )
        assert comp.interval is CompensationInterval.YEARLY
        assert (comp.min_amount, comp.max_amount) == (70000.0, 95000.0)


class TestJobPost:
    def _minimal(self) -> JobPost:
        return JobPost(title="BCBA", company_name=None, job_url="https://x.io/1", location=None)

    def test_minimal_construction(self):
        job = self._minimal()
        assert job.title == "BCBA"
        assert job.job_url == "https://x.io/1"

    def test_defaults(self):
        job = self._minimal()
        assert job.id is None
        assert job.job_type is None
        assert job.compensation is None
        assert job.is_remote is None
        assert job.confidence_score is None


class TestScraperInput:
    def _minimal(self) -> ScraperInput:
        return ScraperInput(site_type=[Site.LINKEDIN])

    def test_minimal_construction(self):
        scraper_input = self._minimal()
        assert scraper_input.site_type == [Site.LINKEDIN]

    def test_defaults(self):
        scraper_input = self._minimal()
        assert scraper_input.is_remote is False
        assert scraper_input.offset == 0
        assert scraper_input.linkedin_fetch_description is False
        assert scraper_input.description_format is DescriptionFormat.MARKDOWN
        assert scraper_input.results_wanted == 15

    @pytest.mark.parametrize("field_name", ["country", "easy_apply"])
    def test_removed_fields_absent(self, field_name):
        # These fields were removed from the model; pin their absence.
        assert field_name not in ScraperInput.model_fields
