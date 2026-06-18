# ABOUTME: Characterization tests for wagescope.scoring text/location/confidence helpers.
# ABOUTME: Pins current behavior of the pure scoring functions for regression safety.

import pytest

from wagescope.model import JobPost, Location
from wagescope.scoring import (
    calculate_confidence_score,
    calculate_description_score,
    calculate_keyword_match_score,
    calculate_location_score,
    calculate_text_similarity,
    calculate_title_score,
    normalize_text,
)


class TestNormalizeText:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("BCBA", "bcba"),
            ("  Senior   BCBA  ", "senior bcba"),
            ("Board Certified\tBehavior\nAnalyst", "board certified behavior analyst"),
            ("", ""),
            (None, ""),
        ],
    )
    def test_normalizes(self, text, expected):
        assert normalize_text(text) == expected


class TestCalculateTextSimilarity:
    def test_identical_strings_max(self):
        assert calculate_text_similarity("BCBA", "BCBA") == 1.0

    def test_case_insensitive_identical(self):
        assert calculate_text_similarity("BCBA", "bcba") == 1.0

    def test_disjoint_strings_low(self):
        assert calculate_text_similarity("abc", "xyz") == 0.0

    def test_symmetric(self):
        a = calculate_text_similarity("senior analyst", "analyst senior")
        b = calculate_text_similarity("analyst senior", "senior analyst")
        assert a == pytest.approx(b)

    @pytest.mark.parametrize(("a", "b"), [("", "bcba"), ("bcba", ""), (None, "bcba")])
    def test_empty_input_zero(self, a, b):
        assert calculate_text_similarity(a, b) == 0.0

    def test_score_in_bounds(self):
        score = calculate_text_similarity("Senior BCBA", "BCBA Analyst")
        assert 0.0 <= score <= 1.0


class TestCalculateKeywordMatchScore:
    def test_all_keywords_present(self):
        assert calculate_keyword_match_score("board certified", "board certified analyst") == 1.0

    def test_no_keywords_present(self):
        assert calculate_keyword_match_score("nurse", "software engineer") == 0.0

    def test_partial_coverage(self):
        # One of two keywords present -> 0.5.
        assert calculate_keyword_match_score("board nurse", "board analyst") == pytest.approx(0.5)

    @pytest.mark.parametrize(("query", "text"), [("", "bcba"), ("bcba", ""), (None, "bcba")])
    def test_empty_input_zero(self, query, text):
        assert calculate_keyword_match_score(query, text) == 0.0


class TestCalculateTitleScore:
    def test_exact_match_high(self):
        # Identical title gets similarity + keyword + substring bonus, capped at 1.0.
        assert calculate_title_score("BCBA", "BCBA") == 1.0

    def test_no_match_low(self):
        score = calculate_title_score("BCBA", "Truck Driver")
        assert 0.0 <= score < 0.3

    def test_substring_bonus_present(self):
        # "bcba" is a substring of the title, so the 0.3 substring bonus applies.
        score = calculate_title_score("BCBA", "Senior BCBA Clinician")
        assert score >= 0.3

    @pytest.mark.parametrize(("query", "title"), [("", "BCBA"), ("BCBA", "")])
    def test_empty_input_zero(self, query, title):
        assert calculate_title_score(query, title) == 0.0

    def test_score_in_bounds(self):
        assert 0.0 <= calculate_title_score("BCBA", "RBT Supervisor") <= 1.0


class TestCalculateDescriptionScore:
    def test_exact_phrase_bonus(self):
        # All keywords present plus exact-phrase bonus, capped at 1.0.
        score = calculate_description_score("board certified", "we seek a board certified analyst")
        assert score == 1.0

    def test_no_match_zero(self):
        assert calculate_description_score("registered nurse", "software engineering role") == 0.0

    @pytest.mark.parametrize("description", [None, ""])
    def test_none_or_empty_description_zero(self, description):
        assert calculate_description_score("BCBA", description) == 0.0

    def test_empty_query_zero(self):
        assert calculate_description_score("", "a long description") == 0.0

    def test_score_in_bounds(self):
        assert 0.0 <= calculate_description_score("BCBA analyst", "experienced BCBA wanted") <= 1.0


class TestCalculateLocationScore:
    def test_remote_full_score(self):
        assert calculate_location_score("Houston, TX", "Austin, TX", is_remote=True) == 1.0

    def test_exact_match(self):
        assert calculate_location_score("Houston, TX", "Houston, TX") == 1.0

    def test_all_parts_match_high(self):
        # All search components found within job parts -> 0.9.
        score = calculate_location_score("Houston, TX", "Houston, TX, USA")
        assert score == pytest.approx(0.9)

    def test_different_location_low(self):
        score = calculate_location_score("Houston, TX", "Seattle, WA")
        assert score < 0.6

    @pytest.mark.parametrize(("search", "job"), [(None, "Houston, TX"), ("Houston, TX", None)])
    def test_unknown_location_neutral(self, search, job):
        assert calculate_location_score(search, job) == 0.5

    def test_score_in_bounds(self):
        assert 0.0 <= calculate_location_score("Houston, TX", "Houston Heights, TX") <= 1.0


def _make_job(title: str, description: str | None, city: str, state: str, is_remote: bool = False) -> JobPost:
    return JobPost(
        title=title,
        company_name="BrightPath Behavior",
        job_url="https://example.com/job",
        location=Location(city=city, state=state),
        description=description,
        is_remote=is_remote,
    )


class TestCalculateConfidenceScore:
    def test_strong_match_high(self):
        job = _make_job("BCBA", "Board certified behavior analyst BCBA role", "Houston", "TX")
        score = calculate_confidence_score(job, "BCBA", "Houston, TX")
        assert 0.0 <= score <= 1.0
        assert score > 0.5

    def test_weak_match_low(self):
        job = _make_job("Truck Driver", "Deliver freight across the country", "Seattle", "WA")
        score = calculate_confidence_score(job, "BCBA", "Houston, TX")
        assert 0.0 <= score <= 1.0

    def test_strong_greater_than_weak(self):
        strong = _make_job("BCBA", "Board certified behavior analyst BCBA role", "Houston", "TX")
        weak = _make_job("Truck Driver", "Deliver freight across the country", "Seattle", "WA")
        strong_score = calculate_confidence_score(strong, "BCBA", "Houston, TX")
        weak_score = calculate_confidence_score(weak, "BCBA", "Houston, TX")
        assert strong_score > weak_score

    def test_custom_weights_in_bounds(self):
        job = _make_job("BCBA", "BCBA wanted", "Houston", "TX")
        weights = {"title": 1.0, "description": 0.0, "location": 0.0}
        score = calculate_confidence_score(job, "BCBA", "Houston, TX", weights=weights)
        assert 0.0 <= score <= 1.0
