# ABOUTME: Characterization tests for wagescope.normalization company/title helpers.
# ABOUTME: Light functions are pinned eagerly; the embedding-backed title path is slow-marked.

import pytest

from wagescope.normalization import is_my_company, normalize_company_name, normalize_job_title


class TestNormalizeCompanyName:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("BrightPath Behavior, LLC", "brightpath behavior"),
            ("Google, Inc.", "google"),
            ("Apple LLC", "apple"),
            ("Acme Corporation", "acme"),
        ],
    )
    def test_strips_suffixes_and_casing(self, raw, expected):
        assert normalize_company_name(raw) == expected

    def test_empty_returns_empty(self):
        assert normalize_company_name("") == ""


class TestIsMyCompany:
    def test_known_match_true(self):
        names = {normalize_company_name("BrightPath Behavior, LLC")}
        # A different legal-suffix variant normalizes to the same canonical form.
        assert is_my_company("BrightPath Behavior Inc", names) is True

    def test_no_match_false(self):
        names = {normalize_company_name("BrightPath Behavior, LLC")}
        assert is_my_company("Some Other Clinic", names) is False

    @pytest.mark.parametrize(("name", "names"), [("", {"brightpath behavior"}), ("BrightPath", set())])
    def test_empty_inputs_false(self, name, names):
        assert is_my_company(name, names) is False


class TestNormalizeJobTitle:
    def test_empty_title_no_model_load(self):
        # The empty-input short circuit must not touch the heavy embeddings model.
        assert normalize_job_title("") == ("", 0.0)

    @pytest.mark.slow
    def test_returns_canonical_and_confidence(self):
        canonical, confidence = normalize_job_title("Sr. Software Engineer")
        assert isinstance(canonical, str)
        assert isinstance(confidence, float)
        assert 0.0 <= confidence <= 1.0
