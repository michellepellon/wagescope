# ABOUTME: Unit tests for the custom scraper exceptions.
# ABOUTME: Verifies default messages and the extra context attributes.

import pytest

from wagescope.exception import (
    APIResponseException,
    LinkedInException,
    RateLimitException,
    SignupWallException,
)


def test_linkedin_exception_default_and_custom():
    assert "LinkedIn" in str(LinkedInException())
    assert str(LinkedInException("boom")) == "boom"
    assert isinstance(LinkedInException(), Exception)


def test_rate_limit_carries_retry_after():
    exc = RateLimitException(retry_after=30)
    assert exc.retry_after == 30
    assert "30s" in str(exc)
    assert RateLimitException().retry_after is None


def test_signup_wall_carries_redirect_url():
    exc = SignupWallException(redirect_url="https://login.example.com")
    assert exc.redirect_url == "https://login.example.com"
    assert "wall" in str(exc).lower()


def test_api_response_carries_status_code():
    exc = APIResponseException("bad", status_code=503)
    assert exc.status_code == 503
    assert str(exc) == "bad"


@pytest.mark.parametrize("exc_type", [LinkedInException, RateLimitException, SignupWallException, APIResponseException])
def test_all_are_raisable(exc_type):
    with pytest.raises(exc_type):
        raise exc_type()
