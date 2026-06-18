# Copyright (c) 2025 Michelle Pellon. All rights reserved.

"""wagescope.exception.

This module contains custom exceptions for the wagescope package scrapers.
"""


class LinkedInException(Exception):
    """Exception raised for LinkedIn scraping errors."""

    def __init__(self, message: str | None = None) -> None:
        """Initialize LinkedInException with optional message."""
        super().__init__(message or "An error occurred scrapping LinkedIn")


class RateLimitException(Exception):
    """Exception raised when rate limiting is detected.

    This exception indicates that requests are being throttled or blocked
    due to exceeding rate limits.
    """

    def __init__(self, message: str | None = None, retry_after: int | None = None) -> None:
        """Initialize RateLimitException.

        Args:
            message: Optional error message
            retry_after: Suggested wait time in seconds before retrying
        """
        self.retry_after = retry_after
        default_msg = f"Rate limit exceeded (retry after {retry_after}s)" if retry_after else "Rate limit exceeded"
        super().__init__(message or default_msg)


class SignupWallException(Exception):
    """Exception raised when a signup/login wall is encountered.

    This exception indicates that the scraper has been redirected to a login
    or signup page instead of receiving the requested content.
    """

    def __init__(self, message: str | None = None, redirect_url: str | None = None) -> None:
        """Initialize SignupWallException.

        Args:
            message: Optional error message
            redirect_url: URL of the signup/login page
        """
        self.redirect_url = redirect_url
        super().__init__(message or "Encountered signup/login wall")


class APIResponseException(Exception):
    """Exception raised when API response is invalid or unexpected.

    This exception indicates that the API returned a response that doesn't
    match the expected structure or contains errors.
    """

    def __init__(self, message: str | None = None, status_code: int | None = None) -> None:
        """Initialize APIResponseException.

        Args:
            message: Optional error message
            status_code: HTTP status code if available
        """
        self.status_code = status_code
        super().__init__(message or "Invalid or unexpected API response")
