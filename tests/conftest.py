# ABOUTME: Shared pytest fixtures for the wagescope test suite.
# ABOUTME: Provides the captured real-data DataFrame and minimal config objects.

from pathlib import Path

import pandas as pd
import pytest

from wagescope.market_analysis.config_loader import (
    Center,
    Config,
    Market,
    Meta,
    Payband,
    PayType,
    Region,
    Role,
    SearchConfig,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def houston_jobs_df() -> pd.DataFrame:
    """Real BCBA/Houston jobs captured from a live scrape (trimmed of bulky text)."""
    return pd.read_csv(FIXTURES_DIR / "houston_bcba_jobs.csv")


@pytest.fixture
def bcba_role() -> Role:
    """A salaried BCBA role."""
    return Role(id="bcba", name="BCBA", pay_type=PayType.SALARY, search_terms=["BCBA"])


@pytest.fixture
def houston_config(bcba_role: Role) -> Config:
    """Minimal single-role, single-center Houston config with a BCBA payband."""
    center = Center(
        code="HOU01",
        name="Houston Downtown",
        address_1="1000 Main St",
        city="Houston",
        state="TX",
        zip_code="77002",
    )
    payband = Payband(min=70000, max=95000, currency="USD", pay_type=PayType.SALARY)
    market = Market(name="Houston", paybands={"bcba": payband}, centers=[center])
    return Config(
        meta=Meta(),
        roles=[bcba_role],
        search=SearchConfig(radius_miles=25, results_per_location=15, batch_size=1),
        regions=[Region(name="Texas", markets=[market])],
    )
