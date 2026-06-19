# ABOUTME: Unit tests for geographic-distance location filtering.
# ABOUTME: Includes the regression test for the Houston/San Antonio leniency bug.

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from wagescope.market_analysis.location_filter import (
    LocationFilter,
    _geocode,
    _geocode_location_string,
    _haversine_miles,
    filter_jobs_by_location,
)


class TestGeocoding:
    def test_known_city(self):
        coords = _geocode("Houston", "TX")
        assert coords is not None
        assert coords[0] == pytest.approx(29.76, abs=0.1)

    def test_case_insensitive(self):
        assert _geocode("houston", "tx") == _geocode("Houston", "TX")

    def test_unknown_city(self):
        assert _geocode("Nowheresville", "ZZ") is None

    def test_location_string(self):
        assert _geocode_location_string("Sugar Land, TX, US") == _geocode("Sugar Land", "TX")

    @pytest.mark.parametrize("bad", ["", "Houston", "no comma here"])
    def test_location_string_unparseable(self, bad):
        assert _geocode_location_string(bad) is None


class TestHaversine:
    def test_zero_distance(self):
        p = (29.76, -95.36)
        assert _haversine_miles(p, p) == pytest.approx(0.0, abs=1e-6)

    def test_known_distance(self):
        # Houston <-> San Antonio is ~190 miles.
        d = _haversine_miles(_geocode("Houston", "TX"), _geocode("San Antonio", "TX"))
        assert 180 < d < 210

    @given(
        lat1=st.floats(-89, 89),
        lon1=st.floats(-179, 179),
        lat2=st.floats(-89, 89),
        lon2=st.floats(-179, 179),
    )
    def test_symmetric_and_nonnegative(self, lat1, lon1, lat2, lon2):
        a, b = (lat1, lon1), (lat2, lon2)
        assert _haversine_miles(a, b) == pytest.approx(_haversine_miles(b, a))
        assert _haversine_miles(a, b) >= 0


class TestFilterJobsByLocation:
    def _df(self, *locations: str) -> pd.DataFrame:
        return pd.DataFrame({"location": list(locations)})

    def test_houston_excludes_distant_same_state(self):
        # Regression: a 25-mile Houston search must drop San Antonio (~190 mi)
        # while keeping genuine suburbs.
        df = self._df("Houston, TX, US", "Sugar Land, TX, US", "San Antonio, TX", "Dallas, TX")
        local, excluded, _ = filter_jobs_by_location(df, LocationFilter("Houston", "TX", 25))
        kept = set(local["location"])
        assert "Houston, TX, US" in kept
        assert "Sugar Land, TX, US" in kept
        assert "San Antonio, TX" in set(excluded["location"])
        assert "Dallas, TX" in set(excluded["location"])

    def test_cross_state_suburb_kept(self):
        df = self._df("Charlotte, NC", "Rock Hill, SC", "Raleigh, NC")
        local, excluded, _ = filter_jobs_by_location(df, LocationFilter("Charlotte", "NC", 30))
        assert "Rock Hill, SC" in set(local["location"])
        assert "Raleigh, NC" in set(excluded["location"])

    def test_ungeocodable_location_excluded(self):
        df = self._df("Houston, TX", "Nowheresville, ZZ")
        _, excluded, _ = filter_jobs_by_location(df, LocationFilter("Houston", "TX", 25))
        assert "Nowheresville, ZZ" in set(excluded["location"])

    def test_ungeocodable_center_keeps_all(self):
        df = self._df("Houston, TX", "San Antonio, TX")
        local, excluded, _ = filter_jobs_by_location(df, LocationFilter("Nowheresville", "ZZ", 25))
        assert len(local) == 2
        assert len(excluded) == 0

    def test_missing_location_column(self):
        df = pd.DataFrame({"title": ["BCBA"]})
        local, _, stats = filter_jobs_by_location(df, LocationFilter("Houston", "TX", 25))
        assert "error" in stats
        assert len(local) == 1

    def test_stats_shape(self):
        df = self._df("Houston, TX", "San Antonio, TX")
        _, _, stats = filter_jobs_by_location(df, LocationFilter("Houston", "TX", 25))
        assert stats["total_jobs"] == 2
        assert stats["local_jobs"] + stats["excluded_jobs"] == 2
        assert stats["local_percentage"] == pytest.approx(50.0)
