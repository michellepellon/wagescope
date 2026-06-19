# ABOUTME: Characterization tests for wagescope.market_analysis.config_loader.
# ABOUTME: Pins YAML loading, validation, enum coercion, and payband/role lookups.

import textwrap

import pytest

from wagescope.market_analysis.config_loader import (
    Center,
    Config,
    Market,
    Payband,
    PayType,
    Role,
    load_config,
    validate_config,
)

VALID_YAML = textwrap.dedent(
    """
    meta:
      version: 1
      currency_default: USD

    roles:
      - id: bcba
        name: BCBA
        pay_type: salary
        search_terms:
          - "BCBA"
          - "Board Certified Behavior Analyst"

    search:
      radius_miles: 25
      results_per_location: 15
      batch_size: 1

    regions:
      - name: Texas
        markets:
          - name: Houston
            paybands:
              bcba:
                min: 70000
                max: 95000
                pay_type: salary
                currency: USD
            centers:
              - code: HOU01
                name: Houston Downtown
                address_1: 1000 Main St
                city: Houston
                state: TX
                zip_code: "77002"
    """
)


def _write_config(tmp_path, content: str):
    path = tmp_path / "config.yaml"
    path.write_text(content)
    return path


class TestLoadConfigValid:
    def test_returns_config(self, tmp_path):
        config = load_config(str(_write_config(tmp_path, VALID_YAML)))
        assert isinstance(config, Config)

    def test_roles(self, tmp_path):
        config = load_config(str(_write_config(tmp_path, VALID_YAML)))
        assert [r.id for r in config.roles] == ["bcba"]
        assert config.roles[0].pay_type is PayType.SALARY
        assert config.roles[0].search_terms == ["BCBA", "Board Certified Behavior Analyst"]

    def test_regions_and_markets(self, tmp_path):
        config = load_config(str(_write_config(tmp_path, VALID_YAML)))
        assert [r.name for r in config.regions] == ["Texas"]
        assert [m.name for m in config.all_markets] == ["Houston"]

    def test_centers(self, tmp_path):
        config = load_config(str(_write_config(tmp_path, VALID_YAML)))
        centers = config.all_centers
        assert [c.code for c in centers] == ["HOU01"]
        assert centers[0].zip_code == "77002"

    def test_total_locations(self, tmp_path):
        config = load_config(str(_write_config(tmp_path, VALID_YAML)))
        assert config.total_locations == 1

    def test_market_payband_loaded(self, tmp_path):
        config = load_config(str(_write_config(tmp_path, VALID_YAML)))
        payband = config.all_markets[0].get_payband("bcba")
        assert payband is not None
        assert (payband.min, payband.max) == (70000, 95000)
        assert payband.pay_type is PayType.SALARY


class TestLoadConfigErrors:
    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_config(str(tmp_path / "does_not_exist.yaml"))

    def test_empty_file(self, tmp_path):
        with pytest.raises(ValueError, match="empty"):
            load_config(str(_write_config(tmp_path, "")))

    def test_missing_roles(self, tmp_path):
        content = textwrap.dedent(
            """
            meta:
              version: 1
            regions:
              - name: Texas
            """
        )
        with pytest.raises(ValueError, match="roles"):
            load_config(str(_write_config(tmp_path, content)))

    def test_missing_regions(self, tmp_path):
        content = textwrap.dedent(
            """
            meta:
              version: 1
            roles:
              - id: bcba
                name: BCBA
                pay_type: salary
            """
        )
        with pytest.raises(ValueError, match="regions"):
            load_config(str(_write_config(tmp_path, content)))


class TestValidateConfig:
    def test_returns_list(self, houston_config):
        warnings = validate_config(houston_config)
        assert isinstance(warnings, list)

    def test_clean_config_has_no_warnings(self, houston_config):
        # Single role with a matching payband, small search params: nothing to flag.
        assert validate_config(houston_config) == []


class TestRolePostInit:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [("salary", PayType.SALARY), ("hourly", PayType.HOURLY)],
    )
    def test_pay_type_string_coercion(self, value, expected):
        role = Role(id="x", name="X", pay_type=value, search_terms=["x"])
        assert role.pay_type is expected

    def test_default_search_terms_fall_back_to_name(self):
        role = Role(id="rbt", name="Registered Behavior Technician", pay_type=PayType.HOURLY)
        assert role.search_terms == ["Registered Behavior Technician"]

    def test_provided_search_terms_preserved(self):
        role = Role(id="rbt", name="RBT", pay_type=PayType.HOURLY, search_terms=["RBT", "tech"])
        assert role.search_terms == ["RBT", "tech"]


class TestPaybandPostInit:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [("salary", PayType.SALARY), ("hourly", PayType.HOURLY)],
    )
    def test_pay_type_string_coercion(self, value, expected):
        payband = Payband(min=10, max=20, pay_type=value)
        assert payband.pay_type is expected

    def test_unit_auto_generated_hourly(self):
        payband = Payband(min=10, max=20, currency="USD", pay_type=PayType.HOURLY)
        assert payband.unit == "USD/hour"

    def test_unit_auto_generated_salary(self):
        payband = Payband(min=70000, max=95000, currency="USD", pay_type=PayType.SALARY)
        assert payband.unit == "USD/year"

    def test_explicit_unit_preserved(self):
        payband = Payband(min=10, max=20, unit="custom/unit", pay_type=PayType.HOURLY)
        assert payband.unit == "custom/unit"


class TestPayTypeEnum:
    def test_is_str_enum(self):
        assert PayType("hourly") == PayType.HOURLY
        assert PayType.HOURLY == "hourly"

    def test_salary_value(self):
        assert PayType.SALARY.value == "salary"

    def test_hourly_value(self):
        assert PayType.HOURLY.value == "hourly"


class TestCenter:
    def test_search_location_returns_zip(self):
        center = Center(
            code="HOU01",
            name="Houston Downtown",
            address_1="1000 Main St",
            city="Houston",
            state="TX",
            zip_code="77002",
        )
        assert center.search_location == "77002"

    def test_get_payband_present(self):
        payband = Payband(min=10, max=20, pay_type=PayType.HOURLY)
        center = Center(
            code="C1",
            name="C",
            address_1="a",
            city="c",
            state="TX",
            zip_code="00000",
            paybands={"rbt": payband},
        )
        assert center.get_payband("rbt") is payband

    def test_get_payband_missing_returns_none(self):
        center = Center(
            code="C1",
            name="C",
            address_1="a",
            city="c",
            state="TX",
            zip_code="00000",
        )
        assert center.get_payband("rbt") is None


class TestMarketGetPayband:
    def test_present(self):
        payband = Payband(min=70000, max=95000, pay_type=PayType.SALARY)
        market = Market(name="Houston", paybands={"bcba": payband})
        assert market.get_payband("bcba") is payband

    def test_missing_returns_none(self):
        market = Market(name="Houston")
        assert market.get_payband("bcba") is None


class TestConfigGetRole:
    def test_found(self, houston_config):
        role = houston_config.get_role("bcba")
        assert role is not None
        assert role.name == "BCBA"

    def test_not_found_returns_none(self, houston_config):
        assert houston_config.get_role("nope") is None
