# Copyright (c) 2025 Michelle Pellon. All rights reserved.

"""Configuration loader for market analysis tool with role-based paybands.

This module provides strongly-typed configuration models and validation for the
market analysis tool, supporting role-based compensation bands across multiple
geographic markets and centers.
"""

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml


class PayType(StrEnum):
    """Payment type enumeration.

    Defines the payment frequency for compensation data. Used to determine
    how to annualize pay rates for comparison.

    Attributes:
        HOURLY: Hourly compensation rate
        SALARY: Annual salary compensation
    """

    HOURLY = "hourly"
    SALARY = "salary"


@dataclass
class Meta:
    """Configuration metadata.

    Contains version information and default settings for currency and units
    across the configuration file.

    Attributes:
        version: Configuration schema version number
        currency_default: Default currency code (e.g., 'USD')
    """

    version: int = 1
    currency_default: str = "USD"


@dataclass
class Role:
    """Job role definition.

    Defines a searchable job role with compensation type and search terms for
    job board queries.

    Attributes:
        id: Unique identifier for this role (e.g., 'rbt', 'bcba')
        name: Human-readable role name (e.g., 'Registered Behavior Technician')
        pay_type: How this role is typically compensated (hourly or salary)
        search_terms: List of search keywords to use when querying job boards.
            If not provided, defaults to the role name.
    """

    id: str
    name: str
    pay_type: PayType
    search_terms: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate and convert pay_type to enum.

        Ensures pay_type is PayType enum and sets default search terms if not
        provided.
        """
        if isinstance(self.pay_type, str):
            self.pay_type = PayType(self.pay_type)
        # If no search_terms provided, use the name as default
        if not self.search_terms:
            self.search_terms = [self.name]


@dataclass
class Payband:
    """Compensation range for a specific role.

    Defines the minimum and maximum compensation bounds for a role at a specific
    market or center. Used to compare actual market data against configured
    compensation bands.

    Attributes:
        min: Minimum compensation value
        max: Maximum compensation value
        currency: Currency code (e.g., 'USD')
        unit: Display unit (e.g., 'USD/hour', 'USD/year'). Auto-generated if
            not provided based on pay_type.
        pay_type: Whether this is hourly or salaried compensation
    """

    min: float
    max: float
    currency: str = "USD"
    unit: str = ""
    pay_type: PayType = PayType.HOURLY

    def __post_init__(self) -> None:
        """Validate and convert pay_type to enum.

        Ensures pay_type is PayType enum and auto-generates unit string if not
        provided.
        """
        if isinstance(self.pay_type, str):
            self.pay_type = PayType(self.pay_type)

        # Auto-set unit based on pay_type if not provided
        if not self.unit:
            if self.pay_type == PayType.HOURLY:
                self.unit = f"{self.currency}/hour"
            else:
                self.unit = f"{self.currency}/year"

    def validate(self) -> list[str]:
        """Validate payband constraints.

        Checks for logical errors in payband configuration.

        Returns:
            List of validation error messages. Empty list if valid.
        """
        errors = []
        if self.min < 0:
            errors.append(f"Minimum pay cannot be negative: {self.min}")
        if self.max < self.min:
            errors.append(f"Maximum pay ({self.max}) cannot be less than minimum ({self.min})")
        return errors


@dataclass
class Center:
    """Physical location/center definition.

    Represents a single business location where jobs are searched. Centers
    belong to markets and can have role-specific paybands configured.

    Attributes:
        code: Unique identifier for this center
        name: Human-readable center name
        address_1: Primary street address
        city: City name
        state: State code (e.g., 'CA', 'TX')
        zip_code: ZIP code for search targeting
        address_2: Optional secondary address line
        paybands: Dictionary mapping role IDs to center-specific paybands
    """

    code: str
    name: str
    address_1: str
    city: str
    state: str
    zip_code: str
    address_2: str | None = None
    paybands: dict[str, Payband] = field(default_factory=dict)

    @property
    def search_location(self) -> str:
        """Get location string for job searches.

        Returns:
            ZIP code string used for job board search queries.
        """
        return self.zip_code

    def get_payband(self, role_id: str) -> Payband | None:
        """Get payband for a specific role.

        Args:
            role_id: Role identifier to look up

        Returns:
            Payband if configured for this role, None otherwise.
        """
        return self.paybands.get(role_id)


@dataclass
class Market:
    """Market with paybands and centers.

    Represents a geographic market containing multiple centers. Markets define
    compensation bands for roles and organize centers into logical groups for
    analysis.

    Attributes:
        name: Market name (e.g., 'Los Angeles', 'Austin')
        paybands: Dictionary mapping role IDs to market-level paybands
        centers: List of centers belonging to this market
    """

    name: str
    paybands: dict[str, Payband] = field(default_factory=dict)
    centers: list[Center] = field(default_factory=list)

    def get_payband(self, role_id: str) -> Payband | None:
        """Get payband for a specific role.

        Args:
            role_id: Role identifier to look up

        Returns:
            Payband if configured for this role, None otherwise.
        """
        return self.paybands.get(role_id)

    def validate_paybands(self, roles: list[Role]) -> list[str]:
        """Validate paybands match defined roles.

        Checks for configuration issues like paybands for undefined roles or
        missing paybands for defined roles.

        Args:
            roles: List of defined roles from configuration

        Returns:
            List of validation warning messages. Empty if valid.
        """
        warnings = []
        role_ids = {role.id for role in roles}

        for role_id in self.paybands:
            if role_id not in role_ids:
                warnings.append(f"Market '{self.name}' has payband for undefined role: {role_id}")

        for role in roles:
            if role.id not in self.paybands:
                warnings.append(f"Market '{self.name}' missing payband for role: {role.id}")

        return warnings


@dataclass
class Region:
    """Geographic region containing markets.

    Represents a large geographic area containing multiple markets. Used to
    organize markets into regional groups for analysis and reporting.

    Attributes:
        name: Region name (e.g., 'West Coast', 'Texas')
        markets: List of markets in this region
    """

    name: str
    markets: list[Market] = field(default_factory=list)

    @property
    def all_centers(self) -> list[Center]:
        """Get all centers across all markets in this region.

        Returns:
            Flattened list of all centers from all markets in this region.
        """
        centers = []
        for market in self.markets:
            centers.extend(market.centers)
        return centers


@dataclass
class SearchConfig:
    """Search configuration parameters.

    Controls job search behavior including geographic radius, result limits,
    and concurrency settings.

    Attributes:
        radius_miles: Search radius in miles from each center ZIP code
        results_per_location: Maximum number of jobs to retrieve per location
        batch_size: Number of concurrent searches to execute in parallel
    """

    radius_miles: int = 25
    results_per_location: int = 200
    batch_size: int = 5


@dataclass
class Config:
    """Complete configuration for market analysis."""

    meta: Meta
    roles: list[Role]
    search: SearchConfig
    regions: list[Region]

    @property
    def all_centers(self) -> list[Center]:
        """Get all centers across all regions and markets.

        Returns:
            Flattened list of all centers from all markets in all regions.
        """
        centers = []
        for region in self.regions:
            centers.extend(region.all_centers)
        return centers

    @property
    def all_markets(self) -> list[Market]:
        """Get all markets across all regions.

        Returns:
            Flattened list of all markets from all regions.
        """
        markets = []
        for region in self.regions:
            markets.extend(region.markets)
        return markets

    @property
    def total_locations(self) -> int:
        """Get total number of centers/locations.

        Returns:
            Count of all centers across all markets and regions.
        """
        return len(self.all_centers)

    def get_role(self, role_id: str) -> Role | None:
        """Get role definition by ID.

        Args:
            role_id: Role identifier to look up

        Returns:
            Role object if found, None otherwise.
        """
        for role in self.roles:
            if role.id == role_id:
                return role
        return None

    def validate(self) -> list[str]:
        """Validate entire configuration.

        Performs comprehensive validation of configuration including search
        parameters, duplicate detection, and payband consistency checks.

        Returns:
            List of validation warning messages. Empty list if fully valid.
        """
        warnings = []

        # Validate search config
        if self.search.radius_miles > 100:
            warnings.append(f"Large search radius ({self.search.radius_miles} miles) may return too many results")

        if self.search.results_per_location > 500:
            warnings.append(f"Large results_per_location ({self.search.results_per_location}) may be slow")

        if self.search.batch_size > 10:
            warnings.append(f"Large batch_size ({self.search.batch_size}) may trigger rate limiting")

        # Check for duplicate center codes
        center_codes = [center.code for center in self.all_centers]
        if len(center_codes) != len(set(center_codes)):
            warnings.append("Duplicate center codes found in configuration")

        # Check for duplicate zip codes
        zip_codes = [center.zip_code for center in self.all_centers]
        if len(zip_codes) != len(set(zip_codes)):
            warnings.append("Duplicate zip codes found in configuration")

        # Validate paybands
        for market in self.all_markets:
            market_warnings = market.validate_paybands(self.roles)
            warnings.extend(market_warnings)

            for role_id, payband in market.paybands.items():
                payband_errors = payband.validate()
                if payband_errors:
                    for error in payband_errors:
                        warnings.append(f"Market '{market.name}', role '{role_id}': {error}")

        return warnings


def load_config(config_path: str) -> Config:
    """Load configuration from YAML file.

    Args:
        config_path: Path to YAML configuration file

    Returns:
        Config object with all settings and locations

    Raises:
        FileNotFoundError: If config file doesn't exist
        ValueError: If config file is invalid
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with path.open() as f:
        data = yaml.safe_load(f)

    if not data:
        raise ValueError("Configuration file is empty")

    return _load_new_config(data)


def _load_new_config(data: dict[str, Any]) -> Config:
    """Load configuration in new schema format.

    Args:
        data: Parsed YAML data

    Returns:
        Config object

    Raises:
        ValueError: If required fields are missing
    """
    # Parse metadata
    meta_data = data.get("meta", {})
    meta = Meta(
        version=meta_data.get("version", 1),
        currency_default=meta_data.get("currency_default", "USD"),
    )

    # Parse roles
    if "roles" not in data:
        raise ValueError("Configuration must include 'roles'")

    roles = []
    for role_data in data["roles"]:
        # Get search terms - if not specified, use the role name
        search_terms = role_data.get("search_terms", [role_data["name"]])

        role = Role(
            id=role_data["id"], name=role_data["name"], pay_type=role_data["pay_type"], search_terms=search_terms
        )
        roles.append(role)

    if not roles:
        raise ValueError("Configuration must define at least one role")

    # Parse search config
    search_data = data.get("search", {})
    search = SearchConfig(
        radius_miles=search_data.get("radius_miles", 25),
        results_per_location=search_data.get("results_per_location", 200),
        batch_size=search_data.get("batch_size", 5),
    )

    # Parse regions
    if "regions" not in data:
        raise ValueError("Configuration must include 'regions'")

    regions = []
    for region_data in data["regions"]:
        region = Region(name=region_data["name"])

        # Parse markets in region
        for market_data in region_data.get("markets", []):
            market = Market(name=market_data["name"])

            # Parse paybands
            paybands_data = market_data.get("paybands", {})
            for role_id, payband_data in paybands_data.items():
                payband = Payband(
                    min=payband_data["min"],
                    max=payband_data["max"],
                    currency=payband_data.get("currency", meta.currency_default),
                    unit=payband_data.get("unit", ""),
                    pay_type=payband_data.get("pay_type", "hourly"),
                )
                market.paybands[role_id] = payband

            # Parse centers
            for center_data in market_data.get("centers", []):
                # Parse center-level paybands if they exist
                center_paybands = {}
                if "paybands" in center_data:
                    for role_id, pb_data in center_data["paybands"].items():
                        center_paybands[role_id] = Payband(
                            min=pb_data["min"],
                            max=pb_data["max"],
                            currency=pb_data.get("currency", meta.currency_default),
                            unit=pb_data.get("unit"),
                            pay_type=PayType(pb_data.get("pay_type", "hourly")),
                        )

                center = Center(
                    code=center_data["code"],
                    name=center_data["name"],
                    address_1=center_data["address_1"],
                    address_2=center_data.get("address_2"),
                    city=center_data["city"],
                    state=center_data["state"],
                    zip_code=str(center_data["zip_code"]),
                    paybands=center_paybands,
                )
                market.centers.append(center)

            region.markets.append(market)

        regions.append(region)

    # Create config
    config = Config(meta=meta, roles=roles, search=search, regions=regions)

    # Validate
    if config.total_locations == 0:
        raise ValueError("Configuration must include at least one center/location")

    return config


def validate_config(config: Config) -> list[str]:
    """Validate configuration and return any warnings.

    Args:
        config: Configuration to validate

    Returns:
        List of warning messages (empty if no warnings)
    """
    return config.validate()
