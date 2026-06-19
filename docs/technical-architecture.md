# Technical Architecture

This document describes how Wagescope is structured, how data flows through it, and the key design
decisions behind it. For usage, see the [README](../README.md).

## Design principles

- **Two independent layers.** A reusable scraping *library* (`wagescope`) and a *market-analysis
  pipeline* (`wagescope.market_analysis`) built on top of it. The library knows nothing about the
  pipeline.
- **Library emits, application configures.** Library code only emits log records via
  `logging.getLogger(__name__)`; the pipeline (the application) is the single place that configures
  handlers, levels, and formats.
- **Real data, no mock modes.** The scrapers always hit real APIs. Determinism for tests comes from
  pure logic and captured real datasets, never from a fake-data code path in the application.
- **Precision over recall for compensation.** Ambiguous salary figures and unverifiable locations are
  dropped rather than guessed, because a wrong number corrupts the statistics.
- **US-only scope.** Country parameterization has been removed; the Indeed domain and location logic
  assume the United States.

## System overview

```mermaid
flowchart TD
    subgraph lib[Scraping library]
        SL["scrape_listings()"] --> LI[LinkedIn scraper]
        SL --> IN[Indeed scraper]
        LI --> NS[normalize + score]
        IN --> NS
        NS --> DF[(jobs DataFrame)]
    end

    subgraph pipe[Market-analysis pipeline · Prefect flow]
        CFG[YAML config] --> TASKS[search task per role/center]
        TASKS -->|calls| SL
        DF --> GEO[geographic filter]
        GEO --> AGG[aggregate + annualize]
        AGG --> STATS[statistics]
        STATS --> REP[CSV reports]
    end
```

## Module map

### Library core (`wagescope/`)

| Module | Responsibility |
| --- | --- |
| `__init__.py` | Public API: `scrape_listings()` — runs the scrapers concurrently, post-processes salaries, scores, sorts, and returns a DataFrame. |
| `model.py` | Domain models and enums: `Scraper` (ABC), `Site`, `JobType`, `CompensationInterval`, `Location`, `JobPost`, `Compensation`, `ScraperInput`, `JobResponse`. |
| `util.py` | HTTP session factory (`create_session`, `RequestsSession`, `TLSSession`), salary extraction/annualization (`extract_salary`, `convert_to_annual`), and parsing helpers. |
| `normalization.py` | Company-name and job-title canonicalization (`titleclean` embeddings). |
| `scoring.py` | Relevance/confidence scoring from title, description, and location signals. |
| `exception.py` | Scraper exceptions (`LinkedInException`, `RateLimitException`, `SignupWallException`, `APIResponseException`). |

### Scrapers (`wagescope/linkedin/`, `wagescope/indeed/`)

Each board has a `Scraper` subclass plus `constant.py` (headers/endpoints) and `util.py` (board-specific
parsing). LinkedIn parses HTML search/detail pages; Indeed calls a GraphQL API. Both build sessions via
`util.create_session` and return a `JobResponse`.

### Market-analysis pipeline (`wagescope/market_analysis/`)

| Module | Responsibility |
| --- | --- |
| `flow.py` | Prefect `@flow`/`@task` orchestration and the `python -m` entry point. Configures logging, fans out searches, drives aggregation and reporting. |
| `config_loader.py` | Parses YAML into the config dataclasses (`Config`, `Region`, `Market`, `Center`, `Role`, `Payband`, `SearchConfig`, `Meta`) and validates them. |
| `location_filter.py` | Offline geographic-distance filtering using GeoNames coordinates and the haversine formula. |
| `data_aggregator.py` | Salary extraction → annualization → IQR outlier removal → per-role/market aggregation (`MarketData`, `RoleMarketData`). |
| `statistics_calculator.py` | Descriptive statistics on annualized salaries (`CompensationStatistics`). |
| `report_generator.py` | Writes per-market and summary CSV reports. |
| `logger.py` | `configure_logging()` (the one place handlers are attached) plus summary-helper functions. |
| `results.py` | Work-item and result records (`RoleSearchTask`, `LocationResult`). |

## End-to-end data flow

1. **Configure.** `load_config()` parses the YAML into a `Config`. `flow.py` calls `configure_logging()`
   and builds one `RoleSearchTask` per (role, center) **that has a payband** for that role.
2. **Search.** Each task calls `scrape_listings()` for every search term, across LinkedIn and Indeed,
   under a workspace-wide `job-boards` concurrency limit. Results are combined and de-duplicated by URL.
3. **Filter.** `filter_jobs_by_location()` keeps only jobs whose `"City, ST"` geocodes within
   `radius_miles` of the center. Unverifiable locations are excluded.
4. **Aggregate.** `extract_salary_data()` takes the salary midpoint, annualizes by interval
   (hourly ×2080, weekly ×52, monthly ×12, yearly ×1), and removes IQR outliers.
5. **Compute statistics.** `StatisticsCalculator` produces mean/median/percentiles, IQR, skewness,
   kurtosis, and a sufficiency flag.
6. **Report.** `ReportGenerator` writes per-market and summary CSVs plus `execution_log.txt`.

## Key subsystems

### Salary extraction and annualization

`extract_salary` (in `util.py`) parses pay using `pricetag`. When the source provides an explicit
period, that is used. When the period is unknown, only the **unambiguous extremes** are classified —
small values as hourly, large values as annual. Mid-range values (e.g. a bare `$2,005`, ambiguous
between weekly/biweekly/monthly) are **rejected**, because mis-classifying them mis-annualizes the
figure and pollutes the statistics. Out-of-range values are dropped against min/max bounds.

### Geographic location filtering

`location_filter.py` builds a cached `(city, state) → (lat, lon)` index from the offline
[`geonamescache`](https://pypi.org/project/geonamescache/) GeoNames dataset (no network, no API key).
A job is local when its parsed location geocodes to within `radius_miles` of the center, by haversine
distance. Locations that cannot be geocoded are excluded (distance unverifiable); if the *center*
cannot be geocoded, all jobs are kept with a warning rather than dropping everything. This replaced an
earlier hand-maintained per-metro city-list approach.

### HTTP sessions

`create_session` builds either a `RequestsSession` (standard `requests` with optional retry/backoff
and cookie clearing) or a `TLSSession` (TLS-fingerprinting via `tls_client`, with an `ok` attribute
patched onto responses). Proxy and network concerns are intentionally **not** handled here — the
deployment's Prefect worker owns the network.

### Logging

Every module obtains its logger with `logging.getLogger(__name__)` under the `wagescope` namespace and
only emits. The package installs a `NullHandler` so it is silent by default for importers. The pipeline
calls `configure_logging(output_dir, verbose)`, which attaches a stdout handler and a file handler to
the `wagescope` root logger; child loggers propagate up to them, so scraper and pipeline logs share one
format in one file.

### Prefect orchestration

`flow.py` defines a `@flow` and a `search-location` `@task`, run with a `ThreadPoolTaskRunner`. Searches
fan out via `.map`; a server-enforced `job-boards` global concurrency limit caps simultaneous scraping
across the workspace.

## Configuration schema

```yaml
meta:
  version: 1
  currency_default: USD

roles:
  - id: bcba                      # unique role id, referenced by paybands
    name: BCBA
    pay_type: salary              # "salary" or "hourly"
    search_terms: ["BCBA", "Board Certified Behavior Analyst"]

search:
  radius_miles: 25                # geographic filter radius
  results_per_location: 15        # results requested per search
  batch_size: 1                   # ThreadPoolTaskRunner worker count

regions:
  - name: Texas
    markets:
      - name: Houston
        paybands:                 # a role needs a payband here (or per-center) to be searched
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
            zip_code: "77002"     # used as the search location
```

A role/center pair is searched only when a payband for that role exists at the center or its market.
`Center.search_location` is the zip code.

## Quality and testing

The codebase is gated by `ruff` (lint + format), strict `mypy`, and `pytest`, enforced in CI
(`.github/workflows/ci.yml`) and via pre-commit hooks.

The test strategy is layered:

- **Unit tests** — deterministic, no network: salary parsing, geo-distance filtering, config loading,
  models, scoring, normalization, statistics, aggregation, logging. Property-based tests
  (`hypothesis`) cover salary round-trips and haversine invariants.
- **Integration tests** — the aggregation pipeline over a **captured real dataset**
  (`tests/fixtures/`), exercising filter → annualize → statistics → market aggregation without network.
- **Live layer (future)** — the network scrapers and the Prefect flow are exercised by marked,
  scheduled live tests, not the per-PR gate. They are therefore excluded from the coverage denominator,
  so the coverage number reflects the deterministic core rather than untestable network paths.

## Notable constraints and decisions

- **`fastapi` is pinned `< 0.137`.** fastapi 0.137 introduced routing internals incompatible with the
  Prefect 3.7.4 server (every endpoint 500s). Constrained via `[tool.uv] constraint-dependencies` until
  Prefect supports it.
- **No proxy handling in-process.** The Prefect worker owns proxying and network egress.
- **Public Indeed API key.** `indeed/constant.py` ships the public key embedded in Indeed's client; it
  is not a personal credential.
- **`titleclean` is a Git dependency** (with embeddings); the one test that loads its model is marked
  `slow` and excluded from CI.
