# Wagescope

[![CI](https://github.com/michellepellon/wagescope/actions/workflows/ci.yml/badge.svg)](https://github.com/michellepellon/wagescope/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.14%2B-blue)

A job-market intelligence platform. Wagescope scrapes job listings from LinkedIn and
Indeed, normalizes and scores them, and runs a [Prefect](https://www.prefect.io/)-orchestrated
pipeline that aggregates compensation by market into statistical reports.

It is built around two layers you can use independently:

1. **A scraping library** — `scrape_listings(...)` returns a normalized pandas DataFrame of
   jobs from one or more boards.
2. **A market-analysis pipeline** — a Prefect flow that searches every configured role at every
   configured location, filters to a geographic radius, and produces per-market salary statistics.

> **Scope:** Wagescope currently targets **US** job markets only.

## Features

- **Multi-board scraping** — LinkedIn and Indeed, run concurrently, behind a common `Scraper` interface.
- **Salary intelligence** — extracts pay from structured data and free-text descriptions, annualizes
  across intervals (hourly/weekly/monthly/yearly), and rejects ambiguous figures rather than guessing.
- **Geographic filtering** — offline distance filtering (GeoNames) keeps only jobs within a radius of
  each search center; no per-metro lists to maintain.
- **Company & title normalization** — canonicalizes employer names and job titles (via `titleclean`
  embeddings) for matching and de-duplication.
- **Relevance scoring** — a confidence score per result from title/description/location signals.
- **Statistical reporting** — mean/median/percentiles, IQR outlier removal, distribution shape, and
  payband comparison, written as CSV reports per market.
- **Production tooling** — `uv`-managed, strict `mypy`, `ruff` lint+format, and a `pytest` suite, all
  enforced in CI.

## Installation

Wagescope uses [uv](https://docs.astral.sh/uv/) and requires **Python 3.14+**.

```bash
git clone https://github.com/michellepellon/wagescope.git
cd wagescope
uv sync
```

## Quick start

### As a library

```python
import wagescope

jobs = wagescope.scrape_listings(
    site_name=["linkedin", "indeed"],
    search_term="board certified behavior analyst",
    location="Houston, TX",
    distance=25,
    results_wanted=20,
)
print(jobs[["title", "company", "location", "min_amount", "max_amount"]])
```

`scrape_listings` returns a pandas `DataFrame`; each row is one normalized job with salary,
location, a confidence score, and company/title metadata. Configure logging yourself to see
progress (the library emits but does not configure logging — see the architecture doc).

### As a market-analysis pipeline

The pipeline is driven by a YAML config that defines roles, paybands, and the markets/centers to
search. A minimal example lives in [`examples/houston_bcba.yaml`](examples/houston_bcba.yaml):

```bash
# Optional: run against a local Prefect server for the UI
uv run prefect server start &
export PREFECT_API_URL=http://127.0.0.1:4200/api
uv run prefect gcl create job-boards --limit 4   # workspace-wide scrape cap

# Run the analysis
uv run python -m wagescope.market_analysis.flow examples/houston_bcba.yaml ./output
```

This searches each role/center, filters by radius, aggregates salaries by market, and writes
reports (`*_stats.csv`, `summary_all_markets.csv`, raw per-search CSVs, `execution_log.txt`) into
the output directory.

## Configuration

A config defines `meta`, `roles`, `search` settings, and `regions → markets → centers`. A role is
only searched at a center when a **payband** is defined for it at that center or market. See
[`examples/houston_bcba.yaml`](examples/houston_bcba.yaml) and the
[configuration schema](docs/technical-architecture.md#configuration-schema) for the full structure.

## Architecture

```
scrape_listings ──► LinkedIn / Indeed scrapers ──► normalize + score ──► DataFrame
                                                                            │
market-analysis flow:  config ─► search per role/center ─► geo filter ─► aggregate ─► statistics ─► reports
```

For the full module map, data flow, and design decisions, see
**[docs/technical-architecture.md](docs/technical-architecture.md)**.

## Development

```bash
uv sync                              # install runtime + dev dependencies
uv run ruff check wagescope tests    # lint
uv run ruff format wagescope tests   # format
uv run mypy wagescope                # strict type check
uv run pytest                        # tests (use -m "not slow" to skip model-loading tests)
uv run pre-commit install            # enable local lint/type hooks
```

CI runs ruff, format-check, strict mypy, and the test suite on every push and pull request.

## License

Copyright (c) 2025 Michelle Pellon. All rights reserved.

The Indeed scraper sends a public API key that is embedded in Indeed's own client; it is not a
personal credential.
