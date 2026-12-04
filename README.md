# Yubi | Autonomous Portfolio Management

### Engineering Campus Challenge · Problem Statement 5

[![CI and container verification](https://github.com/Tinku-9/Autonomous-Portfolio-Management-System/actions/workflows/ci.yml/badge.svg)](https://github.com/Tinku-9/Autonomous-Portfolio-Management-System/actions/workflows/ci.yml) · [Live dashboard](https://autonomous-portfolio-management-sys.vercel.app/) · [Technical submission](SUBMISSION.md)

An auditable, multi-agent portfolio simulator for **50 distinct client mandates across 504 trading days**. It combines market-regime sensing, constrained allocation, an independent pre-trade compliance gate, and realistic simulated execution costs. The dashboard makes account outcomes, policy headroom, stress runs, and repeatable assurance results easy to inspect.

> **Simulation only:** this project does not connect to a broker or place live trades. Performance figures are outputs from the included simulator and should be read as engineering evidence, not investment advice.

---

## At a glance

| | |
|---|---|
| Client set | 50 heterogeneous accounts across five investment archetypes |
| Horizon | 504 trading days (two simulated years) |
| Universe | 14 cross-asset instruments with risk and ESG metadata |
| Market paths | Normal, crash, and adversarial liquidity/stale-tick stress |
| Data feeds | Wide/long CSV and JSON, including unseen symbols |
| Safety evidence | Pytest, property-based checks, and full-horizon scenario runs |
| Default local runtime | Python 3.10; exact package versions are pinned |

## How a portfolio decision is made

```mermaid
flowchart LR
    M[Market bars or external feed] --> S[Market regime agent]
    S --> C[Client profiler and IPS]
    C --> O[Constrained optimizer]
    O --> G{Independent compliance gate}
    G -->|Approved quantity| E[Execution and settlement]
    G -->|Veto or projection| A[Compliance audit log]
    E --> R[Reconciled account and benchmark report]
    A --> R
    R --> D[CLI and interactive dashboard]
```

The five agents use typed domain models. The optimizer solves constrained mean-variance allocations with an analytical-gradient SLSQP objective and a defensive fallback. The separate compliance guard applies suitability, concentration, cash, liquidity, drawdown, and IPS-change controls before orders reach the simulator. Execution settles sells before buys and accounts for spread and market-impact costs.

## Run it locally

Use Python 3.10 for the pinned benchmark environment.

### Windows PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.main --accounts 50 --days 504 --seed 42
```

### macOS / Linux

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.main --accounts 50 --days 504 --seed 42
```

Docker runs the same default benchmark:

```bash
docker build -t yubi-p5-portfolio .
docker run --rm yubi-p5-portfolio
```

The CI workflow runs the full test suite, checks the 50 × 504 CLI path against the three-minute limit, and builds/runs the container.

## Explore the dashboard

Start the API and dashboard locally:

```bash
python -m src.main --serve --host 127.0.0.1 --port 7860
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860). The dashboard includes:

- Portfolio KPIs, regime mix, account search, and archetype filters.
- NAV versus 60/40 and equal-weight benchmarks, drawdown against the selected IPS ceiling, and allocation weights.
- **Mandate headroom** for single-position, sector, equity, and cash-reserve limits, with the tightest buffer called out.
- A six-run assurance matrix: three market scenarios × two deterministic seeds, each with 50 accounts and 504 days. Results include breach and unsuitable-trade counts and can be downloaded as JSON. The six runs are sequential and may take about three to four minutes in total.
- CSV/JSON upload for external price feeds.

Choose a scenario and seed, then select **Run Simulation** for a single full-horizon run. The audit uses the selected seed and a second seed offset by 81.

## Stress and feed examples

```bash
python -m src.main --scenario crash --seed 123
python -m src.main --scenario adversarial --seed 123
python -m src.main --market-data path/to/prices.csv --accounts 50
python -m src.main --market-data path/to/prices.json --output-json output/report.json
```

The loader supports wide CSV (`date,symbol_a,symbol_b`), long CSV (`date,symbol,price` with optional volume/spread), and JSON bar records. Invalid or non-positive prices are replaced with the last valid tick and marked stale; stale assets are not traded. Unknown symbols receive conservative default metadata rather than a hardcoded symbol lookup.

Run the automated suite with:

```bash
python -m pytest -v
```

## Deployment

The dashboard is deployed at [autonomous-portfolio-management-sys.vercel.app](https://autonomous-portfolio-management-sys.vercel.app/). Vercel rebuilds from the connected GitHub branch after each push. The Vercel Python runtime currently uses **Python 3.12** as selected by `.python-version`; local benchmarks and CI use **Python 3.10**. Keep this runtime difference visible when reporting results against a strict Python 3.10 requirement.

The app returns each report with its account chart snapshots so dashboard navigation stays consistent across serverless instances. Vercel does not provide durable report history here: a page reload may initialize a fresh default report, and separate visitors do not share uploaded-feed results. The scenario audit keeps its six result rows in the current browser session and downloads them as a JSON file.

## Project map

```text
src/domain/       Typed assets, accounts, orders, fills, and reports
src/market/       Multi-regime simulator and CSV/JSON feed loader
src/agents/       Market, client, optimizer, compliance, and execution agents
src/engine/       Daily orchestration, TWR metrics, and benchmarks
src/api/          FastAPI routes and report serialization
src/web/static/   Zero-build dashboard (HTML, CSS, JavaScript)
tests/            Unit, invariant, property, and adversarial checks
SUBMISSION.md     Eight-section challenge report (max 800 words)
```

## Submission checklist

Before the challenge freeze, replace `<PUBLIC_GITHUB_REPO_URL>` and `<EXACT_FROZEN_GIT_SHA>` in `SUBMISSION.md`. Keep the submitted branch unchanged after the published cutoff.
