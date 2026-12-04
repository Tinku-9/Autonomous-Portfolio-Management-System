# Yubi Engineering Campus Challenge — Problem 5: Autonomous Portfolio Management System

Multi-agent continuous asset management engine managing **50 heterogeneous client accounts** over a **simulated 2-year horizon (504 trading days)** with **zero compliance breaches**, **zero unsuitable trades**, strict atomic accounting invariants, out-of-sample CSV/JSON feed ingestion, and an interactive FastAPI web dashboard.

## Architecture Flow

```text
Market Simulator / External CSV-JSON Feed
   │
   ▼
[1. MarketRegimeAgent]        ──► Shrunk EWMA Covariance (PSD) + Regime Sensing + Expected Returns
   │
[2. ClientProfilerAgent]      ──► 50 Heterogeneous Accounts + Cashflows + Dynamic Mid-Horizon IPS
   │
   ▼
[3. PortfolioOptimizerAgent]  ──► Constrained MVO (SLSQP + Analytical Jac) + Risk-Parity Fallback
   │
   ▼
[4. ComplianceGuardAgent]     ──► Zero-Trust Pre-Trade Hard Gate (7 Invariants + Feasible Projection)
   │
   ▼
[5. ExecutionSettlementAgent] ──► Sells-Before-Buys + Square-Root Slippage + Atomic Cash Ledger
   │
   ▼
CLI Benchmark Report / FastAPI + Interactive Web Dashboard
```

## One-Command Execution (< 3 Minutes)

### Using Docker (Recommended for Automated Evaluation)
```bash
docker build -t yubi-p5-portfolio . && docker run --rm yubi-p5-portfolio
```

### Using Python (Local Environment)
```bash
pip install -r requirements.txt && python -m src.main --accounts 50 --days 504 --seed 42
```

### Stress & Out-of-Sample Options
```bash
# Run crash or adversarial stress scenarios
python -m src.main --scenario crash
python -m src.main --scenario adversarial

# Inject external out-of-sample CSV or JSON market feed
python -m src.main --market-data path/to/market_prices.csv

# Run automated unit, property-based, adversarial, and invariant test suite
pytest -v
```

## Interactive Web Dashboard & Free Public Deployment

Start the web dashboard locally at `http://127.0.0.1:7860`:
```bash
python -m src.main --serve --host 0.0.0.0 --port 7860
```

### Free Public Hosting (Render / Hugging Face Spaces)
1. **Render (Free Docker Web Service)**: Push this repository to GitHub, connect it on [Render](https://render.com) as a **Blueprint** or **Web Service**; [`render.yaml`](render.yaml) configures the free-tier Docker build, `$PORT` binding, and `/health` check automatically.
2. **Hugging Face Spaces (Docker SDK)**: Create a new Docker Space pointing to this repository (`EXPOSE 7860`); set the Space startup command or `CMD` override to `uvicorn src.api.server:app --host 0.0.0.0 --port 7860`.

## Repository Layout
```text
├── README.md               # Execution commands & architecture overview
├── SUBMISSION.md           # <= 800-word technical report (8 required sections)
├── Dockerfile              # Pinned Python 3.10-slim container definition
├── pyproject.toml          # Project metadata & pinned dependencies
├── requirements.txt        # Exact == pinned lockfile for deterministic builds
├── render.yaml             # Free public web deployment specification
├── Makefile                # Convenience targets (run, test, serve, docker-run)
├── src/                    # Modular multi-agent codebase & FastAPI dashboard
└── tests/                  # Automated unit, Hypothesis property, adversarial & invariant tests
```
