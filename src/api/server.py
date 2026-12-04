"""FastAPI server exposing simulation API, CSV/JSON upload, and interactive dashboard."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.domain.models import SimulationResult
from src.engine.orchestrator import PortfolioSimulationOrchestrator
from src.market.loader import load_external_market

STATIC_DIR = Path(__file__).resolve().parent.parent / "web" / "static"

app = FastAPI(
    title="Yubi Autonomous Portfolio Management System (P5)",
    version="1.0.0",
    description="Multi-agent continuous portfolio management with zero-breach compliance invariants.",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_state_lock = Lock()
_latest_result: Optional[SimulationResult] = None


class SimulationRequest(BaseModel):
    accounts: int = Field(default=50, ge=1, le=200)
    days: int = Field(default=504, ge=20, le=1008)
    seed: int = Field(default=42, ge=0, le=1_000_000)
    scenario: str = Field(default="normal", pattern="^(normal|crash|adversarial)$")
    rebalance_freq: int = Field(default=5, ge=1, le=21)


def _get_or_init_result() -> SimulationResult:
    global _latest_result
    with _state_lock:
        if _latest_result is None:
            orch = PortfolioSimulationOrchestrator(rebalance_freq=5)
            _latest_result = orch.run(num_accounts=50, num_days=504, seed=42, scenario="normal")
        return _latest_result


def _serialize_summary_payload(res: SimulationResult) -> Dict[str, Any]:
    """Serialize aggregate metrics + lightweight account rows for fast UI rendering."""
    light_accounts = [
        {
            "account_id": a.account_id,
            "client_name": a.client_name,
            "archetype": a.archetype,
            "initial_nav": a.initial_nav,
            "final_nav": a.final_nav,
            "net_flows": a.net_flows,
            "total_return_pct": a.total_return_pct,
            "annualized_return_pct": a.annualized_return_pct,
            "annualized_vol_pct": a.annualized_vol_pct,
            "sharpe_ratio": a.sharpe_ratio,
            "sortino_ratio": a.sortino_ratio,
            "max_drawdown_pct": a.max_drawdown_pct,
            "calmar_ratio": a.calmar_ratio,
            "total_trades": a.total_trades,
            "total_turnover_pct": a.total_turnover_pct,
            "total_tx_costs": a.total_tx_costs,
            "compliance_interventions": a.compliance_interventions,
            "compliance_breaches": a.compliance_breaches,
            "unsuitable_trades": a.unsuitable_trades,
            "ips": a.ips,
            "final_weights": a.final_weights,
            "policy_headroom": a.policy_headroom,
        }
        for a in res.accounts
    ]
    # Include chart inputs in the same response as the aggregate report. Vercel may
    # route the next request to another function instance, where in-memory state is absent.
    account_details = [
        {
            "account_id": a.account_id,
            "archetype": a.archetype,
            "ips": a.ips,
            "final_weights": a.final_weights,
            "policy_headroom": a.policy_headroom,
            "nav_history": a.nav_history,
            "drawdown_history": a.drawdown_history,
            "events": a.events[:100],
        }
        for a in res.accounts
    ]

    # Sample regime timeline into concise regime distribution
    regime_counts: Dict[str, int] = {}
    for r in res.regimes:
        regime_counts[r] = regime_counts.get(r, 0) + 1

    return {
        "config": res.config,
        "runtime_seconds": res.runtime_seconds,
        "latency_p50_ms": res.latency_p50_ms,
        "latency_p95_ms": res.latency_p95_ms,
        "latency_p99_ms": res.latency_p99_ms,
        "total_accounts": res.total_accounts,
        "total_days": res.total_days,
        "total_account_days": res.total_account_days,
        "total_aum_initial": res.total_aum_initial,
        "total_aum_final": res.total_aum_final,
        "mean_sharpe": res.mean_sharpe,
        "mean_sortino": res.mean_sortino,
        "mean_max_drawdown_pct": res.mean_max_drawdown_pct,
        "total_trades": res.total_trades,
        "total_compliance_interventions": res.total_compliance_interventions,
        "total_compliance_breaches": res.total_compliance_breaches,
        "total_unsuitable_trades": res.total_unsuitable_trades,
        "max_accounting_residual": res.max_accounting_residual,
        "min_cash_observed": res.min_cash_observed,
        "regime_counts": regime_counts,
        "dates": res.dates,
        "regimes": res.regimes,
        "benchmarks": [asdict(b) for b in res.benchmarks],
        "accounts": light_accounts,
        "account_details": account_details,
        "compliance_log_sample": res.compliance_log_sample[:100],
    }


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": "yubi-p5-autonomous-portfolio"}


@app.get("/")
def index() -> FileResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Dashboard static files not found.")
    return FileResponse(str(index_file))


@app.get("/api/report/latest")
def get_latest_report() -> Dict[str, Any]:
    res = _get_or_init_result()
    return _serialize_summary_payload(res)


@app.get("/api/accounts/{account_id}")
def get_account_detail(account_id: str) -> Dict[str, Any]:
    res = _get_or_init_result()
    for acc in res.accounts:
        if acc.account_id == account_id:
            return {
                "dates": res.dates,
                "regimes": res.regimes,
                "benchmarks": [asdict(b) for b in res.benchmarks],
                "account": asdict(acc),
            }
    raise HTTPException(status_code=404, detail=f"Account '{account_id}' not found.")


@app.post("/api/simulate")
def run_simulation(req: SimulationRequest) -> Dict[str, Any]:
    global _latest_result
    orch = PortfolioSimulationOrchestrator(rebalance_freq=req.rebalance_freq)
    result = orch.run(
        num_accounts=req.accounts,
        num_days=req.days,
        seed=req.seed,
        scenario=req.scenario,
    )
    with _state_lock:
        _latest_result = result
    return _serialize_summary_payload(result)


@app.post("/api/simulate/upload")
async def run_external_feed_simulation(
    file: UploadFile = File(...),
    accounts: int = Query(default=50, ge=1, le=200),
    seed: int = Query(default=42, ge=0, le=1_000_000),
) -> Dict[str, Any]:
    global _latest_result
    suffix = Path(file.filename or "feed.csv").suffix.lower()
    if suffix not in (".csv", ".json"):
        raise HTTPException(status_code=400, detail="Only .csv and .json market feeds are supported.")

    content = await file.read()
    with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        bars, assets = load_external_market(tmp_path)
        orch = PortfolioSimulationOrchestrator(assets=assets, rebalance_freq=5)
        result = orch.run(
            num_accounts=accounts,
            num_days=len(bars),
            seed=seed,
            scenario="external",
            external_bars=bars,
        )
        with _state_lock:
            _latest_result = result
        return _serialize_summary_payload(result)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse/simulate feed: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)
