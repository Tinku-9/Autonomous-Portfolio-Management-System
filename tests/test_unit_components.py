"""Unit tests for market sensing, external feed sanitization, execution settlement, and FastAPI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from src.agents.execution_agent import ExecutionSettlementAgent
from src.agents.market_agent import MarketRegimeAgent
from src.api.server import app
from src.domain.models import (
    ApprovedOrder,
    ClientAccount,
    ClientArchetype,
    IPSConstraints,
    MarketBar,
    MarketRegime,
    OrderSide,
)
from src.market.loader import load_external_market
from src.market.simulator import simulate_market
from src.market.universe import DEFAULT_UNIVERSE


def test_market_agent_covariance_is_symmetric_and_psd() -> None:
    bars = simulate_market(num_days=90, seed=11, scenario="crash")
    agent = MarketRegimeAgent(DEFAULT_UNIVERSE)
    last_sig = None
    for bar in bars:
        last_sig = agent.observe_and_signal(bar)
    assert last_sig is not None
    cov = np.array(last_sig.cov_matrix, dtype=float)
    assert np.allclose(cov, cov.T, atol=1e-10)
    eigvals = np.linalg.eigvalsh(cov)
    assert np.all(eigvals > 0.0)


def test_execution_agent_sells_before_buys_and_preserves_cash() -> None:
    ips = IPSConstraints(
        max_risk_tier=4,
        excluded_sectors=(),
        min_esg_score=20.0,
        max_single_asset_weight=0.5,
        max_sector_weight=0.7,
        min_cash_ratio=0.05,
        max_equity_weight=0.8,
        min_bond_weight=0.1,
        max_drawdown_limit=0.2,
    )
    acc = ClientAccount(
        account_id="TEST-001",
        client_name="Test Client",
        archetype=ClientArchetype.BALANCED_GROWTH,
        initial_cash=10_000.0,
        cash=600.0,  # Below buy cost unless sell executes first
        holdings={"SOV_BOND_10Y": 94.0},
        ips=ips,
        peak_nav=10_000.0,
        nav=10_000.0,
    )
    bar = MarketBar(
        day=1,
        date_str="2024-01-03",
        prices={"SOV_BOND_10Y": 100.0, "TECH_ETF": 100.0},
        volumes={"SOV_BOND_10Y": 1_000_000.0, "TECH_ETF": 1_000_000.0},
        spreads_bps={"SOV_BOND_10Y": 2.0, "TECH_ETF": 3.0},
        regime=MarketRegime.NORMAL,
    )
    # Buy placed BEFORE sell intentionally to prove ExecutionSettlementAgent reorders sells first
    orders = [
        ApprovedOrder("TEST-001", "TECH_ETF", OrderSide.BUY, 30.0, "REBALANCE"),
        ApprovedOrder("TEST-001", "SOV_BOND_10Y", OrderSide.SELL, 50.0, "REBALANCE"),
    ]
    fills = ExecutionSettlementAgent().execute_orders(acc, orders, bar)
    assert len(fills) == 2
    assert fills[0].side == OrderSide.SELL
    assert fills[1].side == OrderSide.BUY
    assert acc.cash >= 0.0
    assert abs(acc.holdings["SOV_BOND_10Y"] - 44.0) < 1e-6
    assert abs(acc.holdings["TECH_ETF"] - 30.0) < 1e-6


def test_external_loader_sanitizes_corrupted_ticks(tmp_path: Path) -> None:
    csv_path = tmp_path / "out_of_sample.csv"
    csv_path.write_text(
        "date,TBILL_3M,TECH_ETF,CUSTOM_EQ\n"
        "2025-01-02,100.0,180.0,50.0\n"
        "2025-01-03,100.1,NaN,-10.0\n"
        "2025-01-04,100.2,182.5,51.5\n",
        encoding="utf-8",
    )
    bars, assets = load_external_market(csv_path)
    assert len(bars) == 3
    assert len(assets) == 3
    assert set(bars[1].stale_symbols) == {"TECH_ETF", "CUSTOM_EQ"}
    assert bars[1].prices["TECH_ETF"] == 180.0
    assert bars[1].prices["CUSTOM_EQ"] == 50.0

    json_path = tmp_path / "feed.json"
    json_path.write_text(
        json.dumps(
            [
                {"date": "2025-01-02", "prices": {"TBILL_3M": 100.0, "SOV_BOND_10Y": 100.0}},
                {"date": "2025-01-03", "prices": {"TBILL_3M": 100.02, "SOV_BOND_10Y": 0.0}},
            ]
        ),
        encoding="utf-8",
    )
    jbars, _ = load_external_market(json_path)
    assert jbars[1].stale_symbols == ("SOV_BOND_10Y",)
    assert jbars[1].prices["SOV_BOND_10Y"] == 100.0


def test_fastapi_endpoints() -> None:
    client = TestClient(app)
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    sim = client.post(
        "/api/simulate",
        json={"accounts": 10, "days": 60, "seed": 7, "scenario": "crash", "rebalance_freq": 5},
    )
    assert sim.status_code == 200
    body = sim.json()
    assert body["total_accounts"] == 10
    assert body["total_compliance_breaches"] == 0
    assert body["total_unsuitable_trades"] == 0

    detail = client.get("/api/accounts/ACC-001")
    assert detail.status_code == 200
    assert len(detail.json()["account"]["nav_history"]) == 60
