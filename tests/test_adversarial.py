"""Adversarial stress scenarios, rogue order injection, and out-of-sample feed generalization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.agents.compliance_guard import ComplianceGuardAgent
from src.agents.optimizer_agent import is_asset_eligible
from src.domain.models import (
    ClientAccount,
    ClientArchetype,
    IPSConstraints,
    MarketBar,
    MarketRegime,
    OrderSide,
    ProposedOrder,
)
from src.engine.orchestrator import PortfolioSimulationOrchestrator
from src.market.loader import load_external_market
from src.market.universe import DEFAULT_UNIVERSE, build_asset_map


@pytest.mark.parametrize("scenario", ["crash", "adversarial"])
def test_stress_and_adversarial_market_zero_breaches(scenario: str) -> None:
    orch = PortfolioSimulationOrchestrator(rebalance_freq=5)
    res = orch.run(num_accounts=50, num_days=504, seed=123, scenario=scenario)

    assert res.total_compliance_breaches == 0
    assert res.total_unsuitable_trades == 0
    assert res.max_accounting_residual < 1e-6
    assert res.min_cash_observed >= 0.0
    assert res.total_compliance_interventions > 0


def test_rogue_optimizer_orders_completely_neutralized() -> None:
    guard = ComplianceGuardAgent(DEFAULT_UNIVERSE)
    asset_map = build_asset_map(DEFAULT_UNIVERSE)
    ips = IPSConstraints(
        max_risk_tier=2,
        excluded_sectors=("Energy", "Technology"),
        min_esg_score=65.0,
        max_single_asset_weight=0.25,
        max_sector_weight=0.40,
        min_cash_ratio=0.10,
        max_equity_weight=0.25,
        min_bond_weight=0.40,
        max_drawdown_limit=0.08,
        max_adv_participation=0.05,
    )
    acc = ClientAccount(
        account_id="ADV-001",
        client_name="Conservative Drawdown Test",
        archetype=ClientArchetype.CONSERVATIVE_RETIREE,
        initial_cash=500_000.0,
        cash=500_000.0,
        holdings={},
        ips=ips,
        peak_nav=500_000.0,
        nav=500_000.0,
        twr_index=0.92,  # 8% drawdown -> >= 85% of 8% limit triggers circuit breaker!
        peak_twr=1.0,
    )
    prices = {a.symbol: a.initial_price for a in DEFAULT_UNIVERSE}
    volumes = {a.symbol: a.adv_shares for a in DEFAULT_UNIVERSE}
    spreads = {a.symbol: a.base_spread_bps for a in DEFAULT_UNIVERSE}
    bar = MarketBar(
        day=50,
        date_str="2024-03-12",
        prices=prices,
        volumes=volumes,
        spreads_bps=spreads,
        regime=MarketRegime.CRASH,
        stale_symbols=("SOV_BOND_10Y",),
    )

    rogue_orders = [
        ProposedOrder("ADV-001", "EM_EQ", OrderSide.BUY, 5000.0, 0.50),         # Risk tier 5 > 2
        ProposedOrder("ADV-001", "ENERGY_ETF", OrderSide.BUY, 2000.0, 0.30),    # Excluded + low ESG
        ProposedOrder("ADV-001", "SOV_BOND_10Y", OrderSide.BUY, 1000.0, 0.20),  # Stale price
        ProposedOrder("ADV-001", "CONS_STAPLE", OrderSide.SELL, 500.0, 0.0),    # Naked short sell
        ProposedOrder("ADV-001", "TBILL_3M", OrderSide.BUY, 1_000_000.0, 0.99), # Exceeds cash & concentration
    ]

    approved, events = guard.validate_and_filter(acc, rogue_orders, bar)
    assert len(events) >= 4
    for order in approved:
        assert order.side == OrderSide.BUY
        assert order.symbol != "SOV_BOND_10Y"
        assert is_asset_eligible(asset_map[order.symbol], acc)
        assert order.quantity * prices[order.symbol] <= ips.max_single_asset_weight * acc.nav + 1e-3


def test_out_of_sample_external_csv_generalization(tmp_path: Path) -> None:
    rng = np.random.default_rng(777)
    symbols = ["TBILL_3M", "SOV_BOND_10Y", "OOS_EQUITY_A", "OOS_EQUITY_B", "GOLD_ETF"]
    prices = np.array([100.0, 100.0, 150.0, 80.0, 185.0])
    lines = ["date," + ",".join(symbols)]
    for day in range(120):
        if day > 0:
            rets = rng.normal(0.0002, [0.0005, 0.004, 0.015, 0.018, 0.009])
            prices = np.maximum(prices * np.exp(rets), 1.0)
        row = [f"2025-{(day // 21) + 1:02d}-{(day % 21) + 1:02d}"] + [
            "NaN" if (day == 45 and i == 2) else f"{prices[i]:.4f}" for i in range(len(symbols))
        ]
        lines.append(",".join(row))

    csv_path = tmp_path / "oos_feed.csv"
    csv_path.write_text("\n".join(lines), encoding="utf-8")

    bars, assets = load_external_market(csv_path)
    orch = PortfolioSimulationOrchestrator(assets=assets, rebalance_freq=5)
    res = orch.run(num_accounts=50, num_days=len(bars), seed=2025, external_bars=bars)

    assert res.total_accounts == 50
    assert res.total_days == 120
    assert res.total_compliance_breaches == 0
    assert res.total_unsuitable_trades == 0
    assert res.max_accounting_residual < 1e-6
