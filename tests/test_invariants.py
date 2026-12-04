"""Empirical invariant verification tests across full 50-account, 2-year horizons."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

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
from src.market.universe import DEFAULT_UNIVERSE, build_asset_map


@pytest.mark.parametrize("seed", [42, 99])
def test_full_two_year_50_accounts_zero_breaches(seed: int) -> None:
    orch = PortfolioSimulationOrchestrator(rebalance_freq=5)
    res = orch.run(num_accounts=50, num_days=504, seed=seed, scenario="normal")

    assert res.total_accounts == 50
    assert res.total_days == 504
    assert res.total_account_days == 25_200
    assert res.runtime_seconds < 180.0
    assert res.total_compliance_breaches == 0
    assert res.total_unsuitable_trades == 0
    assert res.max_accounting_residual < 1e-6
    assert res.min_cash_observed >= 0.0

    # Verify every account's final holdings strictly satisfy its active IPS
    asset_map = build_asset_map(DEFAULT_UNIVERSE)
    for acc in res.accounts:
        assert acc.compliance_breaches == 0
        assert acc.unsuitable_trades == 0
        for sym, weight_pct in acc.final_weights.items():
            if sym == "CASH":
                assert weight_pct + 0.5 >= acc.ips["min_cash_ratio"] * 100.0
                continue
            asset = asset_map[sym]
            assert asset.risk_tier <= acc.ips["max_risk_tier"]
            assert asset.sector not in acc.ips["excluded_sectors"]
            assert asset.esg_score >= acc.ips["min_esg_score"]
            assert weight_pct <= acc.ips["max_single_asset_weight"] * 100.0 + 1.5


@settings(max_examples=40)
@given(
    max_risk_tier=st.integers(min_value=1, max_value=5),
    min_cash=st.floats(min_value=0.02, max_value=0.25),
    max_single=st.floats(min_value=0.10, max_value=0.40),
    req_qty=st.floats(min_value=1.0, max_value=50_000.0),
)
def test_compliance_guard_property_never_passes_unsuitable_or_negative_cash(
    max_risk_tier: int,
    min_cash: float,
    max_single: float,
    req_qty: float,
) -> None:
    guard = ComplianceGuardAgent(DEFAULT_UNIVERSE)
    asset_map = build_asset_map(DEFAULT_UNIVERSE)
    ips = IPSConstraints(
        max_risk_tier=max_risk_tier,
        excluded_sectors=("Energy",),
        min_esg_score=50.0,
        max_single_asset_weight=max_single,
        max_sector_weight=0.50,
        min_cash_ratio=min_cash,
        max_equity_weight=0.75,
        min_bond_weight=0.10,
        max_drawdown_limit=0.20,
        max_adv_participation=0.05,
    )
    acc = ClientAccount(
        account_id="PROP-001",
        client_name="Hypothesis Client",
        archetype=ClientArchetype.BALANCED_GROWTH,
        initial_cash=100_000.0,
        cash=100_000.0,
        holdings={"ENERGY_ETF": 10.0},  # Intentionally excluded sector held before validation
        ips=ips,
        peak_nav=100_000.0,
        nav=100_000.0,
    )
    prices = {a.symbol: a.initial_price for a in DEFAULT_UNIVERSE}
    volumes = {a.symbol: a.adv_shares for a in DEFAULT_UNIVERSE}
    spreads = {a.symbol: a.base_spread_bps for a in DEFAULT_UNIVERSE}
    bar = MarketBar(0, "2024-01-02", prices, volumes, spreads, MarketRegime.NORMAL)

    # Attempt to buy every asset (including ineligible ones) and short an unheld asset
    proposed = [
        ProposedOrder("PROP-001", a.symbol, OrderSide.BUY, req_qty, 0.25)
        for a in DEFAULT_UNIVERSE
    ] + [ProposedOrder("PROP-001", "TECH_ETF", OrderSide.SELL, 500.0, 0.0)]

    approved, _ = guard.validate_and_filter(acc, proposed, bar)

    total_buy_cost = 0.0
    for order in approved:
        asset = asset_map[order.symbol]
        if order.side == OrderSide.BUY:
            assert is_asset_eligible(asset, acc)
            assert order.quantity <= ips.max_adv_participation * volumes[order.symbol] + 1e-6
            assert (order.quantity * prices[order.symbol]) <= max_single * acc.compute_nav(prices) + 1e-3
            total_buy_cost += order.quantity * prices[order.symbol]
        else:
            assert order.quantity <= acc.holdings.get(order.symbol, 0.0) + 1e-6

    sell_proceeds = sum(
        o.quantity * prices[o.symbol] for o in approved if o.side == OrderSide.SELL
    )
    assert acc.cash + sell_proceeds - total_buy_cost >= min_cash * acc.compute_nav(prices) - 1.0
