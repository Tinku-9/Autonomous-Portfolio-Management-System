"""Multi-agent portfolio management simulation orchestrator."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import asdict
from typing import Dict, List, Optional

import numpy as np

from src.agents.client_agent import ClientProfilerAgent
from src.agents.compliance_guard import ComplianceGuardAgent, audit_post_trade_invariants
from src.agents.execution_agent import ExecutionSettlementAgent
from src.agents.market_agent import MarketRegimeAgent
from src.agents.optimizer_agent import PortfolioOptimizerAgent, is_asset_eligible
from src.domain.models import (
    AccountSummary,
    Asset,
    AssetClass,
    ClientAccount,
    ComplianceEvent,
    MarketBar,
    OrderSide,
    SimulationResult,
)
from src.engine.metrics import build_default_benchmarks, compute_twr_metrics
from src.market.simulator import simulate_market
from src.market.universe import DEFAULT_UNIVERSE, build_asset_map


class PortfolioSimulationOrchestrator:
    """Coordinates Market, Profiler, Optimizer, ComplianceGuard, and Execution agents."""

    def __init__(
        self,
        assets: Optional[List[Asset]] = None,
        rebalance_freq: int = 5,
    ) -> None:
        self.assets = assets if assets is not None else DEFAULT_UNIVERSE
        self.asset_map = build_asset_map(self.assets)
        self.rebalance_freq = rebalance_freq

        self.market_agent = MarketRegimeAgent(self.assets)
        self.profiler_agent = ClientProfilerAgent()
        self.optimizer_agent = PortfolioOptimizerAgent(self.assets)
        self.compliance_guard = ComplianceGuardAgent(self.assets)
        self.execution_agent = ExecutionSettlementAgent()

    def _has_ips_drift_or_violation(self, account: ClientAccount, bar: MarketBar) -> bool:
        """Fast O(N_assets) daily check to trigger immediate rebalance if passive drift nears IPS bounds."""
        nav = account.compute_nav(bar.prices)
        if nav <= 0.0:
            return False
        ips = account.ips
        if (account.cash / nav) < ips.min_cash_ratio:
            return True

        sector_vals: Dict[str, float] = defaultdict(float)
        eq_val = 0.0
        for sym, qty in account.holdings.items():
            if qty <= 1e-8 or sym not in self.asset_map:
                continue
            a = self.asset_map[sym]
            if not is_asset_eligible(a, account):
                return True
            val = qty * bar.prices[sym]
            if (val / nav) > ips.max_single_asset_weight:
                return True
            sector_vals[a.sector] += val
            if a.asset_class == AssetClass.EQUITY:
                eq_val += val

        for sv in sector_vals.values():
            if (sv / nav) > ips.max_sector_weight:
                return True
        if (eq_val / nav) > ips.max_equity_weight:
            return True
        return False

    def run(
        self,
        num_accounts: int = 50,
        num_days: int = 504,
        seed: int = 42,
        scenario: str = "normal",
        external_bars: Optional[List[MarketBar]] = None,
    ) -> SimulationResult:
        t_start = time.perf_counter()

        bars = (
            external_bars
            if external_bars is not None
            else simulate_market(num_days=num_days, seed=seed, scenario=scenario, assets=self.assets)
        )
        actual_days = len(bars)
        accounts = self.profiler_agent.create_accounts(
            num_accounts=num_accounts, num_days=actual_days, seed=seed
        )

        # Per-account state tracking
        nav_histories: Dict[str, List[float]] = {a.account_id: [] for a in accounts}
        twr_histories: Dict[str, List[float]] = {a.account_id: [] for a in accounts}
        dd_histories: Dict[str, List[float]] = {a.account_id: [] for a in accounts}
        cash_w_histories: Dict[str, List[float]] = {a.account_id: [] for a in accounts}
        trade_counts: Dict[str, int] = {a.account_id: 0 for a in accounts}
        traded_volume: Dict[str, float] = {a.account_id: 0.0 for a in accounts}
        tx_costs: Dict[str, float] = {a.account_id: 0.0 for a in accounts}
        account_events: Dict[str, List[Dict[str, object]]] = {a.account_id: [] for a in accounts}
        account_breaches: Dict[str, int] = {a.account_id: 0 for a in accounts}
        account_unsuitable: Dict[str, int] = {a.account_id: 0 for a in accounts}
        prev_eod_nav: Dict[str, float] = {a.account_id: a.initial_cash for a in accounts}

        latencies_ns: List[int] = []
        compliance_log_sample: List[Dict[str, object]] = []
        max_residual = 0.0
        min_cash_observed = min(a.cash for a in accounts)
        prev_regime = None
        dates: List[str] = []
        regimes: List[str] = []

        for bar in bars:
            dates.append(bar.date_str)
            signal = self.market_agent.observe_and_signal(bar)
            regimes.append(signal.regime.value)
            regime_changed = prev_regime is not None and signal.regime != prev_regime
            prev_regime = signal.regime
            periodic_rebal = (bar.day == 0) or (bar.day % self.rebalance_freq == 0)

            for account in accounts:
                acc_t0 = time.perf_counter_ns()

                # 1. Mark-to-market pre-cashflow to update TWR cleanly
                if bar.day > 0 and prev_eod_nav[account.account_id] > 0.0:
                    pre_flow_nav = account.compute_nav(bar.prices)
                    daily_factor = pre_flow_nav / prev_eod_nav[account.account_id]
                    account.twr_index *= max(daily_factor, 1e-6)
                    account.peak_twr = max(account.peak_twr, account.twr_index)

                # 2. Check dynamic IPS updates & scheduled cashflow
                old_ips = account.ips
                cashflow = self.profiler_agent.apply_daily_lifecycle(account, bar.day)
                ips_changed = account.ips != old_ips

                # Positive contributions enter cash immediately; withdrawals raise cash first
                pending_withdrawal = 0.0
                if cashflow > 0.0:
                    account.cash += cashflow
                    account.cumulative_contributions += cashflow
                elif cashflow < 0.0:
                    pending_withdrawal = abs(cashflow)

                account.nav = account.compute_nav(bar.prices)
                account.peak_nav = max(account.peak_nav, account.nav)

                # 3. Determine whether optimization/rebalance is triggered today
                drift_trigger = self._has_ips_drift_or_violation(account, bar)
                dd_trigger = (
                    not account.circuit_breaker_active
                    and account.current_drawdown() >= 0.85 * account.ips.max_drawdown_limit
                )
                needs_rebalance = (
                    periodic_rebal
                    or regime_changed
                    or ips_changed
                    or drift_trigger
                    or dd_trigger
                    or abs(cashflow) > 0.0
                )

                events_today: List[ComplianceEvent] = []
                if needs_rebalance:
                    proposed = self.optimizer_agent.generate_orders(
                        account=account,
                        bar=bar,
                        signal=signal,
                        force_rebalance=(periodic_rebal or regime_changed or ips_changed or drift_trigger or dd_trigger),
                        pending_withdrawal=pending_withdrawal,
                    )
                    approved, events_today = self.compliance_guard.validate_and_filter(
                        account=account,
                        proposed=proposed,
                        bar=bar,
                        pending_withdrawal=pending_withdrawal,
                    )
                    fills = self.execution_agent.execute_orders(account, approved, bar)

                    for fill in fills:
                        trade_counts[account.account_id] += 1
                        traded_volume[account.account_id] += fill.gross_value
                        tx_costs[account.account_id] += fill.transaction_cost
                        if fill.side == OrderSide.BUY and not is_asset_eligible(
                            self.asset_map[fill.symbol], account
                        ):
                            account_unsuitable[account.account_id] += 1

                    for ev in events_today:
                        ev_dict = {
                            "day": ev.day,
                            "account_id": ev.account_id,
                            "symbol": ev.symbol,
                            "rule_code": ev.rule_code,
                            "severity": ev.severity.value,
                            "reason": ev.reason,
                            "requested_qty": round(ev.requested_qty, 4),
                            "approved_qty": round(ev.approved_qty, 4),
                        }
                        account_events[account.account_id].append(ev_dict)
                        if len(compliance_log_sample) < 250:
                            compliance_log_sample.append(ev_dict)

                # 4. Settle scheduled withdrawal safely without breaching cash reserve floor
                if pending_withdrawal > 0.0:
                    post_nav_est = max(0.0, account.compute_nav(bar.prices) - pending_withdrawal)
                    min_cash_keep = account.ips.min_cash_ratio * post_nav_est
                    max_payable = max(0.0, account.cash - min_cash_keep)
                    payout = min(pending_withdrawal, max_payable)
                    account.cash -= payout
                    account.cumulative_withdrawals += payout

                # 5. Post-settlement accounting reconciliation & invariant audit
                recomputed_nav = account.compute_nav(bar.prices)
                holdings_val = sum(
                    qty * bar.prices[sym] for sym, qty in account.holdings.items() if qty > 0.0
                )
                residual = abs(recomputed_nav - (account.cash + holdings_val))
                max_residual = max(max_residual, residual)
                min_cash_observed = min(min_cash_observed, account.cash)

                account.nav = recomputed_nav
                prev_eod_nav[account.account_id] = recomputed_nav

                # Check if any ineligible legacy asset is still awaiting ADV-constrained exit
                forced_pending = any(
                    (q > 1e-6 and sym in self.asset_map and not is_asset_eligible(self.asset_map[sym], account))
                    for sym, q in account.holdings.items()
                )
                b_cnt, u_cnt = audit_post_trade_invariants(
                    account, bar, self.asset_map, has_forced_exit_pending=forced_pending
                )
                account_breaches[account.account_id] += b_cnt
                account_unsuitable[account.account_id] += u_cnt

                # Record histories
                nav_histories[account.account_id].append(round(recomputed_nav, 2))
                twr_histories[account.account_id].append(round(account.twr_index, 6))
                dd_histories[account.account_id].append(round(account.current_drawdown() * 100.0, 2))
                cash_w_histories[account.account_id].append(
                    round((account.cash / recomputed_nav * 100.0) if recomputed_nav > 0 else 100.0, 2)
                )

                latencies_ns.append(time.perf_counter_ns() - acc_t0)

        runtime_s = time.perf_counter() - t_start
        lat_ms = np.asarray(latencies_ns, dtype=float) / 1_000_000.0
        p50, p95, p99 = (
            (float(np.percentile(lat_ms, 50)), float(np.percentile(lat_ms, 95)), float(np.percentile(lat_ms, 99)))
            if len(lat_ms) > 0
            else (0.0, 0.0, 0.0)
        )

        last_prices = bars[-1].prices if bars else {}
        summaries: List[AccountSummary] = []
        for acc in accounts:
            twr_stats = compute_twr_metrics(twr_histories[acc.account_id])
            final_nav = acc.nav
            avg_nav = float(np.mean(nav_histories[acc.account_id])) if nav_histories[acc.account_id] else acc.initial_cash
            turnover_pct = (traded_volume[acc.account_id] / max(avg_nav, 1.0)) * 100.0

            final_weights: Dict[str, float] = {"CASH": round((acc.cash / final_nav) * 100.0, 2) if final_nav > 0 else 100.0}
            nav_denominator = max(final_nav, 1e-12)
            max_single_weight = 0.0
            equity_weight = 0.0
            sector_weights: Dict[str, float] = defaultdict(float)
            for sym, qty in sorted(acc.holdings.items()):
                if qty > 1e-6 and sym in last_prices and final_nav > 0:
                    weight = qty * last_prices[sym] / nav_denominator
                    final_weights[sym] = round(weight * 100.0, 2)
                    max_single_weight = max(max_single_weight, weight)
                    asset = self.asset_map[sym]
                    sector_weights[asset.sector] += weight
                    if asset.asset_class == AssetClass.EQUITY:
                        equity_weight += weight

            policy_headroom = {
                "single_asset": round((acc.ips.max_single_asset_weight - max_single_weight) * 100.0, 2),
                "sector": round((acc.ips.max_sector_weight - max(sector_weights.values(), default=0.0)) * 100.0, 2),
                "equity": round((acc.ips.max_equity_weight - equity_weight) * 100.0, 2),
                "cash_reserve": round((acc.cash / nav_denominator - acc.ips.min_cash_ratio) * 100.0, 2),
            }

            summaries.append(
                AccountSummary(
                    account_id=acc.account_id,
                    client_name=acc.client_name,
                    archetype=acc.archetype.value,
                    initial_nav=round(acc.initial_cash, 2),
                    final_nav=round(final_nav, 2),
                    net_flows=round(acc.cumulative_contributions - acc.cumulative_withdrawals, 2),
                    total_return_pct=twr_stats["total_return_pct"],
                    annualized_return_pct=twr_stats["annualized_return_pct"],
                    annualized_vol_pct=twr_stats["annualized_vol_pct"],
                    sharpe_ratio=twr_stats["sharpe_ratio"],
                    sortino_ratio=twr_stats["sortino_ratio"],
                    max_drawdown_pct=twr_stats["max_drawdown_pct"],
                    calmar_ratio=twr_stats["calmar_ratio"],
                    total_trades=trade_counts[acc.account_id],
                    total_turnover_pct=round(turnover_pct, 2),
                    total_tx_costs=round(tx_costs[acc.account_id], 2),
                    compliance_interventions=len(account_events[acc.account_id]),
                    compliance_breaches=account_breaches[acc.account_id],
                    unsuitable_trades=account_unsuitable[acc.account_id],
                    ips=asdict(acc.ips),
                    final_weights=final_weights,
                    policy_headroom=policy_headroom,
                    nav_history=nav_histories[acc.account_id],
                    drawdown_history=dd_histories[acc.account_id],
                    cash_weight_history=cash_w_histories[acc.account_id],
                    events=account_events[acc.account_id],
                )
            )

        benchmarks = build_default_benchmarks(bars, self.assets)

        return SimulationResult(
            config={
                "accounts": num_accounts,
                "days": actual_days,
                "seed": seed,
                "scenario": scenario,
                "rebalance_freq": self.rebalance_freq,
                "universe_size": len(self.assets),
                "external_feed": external_bars is not None,
            },
            runtime_seconds=round(runtime_s, 3),
            latency_p50_ms=round(p50, 4),
            latency_p95_ms=round(p95, 4),
            latency_p99_ms=round(p99, 4),
            total_accounts=len(accounts),
            total_days=actual_days,
            total_account_days=len(accounts) * actual_days,
            total_aum_initial=round(sum(s.initial_nav for s in summaries), 2),
            total_aum_final=round(sum(s.final_nav for s in summaries), 2),
            mean_sharpe=round(float(np.mean([s.sharpe_ratio for s in summaries])), 3),
            mean_sortino=round(float(np.mean([s.sortino_ratio for s in summaries])), 3),
            mean_max_drawdown_pct=round(float(np.mean([s.max_drawdown_pct for s in summaries])), 2),
            total_trades=sum(s.total_trades for s in summaries),
            total_compliance_interventions=sum(s.compliance_interventions for s in summaries),
            total_compliance_breaches=sum(s.compliance_breaches for s in summaries),
            total_unsuitable_trades=sum(s.unsuitable_trades for s in summaries),
            max_accounting_residual=max_residual,
            min_cash_observed=round(min_cash_observed, 4),
            dates=dates,
            regimes=regimes,
            benchmarks=benchmarks,
            accounts=summaries,
            compliance_log_sample=compliance_log_sample,
        )
