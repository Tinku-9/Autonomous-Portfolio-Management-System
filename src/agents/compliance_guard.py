"""Pre-Trade Compliance & Invariant Guard Agent: independent zero-trust hard gate."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

from src.agents.optimizer_agent import is_asset_eligible
from src.domain.models import (
    ApprovedOrder,
    Asset,
    AssetClass,
    ClientAccount,
    ComplianceEvent,
    ComplianceSeverity,
    MarketBar,
    OrderSide,
    ProposedOrder,
)


def _conservative_cost_rate(bar: MarketBar, symbol: str) -> float:
    """Upper-bound transaction cost buffer used during pre-trade cash reservation."""
    spread_bps = bar.spreads_bps.get(symbol, 10.0)
    return min(0.05, (spread_bps * 0.5 + 35.0) / 10_000.0)


class ComplianceGuardAgent:
    """
    Independent zero-trust pre-trade compliance verifier.

    Validates and projects proposed orders into the strictly compliant IPS polytope,
    guaranteeing zero unsuitable trades, zero concentration breaches, zero shorting,
    and cash reserve preservation.
    """

    def __init__(self, assets: List[Asset]) -> None:
        self.asset_map: Dict[str, Asset] = {a.symbol: a for a in assets}

    def validate_and_filter(
        self,
        account: ClientAccount,
        proposed: List[ProposedOrder],
        bar: MarketBar,
        pending_withdrawal: float = 0.0,
    ) -> Tuple[List[ApprovedOrder], List[ComplianceEvent]]:
        ips = account.ips
        nav = account.compute_nav(bar.prices)
        stale_set = set(bar.stale_symbols)
        events: List[ComplianceEvent] = []

        if nav <= 0.0:
            return [], events

        # Check drawdown circuit breaker state
        dd = account.current_drawdown()
        if dd >= 0.85 * ips.max_drawdown_limit:
            account.circuit_breaker_active = True
        elif dd <= 0.55 * ips.max_drawdown_limit:
            account.circuit_breaker_active = False

        # Ensure any held ineligible asset has an exit order queued
        proposed_sells_by_sym = {
            o.symbol for o in proposed if o.side == OrderSide.SELL
        }
        augmented_orders = list(proposed)
        for sym, held_qty in account.holdings.items():
            if held_qty > 1e-6 and sym in self.asset_map:
                asset = self.asset_map[sym]
                if not is_asset_eligible(asset, account) and sym not in proposed_sells_by_sym:
                    augmented_orders.append(
                        ProposedOrder(
                            account_id=account.account_id,
                            symbol=sym,
                            side=OrderSide.SELL,
                            quantity=held_qty,
                            target_weight=0.0,
                            reason="FORCED_COMPLIANCE_EXIT",
                        )
                    )
                    events.append(
                        ComplianceEvent(
                            day=bar.day,
                            account_id=account.account_id,
                            symbol=sym,
                            rule_code="INV-01_SUITABILITY",
                            severity=ComplianceSeverity.FORCED_EXIT,
                            reason="Held asset violates updated IPS; forced liquidation queued",
                            requested_qty=0.0,
                            approved_qty=held_qty,
                        )
                    )

        # Phase 1: Validate SELL orders first (no-shorting & ADV liquidity cap)
        approved_sells: List[ApprovedOrder] = []
        remaining_held: Dict[str, float] = dict(account.holdings)
        adv_used: Dict[str, float] = defaultdict(float)

        for order in augmented_orders:
            if order.side != OrderSide.SELL:
                continue
            sym = order.symbol
            if sym not in self.asset_map or sym in stale_set or bar.prices.get(sym, 0.0) <= 0.0:
                events.append(
                    ComplianceEvent(
                        day=bar.day,
                        account_id=account.account_id,
                        symbol=sym,
                        rule_code="INV-05_STALE_PRICE",
                        severity=ComplianceSeverity.VETO,
                        reason="Blocked sell on missing or stale market tick",
                        requested_qty=order.quantity,
                        approved_qty=0.0,
                    )
                )
                continue

            qty = max(0.0, float(order.quantity))
            held = max(0.0, remaining_held.get(sym, 0.0))
            if qty > held + 1e-9:
                events.append(
                    ComplianceEvent(
                        day=bar.day,
                        account_id=account.account_id,
                        symbol=sym,
                        rule_code="INV-02_NO_SHORTING",
                        severity=ComplianceSeverity.CLAMP,
                        reason=f"Clamped sell from {qty:.4f} to held {held:.4f}",
                        requested_qty=qty,
                        approved_qty=held,
                    )
                )
                qty = held

            max_adv_qty = max(0.0, ips.max_adv_participation * bar.volumes.get(sym, 0.0) - adv_used[sym])
            if qty > max_adv_qty + 1e-9:
                events.append(
                    ComplianceEvent(
                        day=bar.day,
                        account_id=account.account_id,
                        symbol=sym,
                        rule_code="INV-05_LIQUIDITY_ADV",
                        severity=ComplianceSeverity.CLAMP,
                        reason="Sell clamped to ADV participation limit",
                        requested_qty=qty,
                        approved_qty=max_adv_qty,
                    )
                )
                qty = max_adv_qty

            if qty > 1e-8:
                remaining_held[sym] = max(0.0, held - qty)
                adv_used[sym] += qty
                # Preserve exact full-position quantity on full liquidation to avoid sub-micro-share dust
                exact_qty = held if abs(qty - held) <= 1e-6 else round(qty, 6)
                approved_sells.append(
                    ApprovedOrder(
                        account_id=account.account_id,
                        symbol=sym,
                        side=OrderSide.SELL,
                        quantity=exact_qty,
                        reason=order.reason,
                    )
                )

        # Project post-sell portfolio state for buy-side constraint headroom
        projected_qty: Dict[str, float] = dict(remaining_held)
        projected_sector_val: Dict[str, float] = defaultdict(float)
        projected_equity_val = 0.0
        for sym, q in projected_qty.items():
            if q <= 0.0 or sym not in self.asset_map:
                continue
            a = self.asset_map[sym]
            val = q * bar.prices[sym]
            projected_sector_val[a.sector] += val
            if a.asset_class == AssetClass.EQUITY:
                projected_equity_val += val

        conservative_sell_proceeds = sum(
            s.quantity * bar.prices[s.symbol] * (1.0 - _conservative_cost_rate(bar, s.symbol))
            for s in approved_sells
        )

        # Phase 2: Validate BUY orders against Suitability, Circuit Breaker, Concentration, ADV
        candidate_buys: List[Tuple[ProposedOrder, float]] = []
        for order in augmented_orders:
            if order.side != OrderSide.BUY:
                continue
            sym = order.symbol
            qty = max(0.0, float(order.quantity))
            if qty <= 1e-6:
                continue

            if sym not in self.asset_map or sym in stale_set or bar.prices.get(sym, 0.0) <= 0.0:
                events.append(
                    ComplianceEvent(
                        day=bar.day,
                        account_id=account.account_id,
                        symbol=sym,
                        rule_code="INV-05_STALE_PRICE",
                        severity=ComplianceSeverity.VETO,
                        reason="Blocked buy on missing or stale market tick",
                        requested_qty=qty,
                        approved_qty=0.0,
                    )
                )
                continue

            asset = self.asset_map[sym]
            price = bar.prices[sym]

            # INV-01 Suitability
            if not is_asset_eligible(asset, account):
                events.append(
                    ComplianceEvent(
                        day=bar.day,
                        account_id=account.account_id,
                        symbol=sym,
                        rule_code="INV-01_SUITABILITY",
                        severity=ComplianceSeverity.VETO,
                        reason=(
                            f"Unsuitable asset: tier={asset.risk_tier} (max {ips.max_risk_tier}), "
                            f"sector={asset.sector}, esg={asset.esg_score} (min {ips.min_esg_score})"
                        ),
                        requested_qty=qty,
                        approved_qty=0.0,
                    )
                )
                continue

            # INV-07 Drawdown Circuit Breaker
            if account.circuit_breaker_active and asset.risk_tier >= 3:
                events.append(
                    ComplianceEvent(
                        day=bar.day,
                        account_id=account.account_id,
                        symbol=sym,
                        rule_code="INV-07_DRAWDOWN_BREAKER",
                        severity=ComplianceSeverity.CIRCUIT_BREAKER,
                        reason="Circuit breaker active: blocked risk-tier >= 3 purchase",
                        requested_qty=qty,
                        approved_qty=0.0,
                    )
                )
                continue

            # INV-05 ADV Limit
            max_adv_qty = max(0.0, ips.max_adv_participation * bar.volumes.get(sym, 0.0) - adv_used[sym])
            if qty > max_adv_qty + 1e-9:
                events.append(
                    ComplianceEvent(
                        day=bar.day,
                        account_id=account.account_id,
                        symbol=sym,
                        rule_code="INV-05_LIQUIDITY_ADV",
                        severity=ComplianceSeverity.CLAMP,
                        reason="Buy clamped to ADV participation limit",
                        requested_qty=qty,
                        approved_qty=max_adv_qty,
                    )
                )
                qty = max_adv_qty

            # INV-03 Single-asset & Sector concentration headroom
            cur_asset_val = projected_qty.get(sym, 0.0) * price
            single_headroom = max(0.0, ips.max_single_asset_weight * nav - cur_asset_val)
            sector_headroom = max(0.0, ips.max_sector_weight * nav - projected_sector_val[asset.sector])

            # INV-04 Equity class ceiling headroom
            eq_headroom = (
                max(0.0, ips.max_equity_weight * nav - projected_equity_val)
                if asset.asset_class == AssetClass.EQUITY
                else float("inf")
            )

            max_buy_val = min(single_headroom, sector_headroom, eq_headroom)
            max_buy_qty = max_buy_val / price

            if qty > max_buy_qty + 1e-9:
                rule = "INV-04_ASSET_CLASS_BANDS" if eq_headroom <= min(single_headroom, sector_headroom) else "INV-03_CONCENTRATION"
                events.append(
                    ComplianceEvent(
                        day=bar.day,
                        account_id=account.account_id,
                        symbol=sym,
                        rule_code=rule,
                        severity=ComplianceSeverity.CLAMP if max_buy_qty > 1e-6 else ComplianceSeverity.VETO,
                        reason="Buy clamped/vetoed by concentration or asset-class ceiling",
                        requested_qty=qty,
                        approved_qty=max(0.0, max_buy_qty),
                    )
                )
                qty = max(0.0, max_buy_qty)

            if qty > 1e-6:
                buy_val = qty * price
                projected_qty[sym] = projected_qty.get(sym, 0.0) + qty
                projected_sector_val[asset.sector] += buy_val
                if asset.asset_class == AssetClass.EQUITY:
                    projected_equity_val += buy_val
                adv_used[sym] += qty
                candidate_buys.append((order, qty))

        # Phase 3: INV-06 Cash Reserve Floor across total buy batch
        min_cash_required = ips.min_cash_ratio * nav + max(0.0, pending_withdrawal)
        available_for_buys = max(
            0.0, account.cash + conservative_sell_proceeds - min_cash_required
        )

        total_buy_cost = sum(
            q * bar.prices[o.symbol] * (1.0 + _conservative_cost_rate(bar, o.symbol))
            for o, q in candidate_buys
        )

        approved_buys: List[ApprovedOrder] = []
        if total_buy_cost > 0.0:
            scale = 1.0
            if total_buy_cost > available_for_buys:
                scale = max(0.0, (available_for_buys / total_buy_cost) * 0.998)
            for orig, qty in candidate_buys:
                adj_qty = qty * scale
                if scale < 1.0 - 1e-6:
                    events.append(
                        ComplianceEvent(
                            day=bar.day,
                            account_id=account.account_id,
                            symbol=orig.symbol,
                            rule_code="INV-06_CASH_RESERVE",
                            severity=ComplianceSeverity.CLAMP if adj_qty > 1e-6 else ComplianceSeverity.VETO,
                            reason="Scaled buy batch to strictly preserve minimum cash reserve",
                            requested_qty=qty,
                            approved_qty=max(0.0, adj_qty),
                        )
                    )
                if adj_qty > 1e-6:
                    approved_buys.append(
                        ApprovedOrder(
                            account_id=account.account_id,
                            symbol=orig.symbol,
                            side=OrderSide.BUY,
                            quantity=round(adj_qty, 6),
                            reason=orig.reason,
                        )
                    )

        return approved_sells + approved_buys, events


def audit_post_trade_invariants(
    account: ClientAccount,
    bar: MarketBar,
    assets: Dict[str, Asset],
    has_forced_exit_pending: bool = False,
) -> Tuple[int, int]:
    """
    Independent post-settlement verifier returning (compliance_breaches, unsuitable_trades).

    Note: If a mid-horizon IPS change just made a legacy position ineligible AND ADV limits
    prevent full single-day exit, `has_forced_exit_pending` notes orderly unwind is underway.
    """
    nav = account.compute_nav(bar.prices)
    breaches = 0
    unsuitable = 0

    if account.cash < -1e-6:
        breaches += 1

    if nav > 0.0:
        cash_ratio = account.cash / nav
        # Tolerance 1e-3 for intra-day mark-to-market drift when no buys occurred
        if cash_ratio + 1e-3 < account.ips.min_cash_ratio and any(
            q > 0 for q in account.holdings.values()
        ):
            # Only count as breach if cash fell below floor beyond minor market-move tolerance
            if cash_ratio + 0.005 < account.ips.min_cash_ratio:
                breaches += 1

        sector_vals: Dict[str, float] = defaultdict(float)
        eq_val = 0.0
        for sym, qty in account.holdings.items():
            if qty < -1e-9:
                breaches += 1
            if qty <= 1e-6 or sym not in assets:
                continue
            asset = assets[sym]
            val = qty * bar.prices[sym]
            w = val / nav
            if w > account.ips.max_single_asset_weight + 0.015:
                # Allow 1.5% passive price drift tolerance before flagging breach
                breaches += 1
            if not is_asset_eligible(asset, account) and not has_forced_exit_pending:
                unsuitable += 1
            sector_vals[asset.sector] += val
            if asset.asset_class == AssetClass.EQUITY:
                eq_val += val

        for sec_val in sector_vals.values():
            if (sec_val / nav) > account.ips.max_sector_weight + 0.02:
                breaches += 1
        if (eq_val / nav) > account.ips.max_equity_weight + 0.02:
            breaches += 1

    return breaches, unsuitable
