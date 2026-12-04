"""Execution & Settlement Agent: slippage modeling, sells-before-buys, and atomic cash ledger."""

from __future__ import annotations

import math
from typing import Dict, List

from src.domain.models import ApprovedOrder, ClientAccount, MarketBar, OrderSide, TradeFill


class ExecutionSettlementAgent:
    """Executes compliance-approved orders with realistic spread/impact slippage and atomic accounting."""

    def __init__(self, impact_coeff: float = 0.08) -> None:
        self.impact_coeff = impact_coeff

    def _tx_cost(self, gross_val: float, spread_bps: float, adv_val: float) -> float:
        half_spread = gross_val * (spread_bps * 0.5 / 10_000.0)
        participation = gross_val / max(adv_val, 1.0)
        market_impact = gross_val * self.impact_coeff * math.sqrt(max(0.0, participation))
        return half_spread + market_impact

    def execute_orders(
        self,
        account: ClientAccount,
        orders: List[ApprovedOrder],
        bar: MarketBar,
    ) -> List[TradeFill]:
        """Execute sells first, then buys, guaranteeing non-negative cash and exact holdings ledger."""
        fills: List[TradeFill] = []
        sells = [o for o in orders if o.side == OrderSide.SELL]
        buys = [o for o in orders if o.side == OrderSide.BUY]

        # 1. Process all SELL orders first
        for order in sells:
            price = bar.prices.get(order.symbol, 0.0)
            held = account.holdings.get(order.symbol, 0.0)
            qty = min(order.quantity, held)
            if held - qty <= 1e-5:
                qty = held
            if price <= 0.0 or qty <= 1e-8:
                continue

            gross = qty * price
            adv_val = max(bar.volumes.get(order.symbol, 1.0) * price, 1.0)
            cost = self._tx_cost(gross, bar.spreads_bps.get(order.symbol, 5.0), adv_val)
            net_proceeds = max(0.0, gross - cost)

            account.cash += net_proceeds
            rem = held - qty
            if rem <= 1e-6:
                account.holdings.pop(order.symbol, None)
            else:
                account.holdings[order.symbol] = rem

            fills.append(
                TradeFill(
                    day=bar.day,
                    account_id=account.account_id,
                    symbol=order.symbol,
                    side=OrderSide.SELL,
                    quantity=qty,
                    exec_price=price,
                    gross_value=gross,
                    transaction_cost=cost,
                    net_cash_delta=net_proceeds,
                )
            )

        # 2. Process all BUY orders respecting settled cash & reserve floor
        nav_est = account.compute_nav(bar.prices)
        min_cash = account.ips.min_cash_ratio * nav_est

        for order in buys:
            price = bar.prices.get(order.symbol, 0.0)
            if price <= 0.0 or order.quantity <= 1e-8:
                continue

            spendable = max(0.0, account.cash - min_cash)
            if spendable <= 1.0:
                continue

            qty = order.quantity
            adv_val = max(bar.volumes.get(order.symbol, 1.0) * price, 1.0)
            spread = bar.spreads_bps.get(order.symbol, 5.0)
            gross = qty * price
            cost = self._tx_cost(gross, spread, adv_val)
            total_outflow = gross + cost

            if total_outflow > spendable:
                # Deterministically trim buy quantity to fit strictly within spendable cash
                ratio = (spendable / total_outflow) * 0.999
                qty *= ratio
                if qty <= 1e-6:
                    continue
                gross = qty * price
                cost = self._tx_cost(gross, spread, adv_val)
                total_outflow = gross + cost
                if total_outflow > account.cash:
                    continue

            account.cash -= total_outflow
            account.holdings[order.symbol] = account.holdings.get(order.symbol, 0.0) + qty

            fills.append(
                TradeFill(
                    day=bar.day,
                    account_id=account.account_id,
                    symbol=order.symbol,
                    side=OrderSide.BUY,
                    quantity=qty,
                    exec_price=price,
                    gross_value=gross,
                    transaction_cost=cost,
                    net_cash_delta=-total_outflow,
                )
            )

        # Clean floating point epsilon
        if -1e-9 <= account.cash < 0.0:
            account.cash = 0.0

        return fills
