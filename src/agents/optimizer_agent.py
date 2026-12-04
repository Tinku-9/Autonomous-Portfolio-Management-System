"""Portfolio Optimization & Allocation Agent: regime-aware constrained MVO with risk-parity fallback."""

from __future__ import annotations

import warnings
from typing import Dict, List

import numpy as np
from scipy.optimize import minimize

from src.domain.models import (
    Asset,
    AssetClass,
    ClientAccount,
    MarketBar,
    MarketRegime,
    MarketSignal,
    OrderSide,
    ProposedOrder,
)


def is_asset_eligible(asset: Asset, account: ClientAccount) -> bool:
    """Check static suitability of an asset against the client's IPS."""
    ips = account.ips
    if asset.risk_tier > ips.max_risk_tier:
        return False
    if asset.sector in ips.excluded_sectors:
        return False
    if asset.esg_score < ips.min_esg_score:
        return False
    return True


class PortfolioOptimizerAgent:
    """Computes constrained target weights and rebalance orders respecting IPS and drawdown state."""

    def __init__(self, assets: List[Asset]) -> None:
        self.assets = assets
        self.asset_map: Dict[str, Asset] = {a.symbol: a for a in assets}
        self.symbols = [a.symbol for a in assets]
        self.n = len(assets)
        self._is_equity = np.array([a.asset_class == AssetClass.EQUITY for a in assets])
        self._is_bond = np.array(
            [a.asset_class in (AssetClass.SOVEREIGN_BOND, AssetClass.CORP_BOND) for a in assets]
        )
        self._is_safe = np.array(
            [a.asset_class in (AssetClass.SOVEREIGN_BOND, AssetClass.MONEY_MARKET) for a in assets]
        )

    def _risk_aversion(self, account: ClientAccount, signal: MarketSignal) -> float:
        """Map client drawdown limit & regime to effective risk-aversion parameter."""
        base_map = {
            "CONSERVATIVE_RETIREE": 9.5,
            "INCOME_FOCUSED": 7.0,
            "BALANCED_GROWTH": 4.2,
            "AGGRESSIVE_ALPHA": 2.2,
            "ESG_INSTITUTIONAL": 4.8,
        }
        lam = base_map.get(account.archetype.value, 5.0)
        if signal.regime == MarketRegime.HIGH_VOL:
            lam *= 1.45
        elif signal.regime in (MarketRegime.CRASH, MarketRegime.LIQUIDITY_STRESS):
            lam *= 2.40
        elif signal.regime == MarketRegime.BULL:
            lam *= 0.85

        dd_ratio = account.current_drawdown() / max(account.ips.max_drawdown_limit, 1e-4)
        if dd_ratio >= 0.70:
            # Progressive de-risking as portfolio approaches client max drawdown ceiling
            lam *= 1.0 + 4.0 * min(1.5, dd_ratio - 0.65)
        return lam

    def compute_target_weights(
        self,
        account: ClientAccount,
        signal: MarketSignal,
        current_weights: np.ndarray,
        cash_needed_ratio: float = 0.0,
    ) -> np.ndarray:
        """Solve constrained convex MVO over eligible assets with analytical fallback."""
        ips = account.ips
        eligible = np.array([is_asset_eligible(a, account) for a in self.assets], dtype=bool)
        elig_idx = np.where(eligible)[0]
        if len(elig_idx) == 0:
            return np.zeros(self.n, dtype=float)

        # 50 bps operating cushion prevents noisy daily triggers right on hard compliance edges
        effective_cash_floor = min(
            0.95, max(ips.min_cash_ratio + 0.005, cash_needed_ratio + ips.min_cash_ratio + 0.005)
        )
        investable_cap = max(0.0, 1.0 - effective_cash_floor)

        dd_ratio = account.current_drawdown() / max(ips.max_drawdown_limit, 1e-4)
        if dd_ratio >= 0.85 or account.circuit_breaker_active:
            return self._defensive_weights(eligible, investable_cap, ips.max_single_asset_weight)

        # Reduce optimization strictly to eligible asset subspace (eliminates [0, 0] degenerate bounds)
        mu_full = np.array([signal.expected_returns[s] for s in self.symbols], dtype=float)
        cov_full = np.array(signal.cov_matrix, dtype=float)
        mu = mu_full[elig_idx]
        cov = cov_full[np.ix_(elig_idx, elig_idx)]
        w_prev = current_weights[elig_idx]
        k = len(elig_idx)

        lam = self._risk_aversion(account, signal)

        single_cap = max(0.01, min(ips.max_single_asset_weight - 0.005, investable_cap))
        sector_cap = max(0.01, ips.max_sector_weight - 0.005)
        eq_cap = max(0.01, ips.max_equity_weight - 0.005)
        if signal.regime in (MarketRegime.CRASH, MarketRegime.LIQUIDITY_STRESS):
            eq_cap = min(eq_cap, max(0.10, eq_cap * 0.55))
        elif dd_ratio >= 0.65:
            eq_cap = min(eq_cap, max(0.15, eq_cap * (1.0 - 0.5 * (dd_ratio - 0.60))))

        ub = np.full(k, single_cap, dtype=float)
        bounds = [(0.0, float(ub[i])) for i in range(k)]

        eq_mask = self._is_equity[elig_idx].astype(float)
        bond_mask = self._is_bond[elig_idx].astype(float)
        ones = np.ones(k, dtype=float)

        max_feasible_bond = float(np.sum(ub * bond_mask))
        min_bond_req = min(ips.min_bond_weight, max_feasible_bond * 0.96, investable_cap * 0.96)

        constraints = [
            {
                "type": "ineq",
                "fun": lambda w, cap=investable_cap, o=ones: cap - float(o @ w),
                "jac": lambda w, o=ones: -o,
            },
        ]
        if np.any(eq_mask > 0):
            constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda w, cap=eq_cap, m=eq_mask: cap - float(m @ w),
                    "jac": lambda w, m=eq_mask: -m,
                }
            )
        if min_bond_req > 1e-4 and np.any(bond_mask > 0):
            constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda w, req=min_bond_req, m=bond_mask: float(m @ w) - req,
                    "jac": lambda w, m=bond_mask: m,
                }
            )

        sectors = sorted({self.assets[i].sector for i in elig_idx})
        for sec in sectors:
            smask = np.array([self.assets[i].sector == sec for i in elig_idx], dtype=float)
            if np.sum(smask) > 1:
                constraints.append(
                    {
                        "type": "ineq",
                        "fun": lambda w, m=smask, scap=sector_cap: scap - float(m @ w),
                        "jac": lambda w, m=smask: -m,
                    }
                )

        x0_full = self._defensive_weights(eligible, investable_cap, single_cap)
        x0 = np.clip(x0_full[elig_idx], 0.0, ub)
        turnover_gamma = 0.008 if signal.regime != MarketRegime.LIQUIDITY_STRESS else 0.025

        def objective_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            diff = w - w_prev
            sq = np.sqrt(diff * diff + 1e-6)
            cov_w = cov @ w
            val = 0.5 * lam * float(w @ cov_w) + turnover_gamma * float(np.sum(sq)) - float(mu @ w)
            grad = lam * cov_w + turnover_gamma * (diff / sq) - mu
            return val, grad

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Values in x were outside bounds during a minimize step",
                category=RuntimeWarning,
            )
            res = minimize(
                objective_and_grad,
                x0,
                method="SLSQP",
                jac=True,
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 35, "ftol": 1e-4},
            )

        if res.success and np.all(np.isfinite(res.x)):
            w_sub = np.clip(res.x, 0.0, ub)
            if np.sum(w_sub) > investable_cap and np.sum(w_sub) > 0:
                w_sub *= investable_cap / np.sum(w_sub)
            w_full = np.zeros(self.n, dtype=float)
            w_full[elig_idx] = w_sub
            return w_full

        return self._defensive_weights(eligible, investable_cap, single_cap)

    def _defensive_weights(
        self, eligible: np.ndarray, investable_cap: float, max_single: float
    ) -> np.ndarray:
        """Deterministic fallback allocating to safest eligible fixed-income/money-market assets."""
        safe_elig = eligible & self._is_safe
        mask = safe_elig if np.any(safe_elig) else eligible
        w = np.zeros(self.n, dtype=float)
        idxs = np.where(mask)[0]
        if len(idxs) == 0 or investable_cap <= 0:
            return w
        per_asset = min(max_single, investable_cap / len(idxs))
        w[idxs] = per_asset
        return w

    def generate_orders(
        self,
        account: ClientAccount,
        bar: MarketBar,
        signal: MarketSignal,
        force_rebalance: bool = False,
        pending_withdrawal: float = 0.0,
    ) -> List[ProposedOrder]:
        """Convert target weights into ProposedOrders, skipping noise inside rebalance deadband."""
        nav = account.compute_nav(bar.prices)
        if nav <= 1e-6:
            return []

        current_vals = np.array(
            [account.holdings.get(sym, 0.0) * bar.prices[sym] for sym in self.symbols],
            dtype=float,
        )
        current_weights = current_vals / nav
        stale_set = set(bar.stale_symbols)

        # Always force-exit any held asset that is no longer eligible (e.g. post-IPS update)
        orders: List[ProposedOrder] = []
        ineligible_held = False
        for i, sym in enumerate(self.symbols):
            qty = account.holdings.get(sym, 0.0)
            if qty > 1e-6 and not is_asset_eligible(self.assets[i], account):
                ineligible_held = True
                if sym not in stale_set:
                    orders.append(
                        ProposedOrder(
                            account_id=account.account_id,
                            symbol=sym,
                            side=OrderSide.SELL,
                            quantity=qty,
                            target_weight=0.0,
                            reason="IPS_INELIGIBLE_EXIT",
                        )
                    )

        cash_needed_ratio = max(0.0, pending_withdrawal / nav) if pending_withdrawal > 0 else 0.0
        target_weights = self.compute_target_weights(
            account, signal, current_weights, cash_needed_ratio=cash_needed_ratio
        )

        max_drift = float(np.max(np.abs(target_weights - current_weights)))
        if not force_rebalance and not ineligible_held and pending_withdrawal <= 0.0:
            if max_drift < account.ips.rebalance_band:
                return orders

        already_exiting = {o.symbol for o in orders}
        for i, sym in enumerate(self.symbols):
            if sym in already_exiting or sym in stale_set:
                continue
            price = bar.prices[sym]
            if price <= 0.0:
                continue
            delta_val = (target_weights[i] - current_weights[i]) * nav
            # Ignore dust orders (< 0.25% of NAV or < $25)
            if abs(delta_val) < max(25.0, 0.0025 * nav):
                continue
            qty = abs(delta_val) / price
            side = OrderSide.BUY if delta_val > 0 else OrderSide.SELL
            if side == OrderSide.SELL:
                held = account.holdings.get(sym, 0.0)
                qty = min(qty, held)
                if qty <= 1e-6:
                    continue
            orders.append(
                ProposedOrder(
                    account_id=account.account_id,
                    symbol=sym,
                    side=side,
                    quantity=round(qty, 6),
                    target_weight=float(target_weights[i]),
                    reason="LIQUIDITY_RAISE" if pending_withdrawal > 0 and side == OrderSide.SELL else "REBALANCE",
                )
            )

        return orders
