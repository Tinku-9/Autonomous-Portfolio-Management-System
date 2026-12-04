"""Quantitative performance, risk-adjusted return, and benchmark computations."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from src.domain.models import Asset, AssetClass, BenchmarkMetrics, MarketBar

TRADING_DAYS_PER_YEAR = 252.0


def compute_twr_metrics(
    twr_series: List[float], risk_free_annual: float = 0.045
) -> Dict[str, float]:
    """Compute CAGR, annualized volatility, Sharpe, Sortino, Max Drawdown, and Calmar from TWR curve."""
    arr = np.asarray(twr_series, dtype=float)
    if len(arr) < 2 or arr[0] <= 0.0:
        return {
            "total_return_pct": 0.0,
            "annualized_return_pct": 0.0,
            "annualized_vol_pct": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "calmar_ratio": 0.0,
        }

    rets = np.diff(arr) / np.maximum(arr[:-1], 1e-12)
    n_days = len(rets)
    total_ret = arr[-1] / arr[0] - 1.0
    ann_ret = (arr[-1] / arr[0]) ** (TRADING_DAYS_PER_YEAR / max(n_days, 1)) - 1.0
    ann_vol = float(np.std(rets, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if n_days > 1 else 0.0

    rf_daily = risk_free_annual / TRADING_DAYS_PER_YEAR
    excess = rets - rf_daily
    sharpe = (
        float(np.mean(excess) / np.std(excess, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
        if n_days > 1 and np.std(excess, ddof=1) > 1e-12
        else 0.0
    )

    downside = np.minimum(excess, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside**2)) * np.sqrt(TRADING_DAYS_PER_YEAR))
    sortino = float((ann_ret - risk_free_annual) / downside_dev) if downside_dev > 1e-12 else 0.0

    peaks = np.maximum.accumulate(arr)
    drawdowns = (peaks - arr) / np.maximum(peaks, 1e-12)
    max_dd = float(np.max(drawdowns))
    calmar = float(ann_ret / max_dd) if max_dd > 1e-6 else 0.0

    return {
        "total_return_pct": round(total_ret * 100.0, 2),
        "annualized_return_pct": round(ann_ret * 100.0, 2),
        "annualized_vol_pct": round(ann_vol * 100.0, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "calmar_ratio": round(calmar, 3),
    }


def run_benchmark(
    name: str,
    bars: List[MarketBar],
    assets: List[Asset],
    target_weights: Dict[str, float],
    rebalance_freq: int = 21,
) -> BenchmarkMetrics:
    """Simulate a static-weight monthly rebalanced benchmark on the identical market path."""
    if not bars:
        return BenchmarkMetrics(name, 0.0, 0.0, 0.0, 0.0, 0.0, [])

    symbols = [a.symbol for a in assets]
    nav = 100.0
    holdings: Dict[str, float] = {}
    nav_history: List[float] = []

    for idx, bar in enumerate(bars):
        if idx > 0:
            nav = sum(holdings.get(s, 0.0) * bar.prices[s] for s in symbols)
        nav_history.append(round(nav, 4))

        if idx % rebalance_freq == 0:
            holdings = {
                s: (nav * target_weights.get(s, 0.0)) / max(bar.prices[s], 1e-6)
                for s in symbols
            }

    stats = compute_twr_metrics(nav_history)
    return BenchmarkMetrics(
        name=name,
        total_return_pct=stats["total_return_pct"],
        annualized_return_pct=stats["annualized_return_pct"],
        annualized_vol_pct=stats["annualized_vol_pct"],
        sharpe_ratio=stats["sharpe_ratio"],
        max_drawdown_pct=stats["max_drawdown_pct"],
        nav_history=nav_history,
    )


def build_default_benchmarks(bars: List[MarketBar], assets: List[Asset]) -> List[BenchmarkMetrics]:
    """Build Equal-Weight (1/N) and Classic 60/40 baseline benchmarks."""
    n = len(assets)
    eq_w = {a.symbol: 1.0 / n for a in assets}

    equities = [a.symbol for a in assets if a.asset_class == AssetClass.EQUITY]
    bonds = [
        a.symbol
        for a in assets
        if a.asset_class in (AssetClass.SOVEREIGN_BOND, AssetClass.CORP_BOND)
    ]
    w_60_40: Dict[str, float] = {}
    if equities and bonds:
        for s in equities:
            w_60_40[s] = 0.60 / len(equities)
        for s in bonds:
            w_60_40[s] = 0.40 / len(bonds)
    else:
        w_60_40 = eq_w

    return [
        run_benchmark("Classic 60/40", bars, assets, w_60_40),
        run_benchmark("Equal-Weight (1/N)", bars, assets, eq_w),
    ]
