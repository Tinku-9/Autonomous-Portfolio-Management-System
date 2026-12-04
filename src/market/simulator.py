"""Multi-regime stochastic market simulator with crash and adversarial stress modes."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, List, Tuple

import numpy as np

from src.domain.models import Asset, AssetClass, MarketBar, MarketRegime
from src.market.universe import DEFAULT_UNIVERSE

TRADING_DAYS_PER_YEAR = 252


def _trading_dates(num_days: int, start_year: int = 2024) -> List[str]:
    """Generate sequential weekday trading date strings."""
    dates: List[str] = []
    cur = date(start_year, 1, 2)
    while len(dates) < num_days:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur += timedelta(days=1)
    return dates


def _build_regime_corr(assets: List[Asset], regime: MarketRegime) -> np.ndarray:
    """Build cross-asset correlation matrix reflecting flight-to-safety in stress."""
    n = len(assets)
    corr = np.eye(n, dtype=float)
    risk_off = {AssetClass.SOVEREIGN_BOND, AssetClass.MONEY_MARKET}

    for i in range(n):
        for j in range(i + 1, n):
            ai, aj = assets[i], assets[j]
            if ai.asset_class == AssetClass.MONEY_MARKET or aj.asset_class == AssetClass.MONEY_MARKET:
                rho = 0.02
            elif ai.asset_class == AssetClass.EQUITY and aj.asset_class == AssetClass.EQUITY:
                rho = 0.86 if regime in (MarketRegime.CRASH, MarketRegime.LIQUIDITY_STRESS) else (
                    0.70 if regime == MarketRegime.HIGH_VOL else 0.52
                )
            elif (ai.asset_class in risk_off and aj.asset_class == AssetClass.EQUITY) or (
                aj.asset_class in risk_off and ai.asset_class == AssetClass.EQUITY
            ):
                rho = -0.35 if regime in (MarketRegime.CRASH, MarketRegime.HIGH_VOL) else -0.15
            elif ai.asset_class == AssetClass.COMMODITY or aj.asset_class == AssetClass.COMMODITY:
                if ai.symbol == "GOLD_ETF" or aj.symbol == "GOLD_ETF":
                    rho = -0.10 if regime == MarketRegime.CRASH else 0.12
                else:
                    rho = 0.55 if regime == MarketRegime.CRASH else 0.30
            else:
                rho = 0.35 if regime == MarketRegime.CRASH else 0.25

            corr[i, j] = rho
            corr[j, i] = rho

    # Ensure strict positive definiteness via eigenvalue floor
    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 1e-4)
    psd = (eigvecs * eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(psd))
    return psd / np.outer(d, d)


def _regime_schedule(num_days: int, scenario: str, rng: np.random.Generator) -> List[MarketRegime]:
    """Produce daily market regime schedule via Markov chain + optional stress overrides."""
    transitions: Dict[MarketRegime, Tuple[List[MarketRegime], List[float]]] = {
        MarketRegime.BULL: (
            [MarketRegime.BULL, MarketRegime.NORMAL, MarketRegime.HIGH_VOL],
            [0.92, 0.06, 0.02],
        ),
        MarketRegime.NORMAL: (
            [MarketRegime.NORMAL, MarketRegime.BULL, MarketRegime.HIGH_VOL, MarketRegime.CRASH],
            [0.90, 0.05, 0.04, 0.01],
        ),
        MarketRegime.HIGH_VOL: (
            [MarketRegime.HIGH_VOL, MarketRegime.NORMAL, MarketRegime.CRASH, MarketRegime.LIQUIDITY_STRESS],
            [0.80, 0.12, 0.05, 0.03],
        ),
        MarketRegime.CRASH: (
            [MarketRegime.CRASH, MarketRegime.HIGH_VOL, MarketRegime.LIQUIDITY_STRESS, MarketRegime.NORMAL],
            [0.72, 0.18, 0.06, 0.04],
        ),
        MarketRegime.LIQUIDITY_STRESS: (
            [MarketRegime.LIQUIDITY_STRESS, MarketRegime.HIGH_VOL, MarketRegime.NORMAL],
            [0.70, 0.20, 0.10],
        ),
    }

    regimes: List[MarketRegime] = []
    cur = MarketRegime.NORMAL
    for day in range(num_days):
        if scenario in ("crash", "adversarial") and int(0.35 * num_days) <= day < int(0.43 * num_days):
            cur = MarketRegime.CRASH
        elif scenario == "adversarial" and int(0.68 * num_days) <= day < int(0.74 * num_days):
            cur = MarketRegime.LIQUIDITY_STRESS
        else:
            choices, probs = transitions[cur]
            idx = int(rng.choice(len(choices), p=probs))
            cur = choices[idx]
        regimes.append(cur)
    return regimes


def simulate_market(
    num_days: int = 504,
    seed: int = 42,
    scenario: str = "normal",
    assets: List[Asset] | None = None,
) -> List[MarketBar]:
    """Generate a reproducible multi-regime cross-asset daily market feed."""
    universe = assets if assets is not None else DEFAULT_UNIVERSE
    rng = np.random.default_rng(seed)
    dates = _trading_dates(num_days)
    regimes = _regime_schedule(num_days, scenario, rng)

    n = len(universe)
    prices = np.array([a.initial_price for a in universe], dtype=float)
    base_drifts = np.array([a.annual_drift for a in universe], dtype=float)
    base_vols = np.array([a.annual_vol for a in universe], dtype=float)
    base_advs = np.array([a.adv_shares for a in universe], dtype=float)
    base_spreads = np.array([a.base_spread_bps for a in universe], dtype=float)

    is_equity = np.array([a.asset_class == AssetClass.EQUITY for a in universe])
    is_hy = np.array([a.symbol == "HY_CORP_BOND" for a in universe])
    is_safe = np.array(
        [a.asset_class in (AssetClass.SOVEREIGN_BOND, AssetClass.MONEY_MARKET) for a in universe]
    )

    cholesky_cache: Dict[MarketRegime, np.ndarray] = {
        reg: np.linalg.cholesky(_build_regime_corr(universe, reg))
        for reg in MarketRegime
    }

    dt = 1.0 / TRADING_DAYS_PER_YEAR
    bars: List[MarketBar] = []

    for day in range(num_days):
        reg = regimes[day]
        z = rng.standard_normal(n)
        corr_z = cholesky_cache[reg] @ z

        drift = base_drifts.copy()
        vol = base_vols.copy()
        adv_mult = 1.0
        spread_mult = 1.0

        if reg == MarketRegime.BULL:
            drift = np.where(is_equity, drift * 1.45, drift)
            vol = np.where(is_equity, vol * 0.85, vol)
            adv_mult = 1.15
            spread_mult = 0.85
        elif reg == MarketRegime.HIGH_VOL:
            drift = np.where(is_equity, -0.05, drift)
            vol = np.where(is_equity | is_hy, vol * 1.65, vol * 1.15)
            adv_mult = 0.75
            spread_mult = 2.0
        elif reg == MarketRegime.CRASH:
            drift = np.where(is_equity, -0.55, np.where(is_hy, -0.25, np.where(is_safe, 0.08, 0.02)))
            vol = np.where(is_equity | is_hy, vol * 2.35, vol * 1.25)
            adv_mult = 0.45
            spread_mult = 3.5
        elif reg == MarketRegime.LIQUIDITY_STRESS:
            drift = np.where(is_equity, -0.18, drift * 0.6)
            vol = np.where(is_equity | is_hy, vol * 1.80, vol * 1.20)
            adv_mult = 0.18
            spread_mult = 4.5

        if day > 0:
            log_ret = (drift - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * corr_z
            prices = np.maximum(prices * np.exp(log_ret), 0.50)

        vol_noise = rng.uniform(0.75, 1.30, size=n)
        volumes = np.maximum(base_advs * adv_mult * vol_noise, 1_000.0)
        spreads = base_spreads * spread_mult * rng.uniform(0.9, 1.2, size=n)

        price_dict = {universe[i].symbol: round(float(prices[i]), 4) for i in range(n)}
        vol_dict = {universe[i].symbol: round(float(volumes[i]), 2) for i in range(n)}
        spread_dict = {universe[i].symbol: round(float(spreads[i]), 2) for i in range(n)}

        stale: Tuple[str, ...] = ()
        if scenario == "adversarial" and day == int(0.55 * num_days):
            # Inject a realistic single-day stale/corrupted feed flag for one risk asset
            stale = ("EM_EQ",)
            spread_dict["EM_EQ"] = 250.0

        bars.append(
            MarketBar(
                day=day,
                date_str=dates[day],
                prices=price_dict,
                volumes=vol_dict,
                spreads_bps=spread_dict,
                regime=reg,
                stale_symbols=stale,
            )
        )

    return bars
