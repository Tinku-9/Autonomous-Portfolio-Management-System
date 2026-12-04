"""Market & Regime Agent: rolling covariance shrinkage, return estimation, and regime sensing."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from src.domain.models import Asset, AssetClass, MarketBar, MarketRegime, MarketSignal

TRADING_DAYS_PER_YEAR = 252.0


class MarketRegimeAgent:
    """Estimates shrunk covariance, expected returns, and current market regime without lookahead."""

    def __init__(self, assets: List[Asset], lookback: int = 60, shrinkage: float = 0.25) -> None:
        self.assets = assets
        self.symbols = tuple(a.symbol for a in assets)
        self.lookback = lookback
        self.shrinkage = shrinkage
        self._price_history: List[np.ndarray] = []
        self._is_equity = np.array([a.asset_class == AssetClass.EQUITY for a in assets])
        self._prior_drift = np.array([a.annual_drift for a in assets], dtype=float)
        self._prior_vol = np.array([a.annual_vol for a in assets], dtype=float)

    def observe_and_signal(self, bar: MarketBar) -> MarketSignal:
        """Ingest today's bar and emit an empirical, strictly causal MarketSignal."""
        vec = np.array([bar.prices[sym] for sym in self.symbols], dtype=float)
        self._price_history.append(vec)
        if len(self._price_history) > self.lookback + 1:
            self._price_history.pop(0)

        n = len(self.symbols)
        if len(self._price_history) < 10:
            # Cold-start prior covariance (diagonal shrinkage)
            cov = np.diag(self._prior_vol**2)
            mu = self._prior_drift.copy()
            return MarketSignal(
                day=bar.day,
                regime=MarketRegime.NORMAL,
                expected_returns={self.symbols[i]: float(mu[i]) for i in range(n)},
                cov_matrix=cov.tolist(),
                symbols=self.symbols,
                realized_vol_20d=float(np.mean(self._prior_vol[self._is_equity])) if np.any(self._is_equity) else 0.12,
                avg_correlation=0.25,
            )

        prices = np.vstack(self._price_history)
        rets = np.diff(np.log(np.maximum(prices, 1e-6)), axis=0)

        # Exponentially weighted sample covariance shrunk toward scaled diagonal target
        m = rets.shape[0]
        weights = np.exp(np.linspace(-1.2, 0.0, m))
        weights /= weights.sum()
        mean_ret = np.average(rets, axis=0, weights=weights)
        centered = rets - mean_ret
        sample_cov = (centered * weights[:, None]).T @ centered * TRADING_DAYS_PER_YEAR

        diag_target = np.diag(np.maximum(np.diag(sample_cov), 1e-5))
        cov = (1.0 - self.shrinkage) * sample_cov + self.shrinkage * diag_target

        # Enforce strict symmetry & positive semi-definiteness
        cov = 0.5 * (cov + cov.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-5)
        cov = (eigvecs * eigvals) @ eigvecs.T

        # 20-day realized equity volatility & average off-diagonal equity correlation
        win = rets[-min(20, m) :]
        eq_vols = np.std(win[:, self._is_equity], axis=0) * np.sqrt(TRADING_DAYS_PER_YEAR) if np.any(self._is_equity) else np.std(win, axis=0) * np.sqrt(TRADING_DAYS_PER_YEAR)
        realized_vol_20d = float(np.mean(eq_vols))

        stds = np.sqrt(np.maximum(np.diag(cov), 1e-8))
        corr = cov / np.outer(stds, stds)
        if np.sum(self._is_equity) >= 2:
            eq_corr = corr[np.ix_(self._is_equity, self._is_equity)]
            off_diag = eq_corr[~np.eye(eq_corr.shape[0], dtype=bool)]
            avg_corr = float(np.mean(off_diag))
        else:
            avg_corr = 0.25

        # Causal regime inference from realized vol, 20d equity drawdown, and spread stress
        eq_cum_20d = float(np.mean(np.sum(win[:, self._is_equity], axis=0))) if np.any(self._is_equity) else float(np.mean(np.sum(win, axis=0)))
        avg_spread = float(np.mean(list(bar.spreads_bps.values())))

        if avg_spread > 15.0:
            regime = MarketRegime.LIQUIDITY_STRESS
        elif eq_cum_20d < -0.075 or (realized_vol_20d > 0.30 and avg_corr > 0.72):
            regime = MarketRegime.CRASH
        elif realized_vol_20d > 0.22:
            regime = MarketRegime.HIGH_VOL
        elif eq_cum_20d > 0.03 and realized_vol_20d < 0.17:
            regime = MarketRegime.BULL
        else:
            regime = MarketRegime.NORMAL

        # Black-Litterman style shrunk expected returns: blend long-run prior + momentum/mean-reversion
        ann_sample_ret = mean_ret * TRADING_DAYS_PER_YEAR
        ann_sample_ret = np.clip(ann_sample_ret, -0.35, 0.35)
        if regime in (MarketRegime.CRASH, MarketRegime.LIQUIDITY_STRESS):
            # Defensive tactical tilt during stress
            mu = np.where(self._is_equity, 0.45 * self._prior_drift - 0.12, 0.85 * self._prior_drift + 0.01)
        elif regime == MarketRegime.HIGH_VOL:
            mu = 0.65 * self._prior_drift + 0.20 * ann_sample_ret
        else:
            mu = 0.70 * self._prior_drift + 0.30 * ann_sample_ret

        return MarketSignal(
            day=bar.day,
            regime=regime,
            expected_returns={self.symbols[i]: float(mu[i]) for i in range(n)},
            cov_matrix=cov.tolist(),
            symbols=self.symbols,
            realized_vol_20d=realized_vol_20d,
            avg_correlation=avg_corr,
        )
