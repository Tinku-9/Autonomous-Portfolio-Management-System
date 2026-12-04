"""External CSV/JSON out-of-sample market feed loader with tick sanitization."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from src.domain.models import Asset, AssetClass, MarketBar, MarketRegime
from src.market.universe import DEFAULT_UNIVERSE, build_asset_map


def _is_valid_pos(val: object) -> bool:
    try:
        num = float(val)  # type: ignore[arg-type]
        return math.isfinite(num) and num > 0.0
    except (TypeError, ValueError):
        return False


def load_external_market(path: str | Path) -> Tuple[List[MarketBar], List[Asset]]:
    """
    Load an external CSV or JSON market feed into sanitized MarketBars.

    Supports:
    - Long CSV: columns [date|day, symbol, price|close, optional volume, optional spread_bps]
    - Wide CSV: columns [date|day, <SYMBOL_1>, <SYMBOL_2>, ...]
    - JSON: list of bar dicts ({date, prices, volumes?, spreads_bps?}) or long records
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Market data file not found: {file_path}")

    suffix = file_path.suffix.lower()
    asset_map = build_asset_map(DEFAULT_UNIVERSE)

    if suffix == ".json":
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list) or not raw:
            raise ValueError("JSON market feed must be a non-empty list of records.")
        if "prices" in raw[0] and isinstance(raw[0]["prices"], dict):
            return _from_bar_dicts(raw, asset_map)
        df = pd.DataFrame(raw)
        return _from_dataframe(df, asset_map)

    if suffix == ".csv":
        df = pd.read_csv(file_path)
        if df.empty:
            raise ValueError("CSV market feed is empty.")
        return _from_dataframe(df, asset_map)

    raise ValueError(f"Unsupported market data format '{suffix}'. Use .csv or .json.")


def _ensure_assets(symbols: List[str], asset_map: Dict[str, Asset]) -> List[Asset]:
    assets: List[Asset] = []
    for sym in symbols:
        if sym in asset_map:
            assets.append(asset_map[sym])
        else:
            # Safe conservative metadata for unseen out-of-sample tickers
            assets.append(
                Asset(
                    symbol=sym,
                    name=f"External Asset {sym}",
                    asset_class=AssetClass.EQUITY,
                    sector="External",
                    risk_tier=3,
                    esg_score=65.0,
                    initial_price=100.0,
                    annual_drift=0.08,
                    annual_vol=0.18,
                    adv_shares=500_000.0,
                    base_spread_bps=6.0,
                )
            )
    return assets


def _from_bar_dicts(
    records: List[dict], asset_map: Dict[str, Asset]
) -> Tuple[List[MarketBar], List[Asset]]:
    symbols = sorted({sym for rec in records for sym in rec.get("prices", {}).keys()})
    assets = _ensure_assets(symbols, asset_map)
    meta = build_asset_map(assets)

    last_valid: Dict[str, float] = {sym: meta[sym].initial_price for sym in symbols}
    bars: List[MarketBar] = []

    for idx, rec in enumerate(records):
        date_str = str(rec.get("date") or rec.get("date_str") or f"DAY-{idx:04d}")
        raw_prices = rec.get("prices", {})
        raw_vols = rec.get("volumes", {})
        raw_spreads = rec.get("spreads_bps", {})

        prices: Dict[str, float] = {}
        volumes: Dict[str, float] = {}
        spreads: Dict[str, float] = {}
        stale: List[str] = []

        for sym in symbols:
            p = raw_prices.get(sym)
            if _is_valid_pos(p):
                prices[sym] = round(float(p), 4)
                last_valid[sym] = prices[sym]
            else:
                prices[sym] = last_valid[sym]
                stale.append(sym)

            v = raw_vols.get(sym)
            volumes[sym] = float(v) if _is_valid_pos(v) else meta[sym].adv_shares

            sp = raw_spreads.get(sym)
            spreads[sym] = float(sp) if _is_valid_pos(sp) else meta[sym].base_spread_bps

        regime_str = str(rec.get("regime", MarketRegime.NORMAL.value)).upper()
        regime = MarketRegime[regime_str] if regime_str in MarketRegime.__members__ else MarketRegime.NORMAL
        bars.append(
            MarketBar(
                day=idx,
                date_str=date_str,
                prices=prices,
                volumes=volumes,
                spreads_bps=spreads,
                regime=regime,
                stale_symbols=tuple(stale),
            )
        )

    return bars, assets


def _from_dataframe(
    df: pd.DataFrame, asset_map: Dict[str, Asset]
) -> Tuple[List[MarketBar], List[Asset]]:
    cols = {c.lower(): c for c in df.columns}
    date_col = cols.get("date") or cols.get("date_str") or cols.get("day")
    if date_col is None:
        df = df.copy()
        df["_day_idx"] = [f"DAY-{i:04d}" for i in range(len(df))]
        date_col = "_day_idx"

    if "symbol" in cols and ("price" in cols or "close" in cols):
        sym_col = cols["symbol"]
        price_col = cols.get("price") or cols["close"]
        vol_col = cols.get("volume")
        spread_col = cols.get("spread_bps")

        ordered_dates = list(dict.fromkeys(df[date_col].astype(str).tolist()))
        symbols = sorted(df[sym_col].astype(str).unique().tolist())
        assets = _ensure_assets(symbols, asset_map)
        meta = build_asset_map(assets)

        grouped: Dict[Tuple[str, str], dict] = {}
        for _, row in df.iterrows():
            grouped[(str(row[date_col]), str(row[sym_col]))] = row.to_dict()

        last_valid = {sym: meta[sym].initial_price for sym in symbols}
        bars: List[MarketBar] = []
        for idx, d_str in enumerate(ordered_dates):
            prices, volumes, spreads = {}, {}, {}
            stale: List[str] = []
            for sym in symbols:
                row = grouped.get((d_str, sym))
                p = row.get(price_col) if row else None
                if _is_valid_pos(p):
                    prices[sym] = round(float(p), 4)
                    last_valid[sym] = prices[sym]
                else:
                    prices[sym] = last_valid[sym]
                    stale.append(sym)
                v = row.get(vol_col) if (row and vol_col) else None
                volumes[sym] = float(v) if _is_valid_pos(v) else meta[sym].adv_shares
                sp = row.get(spread_col) if (row and spread_col) else None
                spreads[sym] = float(sp) if _is_valid_pos(sp) else meta[sym].base_spread_bps
            bars.append(
                MarketBar(
                    day=idx,
                    date_str=d_str,
                    prices=prices,
                    volumes=volumes,
                    spreads_bps=spreads,
                    regime=MarketRegime.NORMAL,
                    stale_symbols=tuple(stale),
                )
            )
        return bars, assets

    # Wide CSV: every non-date column is a symbol price series
    symbols = [c for c in df.columns if c != date_col]
    if not symbols:
        raise ValueError("Wide CSV must contain at least one asset price column.")
    assets = _ensure_assets(symbols, asset_map)
    meta = build_asset_map(assets)
    last_valid = {sym: meta[sym].initial_price for sym in symbols}
    bars = []
    for idx, row in df.iterrows():
        prices, volumes, spreads = {}, {}, {}
        stale = []
        for sym in symbols:
            p = row[sym]
            if _is_valid_pos(p):
                prices[sym] = round(float(p), 4)
                last_valid[sym] = prices[sym]
            else:
                prices[sym] = last_valid[sym]
                stale.append(sym)
            volumes[sym] = meta[sym].adv_shares
            spreads[sym] = meta[sym].base_spread_bps
        bars.append(
            MarketBar(
                day=int(idx),
                date_str=str(row[date_col]),
                prices=prices,
                volumes=volumes,
                spreads_bps=spreads,
                regime=MarketRegime.NORMAL,
                stale_symbols=tuple(stale),
            )
        )
    return bars, assets
