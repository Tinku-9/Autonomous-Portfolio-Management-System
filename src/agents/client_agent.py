"""Client Suitability & Lifecycle Agent: manages 50 heterogeneous client accounts and IPS updates."""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List

import numpy as np

from src.domain.models import ClientAccount, ClientArchetype, IPSConstraints


def _base_ips_for_archetype(archetype: ClientArchetype, rng: np.random.Generator) -> IPSConstraints:
    """Create differentiated, realistic IPS boundaries per client archetype."""
    if archetype == ClientArchetype.CONSERVATIVE_RETIREE:
        return IPSConstraints(
            max_risk_tier=2,
            excluded_sectors=("Energy", "EmergingMarkets", "Commodities"),
            min_esg_score=55.0,
            max_single_asset_weight=float(rng.uniform(0.24, 0.30)),
            max_sector_weight=0.55,
            min_cash_ratio=float(rng.uniform(0.08, 0.14)),
            max_equity_weight=float(rng.uniform(0.20, 0.30)),
            min_bond_weight=0.40,
            max_drawdown_limit=float(rng.uniform(0.07, 0.10)),
            max_adv_participation=0.04,
            rebalance_band=0.015,
        )
    if archetype == ClientArchetype.INCOME_FOCUSED:
        return IPSConstraints(
            max_risk_tier=3,
            excluded_sectors=("EmergingMarkets",),
            min_esg_score=50.0,
            max_single_asset_weight=float(rng.uniform(0.22, 0.28)),
            max_sector_weight=0.45,
            min_cash_ratio=float(rng.uniform(0.05, 0.09)),
            max_equity_weight=float(rng.uniform(0.35, 0.45)),
            min_bond_weight=0.35,
            max_drawdown_limit=float(rng.uniform(0.10, 0.14)),
            max_adv_participation=0.05,
            rebalance_band=0.02,
        )
    if archetype == ClientArchetype.BALANCED_GROWTH:
        return IPSConstraints(
            max_risk_tier=4,
            excluded_sectors=(),
            min_esg_score=40.0,
            max_single_asset_weight=float(rng.uniform(0.18, 0.25)),
            max_sector_weight=0.40,
            min_cash_ratio=float(rng.uniform(0.03, 0.06)),
            max_equity_weight=float(rng.uniform(0.60, 0.72)),
            min_bond_weight=0.18,
            max_drawdown_limit=float(rng.uniform(0.15, 0.20)),
            max_adv_participation=0.05,
            rebalance_band=0.02,
        )
    if archetype == ClientArchetype.AGGRESSIVE_ALPHA:
        return IPSConstraints(
            max_risk_tier=5,
            excluded_sectors=(),
            min_esg_score=20.0,
            max_single_asset_weight=float(rng.uniform(0.22, 0.28)),
            max_sector_weight=0.45,
            min_cash_ratio=float(rng.uniform(0.02, 0.04)),
            max_equity_weight=float(rng.uniform(0.82, 0.92)),
            min_bond_weight=0.04,
            max_drawdown_limit=float(rng.uniform(0.22, 0.30)),
            max_adv_participation=0.06,
            rebalance_band=0.025,
        )
    # ESG_INSTITUTIONAL
    return IPSConstraints(
        max_risk_tier=4,
        excluded_sectors=("Energy", "Commodities", "Credit"),
        min_esg_score=float(rng.uniform(68.0, 74.0)),
        max_single_asset_weight=float(rng.uniform(0.20, 0.25)),
        max_sector_weight=0.40,
        min_cash_ratio=float(rng.uniform(0.04, 0.07)),
        max_equity_weight=float(rng.uniform(0.55, 0.68)),
        min_bond_weight=0.22,
        max_drawdown_limit=float(rng.uniform(0.13, 0.18)),
        max_adv_participation=0.05,
        rebalance_band=0.02,
    )


class ClientProfilerAgent:
    """Generates and maintains client accounts, cashflow events, and mid-horizon IPS mutations."""

    def create_accounts(
        self, num_accounts: int = 50, num_days: int = 504, seed: int = 42
    ) -> List[ClientAccount]:
        rng = np.random.default_rng(seed + 101)
        archetypes = list(ClientArchetype)
        accounts: List[ClientAccount] = []

        for idx in range(num_accounts):
            archetype = archetypes[idx % len(archetypes)]
            ips = _base_ips_for_archetype(archetype, rng)

            # Heterogeneous AUM from $150k to $8M
            if archetype == ClientArchetype.ESG_INSTITUTIONAL:
                initial_cash = float(round(rng.uniform(2_000_000.0, 8_000_000.0), 2))
            elif archetype == ClientArchetype.CONSERVATIVE_RETIREE:
                initial_cash = float(round(rng.uniform(250_000.0, 1_500_000.0), 2))
            else:
                initial_cash = float(round(rng.uniform(150_000.0, 2_500_000.0), 2))

            cashflows: Dict[int, float] = {}
            # Quarterly cashflows (every 63 trading days)
            for q_day in range(63, num_days, 63):
                if archetype == ClientArchetype.CONSERVATIVE_RETIREE:
                    # Retiree systematic withdrawal (~1.0% quarterly)
                    cashflows[q_day] = -round(initial_cash * float(rng.uniform(0.008, 0.012)), 2)
                elif archetype in (ClientArchetype.BALANCED_GROWTH, ClientArchetype.AGGRESSIVE_ALPHA):
                    # Accumulation contribution (~1.5% quarterly)
                    cashflows[q_day] = round(initial_cash * float(rng.uniform(0.01, 0.02)), 2)

            # Inject dynamic mid-horizon IPS updates for 10% of clients (e.g., risk downgrade or ESG tighten)
            dynamic_updates: Dict[int, IPSConstraints] = {}
            if idx % 10 == 3 and num_days > 150:
                mid_day = int(0.45 * num_days)
                dynamic_updates[mid_day] = replace(
                    ips,
                    max_risk_tier=max(1, ips.max_risk_tier - 1),
                    max_equity_weight=max(0.20, ips.max_equity_weight - 0.15),
                    min_bond_weight=min(0.50, ips.min_bond_weight + 0.10),
                    min_cash_ratio=min(0.20, ips.min_cash_ratio + 0.03),
                )
            elif idx % 10 == 7 and num_days > 200:
                mid_day = int(0.60 * num_days)
                excluded = tuple(sorted(set(ips.excluded_sectors) | {"Energy"}))
                dynamic_updates[mid_day] = replace(
                    ips,
                    excluded_sectors=excluded,
                    min_esg_score=max(ips.min_esg_score, 65.0),
                )

            accounts.append(
                ClientAccount(
                    account_id=f"ACC-{idx + 1:03d}",
                    client_name=f"Client {idx + 1:03d} ({archetype.value.replace('_', ' ').title()})",
                    archetype=archetype,
                    initial_cash=initial_cash,
                    cash=initial_cash,
                    holdings={},
                    ips=ips,
                    peak_nav=initial_cash,
                    nav=initial_cash,
                    scheduled_cashflows=cashflows,
                    dynamic_ips_updates=dynamic_updates,
                )
            )

        return accounts

    def apply_daily_lifecycle(self, account: ClientAccount, day: int) -> float:
        """Apply dynamic IPS changes and return scheduled cashflow due on `day`."""
        if day in account.dynamic_ips_updates:
            account.ips = account.dynamic_ips_updates[day]
        return float(account.scheduled_cashflows.get(day, 0.0))
