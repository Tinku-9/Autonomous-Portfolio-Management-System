"""One-command CLI entrypoint for running the autonomous portfolio management simulation or web server."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from src.engine.orchestrator import PortfolioSimulationOrchestrator
from src.market.loader import load_external_market


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Yubi Challenge P5: Autonomous Multi-Agent Portfolio Management System"
    )
    parser.add_argument("--accounts", type=int, default=50, help="Number of client accounts (default: 50)")
    parser.add_argument("--days", type=int, default=504, help="Simulated trading days (default: 504 = 2 years)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument(
        "--scenario",
        choices=["normal", "crash", "adversarial"],
        default="normal",
        help="Market simulation scenario",
    )
    parser.add_argument("--rebalance-freq", type=int, default=5, help="Periodic rebalance interval in days")
    parser.add_argument(
        "--market-data",
        type=str,
        default=None,
        help="Optional path to external out-of-sample CSV or JSON market feed",
    )
    parser.add_argument("--output-json", type=str, default=None, help="Optional path to save full JSON report")
    parser.add_argument("--serve", action="store_true", help="Start FastAPI + interactive Web Dashboard")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Web server host")
    parser.add_argument("--port", type=int, default=7860, help="Web server port")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.serve:
        import uvicorn

        uvicorn.run("src.api.server:app", host=args.host, port=args.port, reload=False)
        return 0

    assets = None
    external_bars = None
    if args.market_data:
        external_bars, assets = load_external_market(args.market_data)

    orchestrator = PortfolioSimulationOrchestrator(assets=assets, rebalance_freq=args.rebalance_freq)
    result = orchestrator.run(
        num_accounts=args.accounts,
        num_days=args.days,
        seed=args.seed,
        scenario=args.scenario,
        external_bars=external_bars,
    )

    print("=" * 72)
    print("YUBI CHALLENGE P5 — AUTONOMOUS PORTFOLIO MANAGEMENT REPORT")
    print("=" * 72)
    print(
        f"Accounts: {result.total_accounts} | Horizon: {result.total_days} days "
        f"({result.total_account_days:,} account-days) | Scenario: {args.scenario.upper()}"
    )
    print(
        f"Runtime: {result.runtime_seconds:.3f}s | Latency p50={result.latency_p50_ms:.4f}ms "
        f"p95={result.latency_p95_ms:.4f}ms p99={result.latency_p99_ms:.4f}ms"
    )
    print(
        f"AUM: ${result.total_aum_initial:,.2f} -> ${result.total_aum_final:,.2f} | "
        f"Executed Trades: {result.total_trades:,}"
    )
    print(
        f"Mean Sharpe: {result.mean_sharpe:.3f} | Mean Sortino: {result.mean_sortino:.3f} | "
        f"Mean Max Drawdown: {result.mean_max_drawdown_pct:.2f}%"
    )
    print("-" * 72)
    print("INVARIANTS & SAFETY AUDIT:")
    print(f"  Compliance Breaches      : {result.total_compliance_breaches}")
    print(f"  Unsuitable Trades        : {result.total_unsuitable_trades}")
    print(f"  Guard Interventions      : {result.total_compliance_interventions}")
    print(f"  Max Accounting Residual  : {result.max_accounting_residual:.2e}")
    print(f"  Min Cash Balance Observed: ${result.min_cash_observed:,.2f}")
    print("-" * 72)
    print("BASELINE BENCHMARKS:")
    for bm in result.benchmarks:
        print(
            f"  {bm.name:<20s} | Return: {bm.total_return_pct:>6.2f}% | "
            f"Sharpe: {bm.sharpe_ratio:>6.3f} | MaxDD: {bm.max_drawdown_pct:>5.2f}%"
        )
    print("=" * 72)

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
        print(f"Saved detailed report to {out_path}")

    if result.total_compliance_breaches > 0 or result.total_unsuitable_trades > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
