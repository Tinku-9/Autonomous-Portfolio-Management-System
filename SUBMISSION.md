# Technical Submission Report

**Submission Header:** Problem 5 – Autonomous Portfolio Management System  
**Candidate Name:** Thinakkar T  
**Institution & Roll Identifier:** Vellore Institute of Technology Chennai | 23BCE1751  
**GitHub Repository Link:** `https://github.com/Tinku-9/Autonomous-Portfolio-Management-System`  
**Target Commit Hash:** `b7c09d1c3201f849fb53f34be1c533dc2c7e9921`  

---

## 1. Problem Definition
Problem 5 requires an autonomous multi-agent asset management platform executing continuous management across **50 distinct client accounts** over a **2-year horizon (504 trading days)**—25,200 account-days—with **zero compliance breaches** and **zero unsuitable trades** under dynamic market regimes, cashflows, and adversarial stress.

## 2. Solution Approach with Use Case
From a wealth-manager's viewpoint, the platform runs daily end-to-end portfolio operations:
1. **Market Ingestion**: Reads multi-regime market bars or external CSV/JSON feeds, sanitizing missing or corrupted ticks.
2. **Client Lifecycle**: Applies scheduled cashflows and mid-horizon Investment Policy Statement (IPS) updates.
3. **Portfolio Rebalancing**: Optimizes target weights within risk-tier, ESG, sector, and drawdown bounds.
4. **Compliance Verification**: An independent pre-trade guard vetoes or projects violating orders before settlement.
5. **Interactive Oversight**: Evaluators inspect all 50 accounts, veto logs, and stress tests via CLI or web dashboard.

**Trade-Off**: Instead of invoking live LLM APIs inside the 25,200-step trading loop (high latency, non-deterministic, offline risk), we engineered deterministic domain agents guarded by a mathematical compliance kernel.

## 3. User Interface Design
A FastAPI dashboard shows portfolio and benchmark charts, per-account IPS headroom, veto logs, CSV/JSON feeds, and a downloadable six-run audit (three regimes × two seeds).

## 4. System Architecture & Technical Approach
Five decoupled agents communicate via typed domain schemas (`src/domain/models.py`):
- **`MarketRegimeAgent`**: Computes 60-day EWMA covariance shrunk 25% toward diagonal and eigenvalue-floored (`>=1e-5`) for Positive Semi-Definiteness. Classifies `BULL`, `NORMAL`, `HIGH_VOL`, `CRASH`, and `LIQUIDITY_STRESS` causally via 20-day volatility, equity drawdown, correlation, and spread stress.
- **`ClientProfilerAgent`**: Instantiates 50 accounts across 5 archetypes (`CONSERVATIVE_RETIREE`, `INCOME_FOCUSED`, `BALANCED_GROWTH`, `AGGRESSIVE_ALPHA`, `ESG_INSTITUTIONAL`), quarterly cashflows, and mid-horizon IPS updates. Tracks Time-Weighted Return (`twr_index`) so cashflows never distort drawdown.
- **`PortfolioOptimizerAgent`**: Solves constrained MVO with smoothed L1 turnover penalty (`SLSQP`, analytical Jacobians over eligible subspace) plus risk-parity fallback.
- **`ComplianceGuardAgent`**: Zero-trust pre-trade gate projecting orders into the feasible IPS polytope.
- **`ExecutionSettlementAgent`**: Settles sells before buys with half-spread plus square-root market-impact slippage.

## 5. Invariants, Concurrency & Edge Conditions
Enforced non-negotiable invariants (`INV-01`–`INV-07`):
- **Suitability**: Blocks assets above `max_risk_tier`, in `excluded_sectors`, or below `min_esg_score`; forces exits on IPS tightening.
- **No Shorting & Atomic Cash**: Clamps sells to held shares; settles sells first; reserves slippage + `min_cash_ratio * NAV` before buys (`cash >= 0`, accounting residual `<1e-6`).
- **Concentration & Liquidity**: Caps single-asset, sector, equity weights, and `max_adv_participation * daily_volume`; halts trading on stale/NaN ticks.
- **Drawdown Circuit Breaker**: Switches to capital preservation at `>=85%` of `max_drawdown_limit`.
Verified against `-35%` flash crashes, correlation spikes, 82% ADV droughts, corrupted ticks, Hypothesis property fuzzing, and rogue order injection.

## 6. Empirical Benchmarks & Performance Metrics
Benchmarked on Python 3.10.5 (`numpy==1.26.4`, `scipy==1.13.1`), 50 accounts × 504 days (25,200 account-days), seed `42`, 14 cross-asset universe, 5-day periodic + drift triggers:

| Scenario | Runtime | p50 / p95 / p99 | Mean Sharpe (60/40) | Mean MaxDD (60/40) | Breaches / Unsuitable |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Normal | 33.04s | 0.085 / 5.395 / 8.284 ms | 1.294 (1.020) | 6.09% (10.82%) | 0 / 0 |
| Crash | 33.14s | 0.083 / 5.213 / 7.798 ms | 0.936 (0.214) | 7.18% (22.63%) | 0 / 0 |
| Adversarial | 36.23s | 0.089 / 6.003 / 9.680 ms | 0.526 (0.737) | 6.02% (22.83%) | 0 / 0 |

Max accounting residual across 75,600 scenario account-days: `0.00e+00`.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Off**: Sequential SLSQP prioritizes exact constraint feasibility over raw speed (~33s for 50 accounts). Subspace reduction and analytical Jacobians eliminated degenerate bounds and cut solver latency.
- **10x Scale Bottleneck (500+ Accounts)**: Per-account SLSQP solves scale linearly and become CPU-bound. **Remediation**: Bucket accounts by IPS profile or parallelize independent solves via `ProcessPoolExecutor` / Ray with shared covariance factorization.
- **Hosting Runtime**: Vercel currently requires Python 3.12+; its hosted demo uses 3.12 while CI and reported benchmarks use Python 3.10.5.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Utilized**: Antigravity AI (Gemini 4 Hydrogen) for architecture, optimization, and test scaffolding; OpenAI Codex for dashboard, Vercel configuration, and audit reporting.
- **Diagnosed Flaw & Fix**: Initial runs flagged `202` unsuitable trades on `ACC-038` after a mid-horizon ESG IPS tightening on Day 302. Diagnosis showed `ComplianceGuardAgent` rounded full-exit sell quantities (`round(qty, 6)`), leaving `~4e-7` residual shares—above the `1e-9` audit check yet below the `1e-6` dust threshold. Fixed by preserving exact held quantities on full liquidations and snapping sub-`1e-6` remainders to zero on settlement, achieving `0` unsuitable trades.
