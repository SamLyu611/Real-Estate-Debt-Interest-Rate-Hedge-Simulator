"""Paired Monte Carlo comparison of floating and partially hedged property debt."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Tuple

# ----------------------------
# 1. Parameters
# ----------------------------

@dataclass
class DealParams:
    # Deal size
    property_value: float = 75_000_000
    loan_amount: float = 45_000_000  # 60% LTV
    equity_amount: float = 30_000_000

    # Operating assumptions
    noi_year1: float = 4_500_000      # ~6% cap on £75m
    noi_growth_annual: float = 0.02
    noi_vol_annual: float = 0.10      # NOI vol (annualised)

    # Debt terms
    spread_annual: float = 0.025      # SONIA + 250bps
    interest_only: bool = True

    # Covenant
    dscr_covenant: float = 1.25

    # Swap hedge
    swap_fixed_rate_annual: float = 0.04
    hedge_ratio: float = 0.7          # Hedging only 70%

    # Simulation controls
    n_sims: int = 10000
    years: int = 5
    payments_per_year: int = 12
    seed: int = 42

    # Rate model (OU/Vasicek)
    r0: float = 0.03
    kappa: float = 1.2
    theta: float = 0.03
    sigma: float = 0.01

    # Exit cap rate
    exit_cap_vol_abs: float = 0.006   # absolute cap rate vol
    exit_cap_rho_to_terminal_rate: float = 0.35  # corr with terminal SONIA
    exit_cap_floor: float = 0.03
    exit_cap_cap: float = 0.12

# ----------------------------
# 2. Core simulation functions
# ----------------------------

def simulate_ou_rates_exact(
    n_sims: int,
    n_steps: int,
    dt: float,
    r0: float,
    kappa: float,
    theta: float,
    sigma: float,
    rng: np.random.Generator
) -> np.ndarray:
    """Simulate OU/Vasicek short rate paths using exact discretisation."""
    rates = np.zeros((n_sims, n_steps), dtype=float)
    rates[:, 0] = r0

    exp_kdt = np.exp(-kappa * dt)
    var = (sigma**2) * (1 - np.exp(-2 * kappa * dt)) / (2 * kappa)

    for t in range(1, n_steps):
        z = rng.standard_normal(n_sims)
        rates[:, t] = theta + (rates[:, t - 1] - theta) * exp_kdt + np.sqrt(var) * z

    return np.clip(rates, -0.005, None)

def build_noi_paths(
    noi_year1: float,
    noi_growth_annual: float,
    n_sims: int,
    n_steps: int,
    payments_per_year: int,
    rng: np.random.Generator,
    noi_vol_annual: float = 0.10
) -> np.ndarray:
    """
    Stochastic NOI paths (lognormal). Output is an annual NOI level each month;
    we multiply by dt later to convert into monthly cash.
    """
    g = (1 + noi_growth_annual) ** (1 / payments_per_year) - 1
    drift = np.log(1 + g) - 0.5 * (noi_vol_annual / np.sqrt(payments_per_year))**2
    eps = rng.standard_normal((n_sims, n_steps))
    log_noi = np.log(noi_year1) + np.cumsum(
        drift + (noi_vol_annual / np.sqrt(payments_per_year)) * eps,
        axis=1
    )
    return np.exp(log_noi)

def irr_periodic(cf: np.ndarray) -> float:
    import numpy_financial as npf
    return float(npf.irr(cf))

def simulate_exit_cap_rates(
    base_cap: float,
    terminal_rate: np.ndarray,
    rng: np.random.Generator,
    vol_abs: float,
    rho_to_terminal_rate: float,
    floor: float,
    cap: float
) -> np.ndarray:
    """
    Exit cap rate = base cap + correlated shock to terminal SONIA + idiosyncratic shock.
    - terminal_rate: shape (n_sims,)
    - vol_abs is absolute cap vol (e.g., 0.006 = 60 bps)
    """
    n_sims = terminal_rate.shape[0]

    # Standardise terminal rate
    tr = terminal_rate
    tr_std = (tr - tr.mean()) / (tr.std(ddof=0) + 1e-12)

    # Correlated + idiosyncratic components
    z_idio = rng.standard_normal(n_sims)
    shock = rho_to_terminal_rate * tr_std + np.sqrt(max(0.0, 1 - rho_to_terminal_rate**2)) * z_idio

    exit_cap = base_cap + vol_abs * shock
    return np.clip(exit_cap, floor, cap)

# ----------------------------
# 3. Model runner
# ----------------------------

def run_model(
    p: DealParams
) -> Tuple[pd.DataFrame, Dict[str, float], Dict[str, Dict[str, float]], np.ndarray, np.ndarray]:
    if not p.interest_only:
        raise ValueError("Only interest-only debt is supported")
    if not 0 <= p.hedge_ratio <= 1 or not -1 <= p.exit_cap_rho_to_terminal_rate <= 1:
        raise ValueError("Check the hedge ratio and exit cap correlation")
    if min(p.n_sims, p.years, p.payments_per_year) < 1:
        raise ValueError("Simulation dimensions must be positive")
    if min(p.kappa, p.loan_amount, p.equity_amount, p.noi_year1, p.exit_cap_floor) <= 0:
        raise ValueError("Positive mean reversion, capital, NOI and cap floor required")
    if p.exit_cap_cap < p.exit_cap_floor or p.noi_growth_annual <= -1:
        raise ValueError("Invalid exit cap bounds or NOI growth")
    if min(p.sigma, p.noi_vol_annual, p.exit_cap_vol_abs) < 0:
        raise ValueError("Volatilities cannot be negative")
    if not np.isclose(p.loan_amount + p.equity_amount, p.property_value, rtol=0, atol=0.01):
        raise ValueError("Debt and equity must fund the purchase price")
    rng = np.random.default_rng(p.seed)

    n_steps = p.years * p.payments_per_year
    dt = 1 / p.payments_per_year

    # 1) Rates
    sonia = simulate_ou_rates_exact(
        n_sims=p.n_sims,
        n_steps=n_steps,
        dt=dt,
        r0=p.r0,
        kappa=p.kappa,
        theta=p.theta,
        sigma=p.sigma,
        rng=rng
    )

    # 2) NOI (stochastic)
    noi = build_noi_paths(
        noi_year1=p.noi_year1,
        noi_growth_annual=p.noi_growth_annual,
        n_sims=p.n_sims,
        n_steps=n_steps,
        payments_per_year=p.payments_per_year,
        rng=rng,
        noi_vol_annual=p.noi_vol_annual
    )

    # 3) Debt service
    all_in_rate = sonia + p.spread_annual
    interest_unhedged = p.loan_amount * all_in_rate * dt  # (n_sims, n_steps)

    # 4) Hedged debt service
    swap_notional = p.hedge_ratio * p.loan_amount


    # Swap cashflow = swap_notional × (fixed − floating)
    swap_cashflow = swap_notional * (p.swap_fixed_rate_annual - sonia) * dt

    # Total hedged interest
    interest_hedged = interest_unhedged + swap_cashflow

    if np.any(interest_unhedged <= 0) or np.any(interest_hedged <= 0):
        raise ValueError("The DSCR calculation requires positive debt service")
    # 5) DSCR
    dscr_unhedged = (noi * dt) / interest_unhedged
    dscr_hedged = (noi * dt) / interest_hedged

    breach_any_unhedged = (dscr_unhedged < p.dscr_covenant).any(axis=1)
    breach_any_hedged = (dscr_hedged < p.dscr_covenant).any(axis=1)

    # 6) Exit value
    base_cap = p.noi_year1 / p.property_value
    terminal_sonia = sonia[:, -1]
    exit_cap = simulate_exit_cap_rates(
        base_cap=base_cap,
        terminal_rate=terminal_sonia,
        rng=rng,
        vol_abs=p.exit_cap_vol_abs,
        rho_to_terminal_rate=p.exit_cap_rho_to_terminal_rate,
        floor=p.exit_cap_floor,
        cap=p.exit_cap_cap
    )

    noi_terminal_annual = noi[:, -1]
    terminal_value = noi_terminal_annual / exit_cap
    sale_to_equity = terminal_value - p.loan_amount

    # 7) Equity CFs
    equity_cf_unhedged = (noi * dt) - interest_unhedged
    equity_cf_hedged = (noi * dt) - interest_hedged

    cfu = np.zeros((p.n_sims, n_steps + 1), dtype=float)
    cfh = np.zeros((p.n_sims, n_steps + 1), dtype=float)
    cfu[:, 0] = -p.equity_amount
    cfh[:, 0] = -p.equity_amount
    cfu[:, 1:] = equity_cf_unhedged
    cfh[:, 1:] = equity_cf_hedged
    cfu[:, -1] += sale_to_equity
    cfh[:, -1] += sale_to_equity

    # 8) IRRs
    irr_u_m = np.array([irr_periodic(cfu[i]) for i in range(p.n_sims)], dtype=float)
    irr_h_m = np.array([irr_periodic(cfh[i]) for i in range(p.n_sims)], dtype=float)
    irr_u = (1 + irr_u_m) ** p.payments_per_year - 1
    irr_h = (1 + irr_h_m) ** p.payments_per_year - 1

    def pct(x: np.ndarray, q: float) -> float:
        return float(np.nanpercentile(x, q))

    summary_unhedged = {
        "breach_prob_any": float(breach_any_unhedged.mean()),
        "irr_p5": pct(irr_u, 5),
        "irr_p50": pct(irr_u, 50),
        "irr_p95": pct(irr_u, 95),
        "irr_mean": float(np.nanmean(irr_u)),
    }

    summary_hedged = {
        "breach_prob_any": float(breach_any_hedged.mean()),
        "irr_p5": pct(irr_h, 5),
        "irr_p50": pct(irr_h, 50),
        "irr_p95": pct(irr_h, 95),
        "irr_mean": float(np.nanmean(irr_h)),
    }

    # 9) Debt service volatility reduction
    total_int_u = interest_unhedged.sum(axis=1)
    total_int_h = interest_hedged.sum(axis=1)

    vol_u = np.std(total_int_u)
    vol_h = np.std(total_int_h)

    vol_reduction = 1 - vol_h / vol_u if np.ptp(total_int_u) > 0 else float("nan")

    headline = {
        "property_value_gbp": p.property_value,
        "loan_amount_gbp": p.loan_amount,
        "ltv": p.loan_amount / p.property_value,
        "spread_bps": p.spread_annual * 10_000,
        "swap_fixed_bps": p.swap_fixed_rate_annual * 10_000,
        "noi_vol_annual": p.noi_vol_annual,
        "exit_cap_base": base_cap,
        "exit_cap_vol_abs": p.exit_cap_vol_abs,
        "exit_cap_rho_to_terminal_rate": p.exit_cap_rho_to_terminal_rate,
        "n_sims": p.n_sims,
        "years": p.years,
        "dscr_covenant": p.dscr_covenant,
        "debt_service_vol_reduction": float(vol_reduction),
    }

    out = pd.DataFrame(
        {
            "Metric": [
                "Breach probability (any month)",
                "Debt service vol reduction (total interest)",
                "IRR P5",
                "IRR P50 (median)",
                "IRR P95",
                "Mean IRR",
            ],
            "Unhedged": [
                summary_unhedged["breach_prob_any"],
                np.nan,
                summary_unhedged["irr_p5"],
                summary_unhedged["irr_p50"],
                summary_unhedged["irr_p95"],
                summary_unhedged["irr_mean"],
            ],
            "Hedged (swap)": [
                summary_hedged["breach_prob_any"],
                float(vol_reduction),
                summary_hedged["irr_p5"],
                summary_hedged["irr_p50"],
                summary_hedged["irr_p95"],
                summary_hedged["irr_mean"],
            ],
        }
    )

    return out, headline, {"unhedged": summary_unhedged, "hedged": summary_hedged}, irr_u, irr_h


def diagnostics(p, irr_u, irr_h):
    """Replay the same seeded rate paths and compare IRRs on shared bins."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    steps = p.years * p.payments_per_year
    rates = simulate_ou_rates_exact(p.n_sims, steps, 1 / p.payments_per_year,
                                    p.r0, p.kappa, p.theta, p.sigma,
                                    np.random.default_rng(p.seed))
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    blue, orange = "#185585", "#b54914"
    left.plot(np.arange(1, steps + 1), rates[:50].T + p.spread_annual,
              color=blue, alpha=.16, linewidth=1)
    left.set(title="Floating loan rate", xlabel="Payment period", ylabel="Annual rate")
    left.yaxis.set_major_formatter(PercentFormatter(1))
    right.set(title="Annual equity IRR", xlabel="Annual return", ylabel="Paths")
    right.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    bins = np.histogram_bin_edges(np.concatenate([x[np.isfinite(x)] for x in (irr_u, irr_h)]), bins=45)
    for values, label, colour in [(irr_u, "Floating", blue), (irr_h, "With swap", orange)]:
        valid = values[np.isfinite(values)]
        right.hist(valid, bins=bins, histtype="step", lw=2, color=colour,
                   label=f"{label} · median {np.median(valid):.2%}")
        right.axvline(np.median(valid), linestyle="--", lw=1, color=colour)
    right.legend(frameon=False, fontsize=9)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
    return fig


def main():
    import argparse
    import matplotlib
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=int, default=DealParams.n_sims)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.paths < 2:
        parser.error("Use at least two paths for a volatility comparison.")
    p = DealParams(n_sims=args.paths)
    table, _, _, floating, swap = run_model(p)
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / "summary.csv", index=False)
    diagnostics(p, floating, swap).savefig(args.output / "diagnostics.png", dpi=150)
    print(f"{p.n_sims:,} paths | seed {p.seed}")
    print(table.to_string(index=False, na_rep="—", float_format=lambda v: f"{v:.2%}"))
    print(f"Finite IRRs | floating {np.isfinite(floating).sum()} | swap {np.isfinite(swap).sum()}")


if __name__ == "__main__":
    main()
