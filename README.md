# Real Estate Debt & Interest Rate Hedge Simulator

A Monte Carlo simulation of a leveraged commercial real estate acquisition
(£75m property, 60% LTV, 5-year hold) that compares **equity IRR distributions**
and **DSCR covenant breach risk** under two financing structures:

- **Unhedged** – floating-rate loan (SONIA + 250 bps)
- **Hedged** – same loan plus a 5-year interest-rate swap on 70% of the notional
  (fixed 4.00% vs SONIA)

The goal is to quantify the trade-off between **debt-service volatility reduction**
and **expected return give-up** caused by locking in a fixed rate that is
in-the-money at inception.

## 1. Model overview

The model is built as a single notebook (`REDF&HEDGE.ipynb`) and is organised in
four blocks:

| Block | Purpose |
|-------|---------|
| `DealParams` (dataclass) | All deal, debt, hedge, rate-model and simulation inputs in one place |
| Core functions | Rate simulation, NOI simulation, exit cap-rate simulation, IRR |
| `run_model()` | Runs all paths and produces summary table + headline dict |
| `main()` | Prints results and draws diagnostics plots |

### 1.1 Interest rates – OU / Vasicek (exact discretisation)

Short-rate paths are simulated with a mean-reverting Ornstein–Uhlenbeck process:

$$
\int_0^\infty e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2}
$$
