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
dr_t =\kappa \left(\theta − r_t\right)dt + \sigma dW_t
$$

Discretised exactly to avoid negative rates from naive Euler steps:

$$
r_{t+1} = \theta + (r_t - \theta)e^{-\kappa \Delta t} + \sigma \sqrt{\frac{1 - e^{-2\kappa \Delta t}}{2\kappa}}Z
$$

where $Z \sim \mathcal{N}(0, 1)$. Rates are floored at −0.5%.

### 1.2 Net Operating Income – log-normal with drift

Monthly NOI is simulated as a log-normal process with a 2% annual growth
drift and 10% annualised volatility. The output is an *annualised* NOI level
each month; cash is obtained by multiplying by `dt = 1/12`.

### 1.3 Debt service

- **Unhedged:** `interest = loan_amount × (SONIA + spread) × dt`
- **Hedged:**
  - The loan still pays floating.
  - The swap pays `swap_notional × (fixed − SONIA) × dt` on 70% of the loan.
  - Total hedged interest = `loan_interest + swap_cashflow`

With `hedge_ratio = h`, the effective all-in rate is:

$$
r_{\text{eff}} = (1 - h)\cdot\text{SONIA} + \text{spread} + h\cdot\text{fixed}
$$


So the standard deviation of debt service drops by a factor `(1 − h)` = **70%**
but the **mean** rate rises from `spread + E[SONIA]` to
`spread + h·fixed + (1 − h)·E[SONIA]`, i.e. an extra `h·(fixed − E[SONIA])`.

### 1.4 DSCR covenant test

Monthly DSCR = `NOI × dt / interest`. A covenant breach is flagged in any
month where `DSCR < 1.25`. The model reports the probability that **at least
one** breach occurs over the 5-year hold.

### 1.5 Exit value

Exit cap rate is a base cap (NOI₁ / price) plus a shock that is partially
correlated to the terminal SONIA path (ρ = 0.35):

$$
\text{exit}_{\text{cap}} = \text{base}_{\text{cap}} + 0.006\cdot\left(\rho\, z_{\text{terminal}} + \sqrt{1 - \rho^2}\, z_{\text{idio}}\right)
$$

The exit cap is clipped to `[3%, 12%]`, exit value = `NOI_terminal / exit_cap`,
and the loan balance is repaid from proceeds before equity gets the residual.

### 1.6 Returns

Equity cash flows: `−equity_amount` at t₀, then `NOI·dt − interest` each month,
plus `exit_value − loan` at the end. IRRs are computed on a **monthly** basis
with `numpy_financial.irr` and annualised with `(1 + IRR_m)^12 − 1`.

---

## 2. Key inputs (defaults in `DealParams`)

| Parameter | Value |
|---|---|
| Property value | £75,000,000 |
| Loan amount (60% LTV) | £45,000,000 |
| Equity | £30,000,000 |
| Year-1 NOI | £4,500,000 |
| NOI growth / vol | 2% / 10% |
| Loan spread | 250 bps |
| DSCR covenant | 1.25× |
| Swap fixed rate | 4.00% |
| Hedge ratio | 70% |
| Short rate `r₀` | 3% |
| OU `κ` / `θ` / `σ` | 1.20 / 3.00% / 1.00% |
| Exit cap vol (abs) | 0.60% |
| Exit cap ρ to terminal SONIA | 0.35 |
| Exit cap floor / cap | 3% / 12% |
| Simulations / Years / Payments | 10,000 / 5 / 12 (monthly) |
| RNG seed | 42 |

---


Two diagnostics are plotted:

1. The first 50 simulated all-in floating rates (SONIA + spread) over 60 months.
2. Overlaid histograms of unhedged and hedged equity IRRs with P5 / P50 / P95 lines.

---

## 4. What the results tell you

This is the interesting – and slightly counter-intuitive – part of the model:

- **The hedge does exactly what it is supposed to do on the risk side.**
  Debt-service volatility falls by ~70% (matching `1 − hedge_ratio`), and the
  IRR distribution is clearly tightened.

- **But it costs money on the return side in this scenario.**
  Because the swap is struck at 4.00% while the expected short rate is only
  3.00%, the *average* effective all-in rate rises from ~5.50% to ~6.20%.
  That extra ~70 bps of coupon compounds over 60 months and pushes the median
  IRR down by ~1.1 pp, and the mean IRR down by ~1.1 pp.

- **The covenant breach probability actually goes *up* for the hedge.**
  Higher average coupon means lower monthly DSCR in the average path; and
  because the hedge doesn't reduce NOI volatility, the "bad NOI" paths still
  breach the covenant, now from a higher interest baseline.

- **Both tails get worse for the hedge, not better.**
  P5 IRR goes from −11.9% to −13.3%, P95 from 28.7% to 27.7%. The whole
  distribution shifts down. The hedge reduces *variance* but the *mean shift*
  dominates in this parameter set.

**Bottom line:** this is not a "hedging is bad" result. It is a demonstration
that a hedge struck **above** the expected floating rate is a *carry cost*, and
that the carry cost can dominate the variance reduction if the hedge ratio is
high and the fixed rate is rich. To make the hedge accretive, either (i) lower
the strike, (ii) lower the hedge ratio, or (iii) raise `θ` (the long-run
SONIA assumption) so the swap is closer to fair.

---

## 5. How to run

```bash
pip install numpy pandas matplotlib numpy-financial
jupyter notebook "REDF&HEDGE.ipynb"
