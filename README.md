# Real Estate Debt & Interest Rate Hedge Simulator

Would fixing 70% of a £45m loan reduce the risk of a covenant breach? This Monte Carlo model compares two ways to finance the same £75m property over five years. Both structures use the same 10,000 simulated paths for interest rates, operating income and exit values.

> This is a research/educational project, not investment advice. All figures are model outputs based on simulated data and illustrative assumptions.

[View the executed notebook](REDF%26HEDGE.ipynb) · [Inspect the model](simulator.py) · [Review the tests](test_simulator.py)

## What the hedge changes

The swap **cuts the standard deviation of total interest by 70%**. In this scenario it also increases the probability of at least one debt service coverage ratio (DSCR) breach by **3.39 percentage points**.

| Five-year simulation, seed 42 | Floating | 70% swapped |
| --- | ---: | ---: |
| Initial annual borrowing rate | 5.50% | 6.20% |
| Any monthly DSCR below 1.25× | 11.94% | 15.33% |
| Annual equity IRR, 5th percentile | −11.87% | −13.33% |
| Median annual equity IRR | 11.35% | 10.27% |
| Annual equity IRR, 95th percentile | 28.72% | 27.77% |
| Mean annual equity IRR | 10.22% | 9.12% |
| Paths with a finite IRR | 9,932 | 9,928 |

The swap pays 4% fixed and receives the simulated floating rate on £31.5m. At the initial 3% floating rate, that costs an extra £315,000 annualised. Higher payments leave less room for weak operating income, even though interest costs vary less. The notebook tests alternative fixed rates using the same random seed.

## Reproduce the results

Use Python 3.13 and run the commands from a terminal. The model needs no API keys or external data. The initial package installation requires internet access.

```sh
git clone https://github.com/SamLyu611/Real-Estate-Debt-Interest-Rate-Hedge-Simulator.git
cd Real-Estate-Debt-Interest-Rate-Hedge-Simulator
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python simulator.py
```

On Windows PowerShell, use `py -3.13 -m venv .venv` and `.venv\Scripts\Activate.ps1` for the environment steps.

The command prints the table, writes decimal returns to `outputs/summary.csv` and saves the rate paths and IRR chart to `outputs/diagnostics.png`. For a quicker check, run `python simulator.py --paths 100 --output outputs/quick`. The smaller sample gives different estimates.

To explore the notebook in the same environment, install JupyterLab and run all cells in order.

```sh
python -m pip install jupyterlab
jupyter lab "REDF&HEDGE.ipynb"
```

## Model mechanics

- **Capital structure** — £30m equity and £45m interest-only debt at SONIA plus 250 basis points. The principal is repaid at sale.
- **Rates** — Monthly rates follow the exact Gaussian transition of an Ornstein–Uhlenbeck process. The starting rate and long-run mean are 3%, mean reversion is 1.2 per year and annual volatility is 1 percentage point. The model floors observed rates at −0.5%.
- **Income** — Annualised net operating income starts at £4.5m. It follows an independent lognormal process with 2% expected annual growth and 10% volatility.
- **Debt service** — The hedged annual rate equals the loan spread plus 30% of floating SONIA and 70% of the fixed swap rate. Only 30% of the original rate exposure remains. The model divides monthly operating income by interest including swap settlements to calculate DSCR.
- **Sale** — Terminal annualised income divided by the exit capitalisation rate gives the sale value. The exit rate starts from 6%, with a 60 basis point shock and a 0.35 loading on standardised terminal SONIA. Bounds are 3% and 12%.
- **Equity returns** — Cash flows include initial equity, monthly income less interest, and net sale proceeds. The model compounds the periodic IRR over the configured number of payments per year.

## Interpretation and limitations

Every path counts in the covenant test. The IRR statistics exclude paths for which the solver returns no finite IRR. Those exclusions can affect the downside estimates. Cash flows with several sign changes can also have multiple IRRs.

A breach is a monitoring flag. The simulation does not trigger acceleration, refinancing or forced sale. Negative net sale proceeds remain an equity cash outflow. The model omits transaction costs, taxes and swap collateral. The fixed rate is an input, with no market calibration or upfront swap valuation.

## Licence

The project code is available under the [MIT licence](LICENSE). All input paths are simulated.
