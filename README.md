# What 15-minute prices are worth to a battery in Spain

On 1 October 2025 the Spanish day-ahead market moved from hourly to 15-minute prices. I measured
what trading the price shape within each hour is worth to a battery: for each delivery day, the
battery's best schedule on the 15-minute prices against its best schedule with power held constant
within each hour.

With perfect foresight, a 1-hour battery earns 5.1% more at 15 minutes, a 4-hour battery 2.9% more.
Planning on forecasts made from public data at bid time, over the 341 days from 3 December 2025,
the 15-minute plan still earns 2.0 to 6.4 EUR per MW a day more, 41% to 69% of the
perfect-foresight difference.

Paper: [doi:10.5281/zenodo.25092016](https://doi.org/10.5281/zenodo.25092016) · data and code:
[doi:10.5281/zenodo.25091849](https://doi.org/10.5281/zenodo.25091849)

<img src="docs/figures/fig_c_quarter_deviation_by_hour.png" width="800" alt="Mean deviation of each quarter-hour's price from its hourly mean, by hour of day in Madrid time: from 08:00 to 11:00 the first quarter-hour is above the hourly mean and the last below it, by up to about 20 EUR/MWh at 09:00; from 17:00 to 20:00 the order reverses, by up to about 17 EUR/MWh">

Mean deviation of each quarter-hour's price (Q1 to Q4) from the mean of its hour, 1 October 2025
to 8 November 2026. The price falls within the hour as solar output rises in the morning and climbs
within the hour as it falls in the evening. A 15-minute schedule can trade on that shape; an hourly
one cannot.

## Results

404 delivery days, 1 October 2025 to 8 November 2026, with perfect foresight. The battery has 1 MW
of power, 88% round-trip efficiency, a wear cost of 20 EUR per MWh discharged, and starts and ends
each day empty. Values are net of wear, in thousand EUR per MW over the whole sample; uplift is the
15-minute value minus the hourly value. Brackets hold 95% intervals from a 7-day block bootstrap
over days.

| Battery | 15-minute, kEUR/MW | Hourly, kEUR/MW | Uplift, EUR/MW a day | Uplift, % of hourly |
|---|---|---|---|---|
| 1 h | 42.50 | 40.44 | 5.09 (4.32 to 5.94) | 5.1 (4.4 to 5.9) |
| 2 h | 78.90 | 76.04 | 7.06 (6.03 to 8.17) | 3.7 (3.3 to 4.3) |
| 4 h | 137.13 | 133.33 | 9.42 (8.32 to 10.60) | 2.9 (2.5 to 3.2) |

The forecast results, per model and battery, are in
[docs/method.md](docs/method.md#forecast-results).

## How it works

The inputs are OMIE's day-ahead prices and ECMWF weather forecasts from Open-Meteo's archive of past
runs; nothing else is downloaded. Each day's price file is validated, and every weather value is
checked to come from a model run that was public before the day's bid. The battery is one linear
programme per day and resolution, solved with HiGHS; the hourly benchmark is the mean of each hour's
four quarter-hours. The forecasts are a naive one and two regressions, one with weather; the battery
plans on the forecast and is paid the actual prices. [docs/method.md](docs/method.md) has the
detail and every output file, and [docs/checks.md](docs/checks.md) the robustness checks.

## Reproduce

Python 3.13 and [uv](https://docs.astral.sh/uv/). Data lives outside the repository: set
`IB15_DATA_DIR` to an empty folder, or pass `--data-dir` to each command.

```
uv sync --locked
export IB15_DATA_DIR=/path/to/data
uv run ib15 download omie --start 2025-10-01 --end 2026-11-08
uv run ib15 build
uv run ib15 download weather
uv run ib15 build weather
uv run ib15 perfect-foresight
uv run ib15 eda
uv run ib15 forecast
```

The bootstrap seed is fixed, so the intervals reproduce exactly. OMIE and Open-Meteo can republish,
so a later download can differ. `uv run pytest` runs the tests offline.

## Limits

- Day-ahead arbitrage only: no intraday or balancing markets, no network tariffs or market fees.
- The battery is a price taker, and each day starts and ends empty. Carrying energy across midnight
  with the next day known raises the uplift by at most 0.29 EUR/MW a day ([docs/checks.md](docs/checks.md#carrying-energy-across-midnight)).
- The uplift is the value of finer dispatch at the observed prices, not the causal effect of the
  reform: prices would have differed under hourly products.
- 404 days, with prices rising from July 2026; the intervals do not cover a change in the market.
- The forecasts are simple and the battery commits to their schedule; the share of the uplift they
  keep moves strongly with the training window (28, 56 or 112 days).

## Licence and citation

The code is MIT ([LICENSE](LICENSE)). Cite the paper,
[doi:10.5281/zenodo.25092016](https://doi.org/10.5281/zenodo.25092016), or use
[CITATION.cff](CITATION.cff). OMIE allows free use of its public data if the source is cited and the
content is not altered; the ECMWF forecasts served by Open-Meteo are CC BY 4.0. Derived series, such
as the hourly benchmark, are built from OMIE data.
