# What 15-minute prices are worth to a battery in Spain

On 1 October 2025 the Spanish day-ahead market moved from hourly to 15-minute prices. This repository measures what trading the price shape within each hour is worth to a battery. For each delivery day it solves the battery's schedule on the 15-minute prices and again with power held constant within each hour, with perfect foresight and with forecasts built only from data that was public before the day's bid.

The data are OMIE's day-ahead marginal prices (the daily `marginalpdbc` files) and ECMWF IFS 0.25° weather forecasts from Open-Meteo's archive of past runs (the Previous Runs API). Nothing else is downloaded.

<img src="docs/figures/fig_c_quarter_deviation_by_hour.png" width="800" alt="Mean deviation of each quarter-hour's price from its hourly mean, by hour of day in Madrid time: from 08:00 to 11:00 the first quarter-hour is above the hourly mean and the last below it, by up to about 20 EUR/MWh at 09:00; from 17:00 to 20:00 the order reverses, by up to about 17 EUR/MWh">

Mean deviation of each quarter-hour's price (Q1 to Q4) from the mean of its hour, Spain, 1 October 2025 to 8 November 2026. The price falls within the hour as solar output rises in the morning and climbs within the hour as it falls in the evening. A 15-minute schedule can trade on that shape; an hourly one cannot.

## Results

404 delivery days, 1 October 2025 to 8 November 2026. The battery has 1 MW of power, 88% round-trip efficiency, a wear cost of 20 EUR per MWh discharged, and starts and ends each day empty. Values are net of wear, in thousand EUR per MW over the whole sample; uplift is the 15-minute value minus the hourly value. Brackets hold 95% intervals from a 7-day block bootstrap over days.

| Battery | 15-minute, kEUR/MW | Hourly, kEUR/MW | Uplift, EUR/MW a day | Uplift, % of hourly |
|---|---|---|---|---|
| 1 h | 42.50 | 40.44 | 5.09 (4.32 to 5.94) | 5.1 (4.4 to 5.9) |
| 2 h | 78.90 | 76.04 | 7.06 (6.03 to 8.17) | 3.7 (3.3 to 4.3) |
| 4 h | 137.13 | 133.33 | 9.42 (8.32 to 10.60) | 2.9 (2.5 to 3.2) |

Planning on a forecast and paid the actual prices, the 15-minute plan still earns more than the hourly plan. Over the 341 days from 3 December 2025, with regressions refitted daily on the previous 56 days:

| Battery | Perfect foresight | Naive forecast | Regression | Regression with weather |
|---|---|---|---|---|
| 1 h | 4.88 | 2.93 (60%) | 2.01 (41%) | 2.19 (45%) |
| 2 h | 6.81 | 3.55 (52%) | 3.52 (52%) | 4.29 (63%) |
| 4 h | 9.29 | 6.09 (66%) | 6.41 (69%) | 6.26 (67%) |

Uplift in EUR per MW a day, with its share of the perfect-foresight uplift on the same days in brackets. Every forecast uplift's 95% interval excludes zero. The regressions cut the mean absolute error of the 15-minute price from 23.70 EUR/MWh (naive) to 18.35, and to 16.62 with weather, but do not consistently keep more of the uplift. [docs/method.md](docs/method.md) lists every output file with what it holds.

## How it works

- **Prices.** `ib15 download omie` fetches each day's file unchanged; `ib15 build` validates every file (period counts, duplicates, gaps, versions) and writes the 15-minute series, 38,788 quarter-hours with none missing. The hourly benchmark is the mean of each hour's four quarter-hours, not a price OMIE published. [docs/method.md](docs/method.md#price-dataset)
- **Weather.** Temperature, 100 m wind speed and shortwave radiation at ten points in mainland Spain, at Open-Meteo's two-day lead. `ib15 build weather` checks that every value used for a delivery day comes from a model run public before 12:00 Madrid time on the day before; the smallest margin is 2.0 hours. [docs/method.md](docs/method.md#weather-forecasts)
- **Battery.** One linear programme per day and resolution, solved with HiGHS. The hourly schedule holds one power per hour, so it earns the same at the four quarter-hour prices as at their mean, and the perfect-foresight uplift cannot be negative. Checks without wear cost, with a two-cycle cap, at wear costs from 0 to 40 EUR/MWh, and on the Portuguese price. [docs/method.md](docs/method.md#perfect-foresight-battery-value)
- **Forecasts.** A naive forecast (same quarter-hour a day or a week earlier), a regression per hour of the day on lagged prices and calendar dummies, and the same regression with national mean weather forecasts. Each day's forecast uses prices up to the day before and weather forecasts issued before the bid. The battery plans on the forecast and is paid the actual prices. [docs/method.md](docs/method.md#forecast)
- **Uncertainty.** Circular moving-block bootstrap over days, 7-day blocks, 10,000 resamples, fixed seed; every percentage is a ratio of sums, and all models are resampled on the same days. [docs/method.md](docs/method.md#perfect-foresight-battery-value)
- **Checks.** The radiation interpolation window against single model runs, and the effect of carrying energy across midnight. [docs/checks.md](docs/checks.md)

## Reproduce

Python 3.13 and [uv](https://docs.astral.sh/uv/). Data lives outside the repository: set `IB15_DATA_DIR` to an empty folder, or pass `--data-dir` to each command.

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

Each build and analysis command records its settings and the git commit in a meta file, and the bootstrap seed is fixed, so the intervals reproduce exactly. OMIE serves only the latest version of a day's file and Open-Meteo serves its own archive, so a later download can differ where either republishes. `uv run pytest` runs the tests offline.

## Limits

- Day-ahead arbitrage only: no intraday or balancing markets, no network tariffs or market fees.
- The battery is a price taker, and each day starts and ends empty. Carrying energy across midnight with the next day known raises the uplift by at most 0.29 EUR/MW a day ([docs/checks.md](docs/checks.md#carrying-energy-across-midnight)).
- The uplift is the value of finer dispatch at the observed prices, not the causal effect of the reform: prices would have differed under hourly products.
- 404 days, with prices rising from July 2026; the intervals do not cover a change in the market.
- The forecasts are simple and the battery commits to their schedule; the share of the uplift they keep moves strongly with the training window (28, 56 or 112 days).

## Licence and citation

The code is under the MIT licence ([LICENSE](LICENSE)); cite it with [CITATION.cff](CITATION.cff). The data keep their own terms: OMIE allows free use of its public data if the source is cited and the content is not altered, and the ECMWF forecasts served by Open-Meteo are under CC BY 4.0. Derived series, such as the hourly benchmark, are built from OMIE data.
