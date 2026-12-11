# Checks

Checks of assumptions behind the published results. None of them changes a reported number.

## Radiation interpolation window

The weather dataset uses Open-Meteo's `_previous_day2` series, which takes each 3-hourly ECMWF IFS point from the latest run at least 48 hours older and then interpolates the hours in between. `build weather` checks that every value used for a delivery day comes from a run public before that day's bid. Only temperature had been checked against single runs. This check covers shortwave radiation.

Open-Meteo interpolates radiation with `interpolateSolarBackwards`: a Hermite curve through the clearness index (the 3-hourly mean divided by the extraterrestrial mean), with each 3-hourly mean placed at the middle of its 3 hours. An hourly mean labelled L, on the 3-hourly grid, therefore sits a third of the way between the points at L and L + 3 h and uses the points at L - 3 h, L, L + 3 h and L + 6 h. Temperature and wind at a grid label are the grid value itself. The check had assumed the same for radiation.

Test, run on 2026-12-11. For Madrid, Sevilla, Lugo and Barcelona, over 20 to 22 June and 5 to 7 November 2026, the `_previous_day2` radiation series was set against the ECMWF IFS 0.25° runs the Single Runs API (`single-runs-api.open-meteo.com`, `&run=`) serves from 6 hours to 5 days before each label, at least seven runs for each label. At an hourly label two hours past a grid point the value depends on the next point alone, so it gives each run's value of that point. For each daylight grid label (value at least 50 W/m²), the four interpolation weights were fitted by least squares across the runs (every fit reproduces each run's value to within 1.5 W/m²), then applied to the points as `_previous_day2` selects them.

| Point at L + 6 h taken from | Labels | Mean error, W/m² | Largest error, W/m² |
|---|---|---|---|
| its own run, the latest at least 48 h older | 44 | 0.4 | 1.9 |
| the run behind the label L | 44 | 1.8 | 8.9 |

Values are rounded to whole W/m², so the first row is within rounding. The radiation value at a grid label draws on the point 6 h later, which comes from a run 6 hours newer than the label's own. Only at 00, 06, 12 or 18 UTC is that run newer than the one the row's temperature already uses.

Effect on the bid-time check: on the dataset's 9,697 delivery hours, counting the later point changes the newest run behind 1,616 hours, all with radiation labelled 00, 06, 12 or 18 UTC. It does not change the newest run used for any delivery day, the 00 UTC run of D-1, or the smallest margin before the bid deadline, 2.0 hours. `weather.hour_run` now counts the later point.

## Carrying energy across midnight

Every delivery day starts and ends with the battery empty and is optimised on its own. The check below lets energy carry across midnight and compares the 15-minute uplift with the published one. It also shows the earlier rule of starting and ending each day half full.

All rows use the main setting (20 EUR per MWh discharged), perfect foresight on the Spanish price and the 404 days from 1 October 2025 to 8 November 2026.

- daily empty: the published model.
- daily half full: each day starts and ends at 50% state of charge.
- rolling 2 days: each day is solved together with the next one, with a free state of charge at the end of the second day, and only the first day's schedule is kept; the next day starts where it ended. The first day starts empty.
- whole sample: one linear programme over all 404 days, starting empty, free at the end.

Both carry-over settings know the next day's prices, which a battery bidding day D does not, so they bound what carrying energy could add.

| Duration | Setting | 15-minute, kEUR/MW | Hourly, kEUR/MW | Uplift, EUR/MW/day | Uplift, % | Mean state of charge at midnight, 15-minute |
|---|---|---|---|---|---|---|
| 1 h | daily empty | 42.50 | 40.44 | 5.09 | 5.08 | 0% |
| 1 h | daily half full | 39.62 | 36.63 | 7.40 | 8.17 | 50% |
| 1 h | rolling 2 days | 42.84 | 40.74 | 5.18 | 5.14 | 10% |
| 1 h | whole sample | 42.84 | 40.74 | 5.18 | 5.14 | 10% |
| 2 h | daily empty | 78.90 | 76.04 | 7.06 | 3.75 | 0% |
| 2 h | daily half full | 73.23 | 69.91 | 8.22 | 4.75 | 50% |
| 2 h | rolling 2 days | 79.62 | 76.69 | 7.25 | 3.82 | 11% |
| 2 h | whole sample | 79.62 | 76.69 | 7.25 | 3.82 | 11% |
| 4 h | daily empty | 137.13 | 133.33 | 9.42 | 2.86 | 0% |
| 4 h | daily half full | 131.07 | 127.00 | 10.06 | 3.20 | 50% |
| 4 h | rolling 2 days | 140.33 | 136.40 | 9.71 | 2.88 | 18% |
| 4 h | whole sample | 140.33 | 136.41 | 9.71 | 2.88 | 18% |

The daily-empty rows reproduce `perfect_foresight_summary.csv`. Carrying energy across midnight raises the value at both resolutions by 0.7 to 2.3% and the uplift by 0.09, 0.19 and 0.29 EUR/MW a day for 1, 2 and 4 h; the uplift as a percentage of the hourly value moves by at most 0.07 points. Two days of lookahead already give the whole-sample result. The half-full rule lowers the value at both resolutions and raises the uplift by 0.6 to 2.3 EUR/MW a day, up to 3.1 points for 1 h, because the hourly schedule pays more than the 15-minute one to refill the battery late in the day.
