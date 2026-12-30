# Football Market Value Lab

Can recent match performance improve the forecast of a football player's next published market valuation? On a held-out 2025–26 season, the full model reduced mean absolute error by **11.4%** against carrying forward the last known valuation. Most of that improvement came from learning from valuation history. Match performance added a further **0.7%** improvement over the history-only model.

![Mean absolute error for the three forecasts on the 2025–26 holdout](results/holdout-mae.png)

| Forecast | Mean absolute error | Median absolute error | Improvement vs. last known value |
| --- | ---: | ---: | ---: |
| Last known valuation | €639,148 | €100,000 | — |
| Valuation history | €570,402 | €99,982 | 10.8% |
| Valuation history + match performance | **€566,376** | **€96,936** | **11.4%** |

The test contains **24,759 forecasts** for **16,891 players**, with a median lead of **135 days**. Training used seasons 2014–15 through 2024–25. Read the [executed notebook](main.ipynb) for the methodology, [aggregate metrics](results/holdout-metrics.csv) for the exact figures, and [errors by valuation band](results/value-bands.csv) for the breakdown.

## How the forecast works

Each forecast starts when a valuation is recorded. Its target is the next recorded valuation for that player, provided both are positive and occur in the same July–June season. The baseline repeats the value recorded on the forecast date. Both fitted models predict change in log valuation. The history-only model uses earlier valuations and their timing. The full model adds appearances, minutes, goals, and assists over the preceding 90 and 365 days, ending before the forecast date.

The test measures performance on observed valuation updates in one later season. Some players appear in both training and testing. Transfermarkt valuations are estimates. The results do not measure transfer fees, players with no subsequent update, or performance in future seasons. Match coverage varies by competition.

## Reproduce the benchmark

Use Python 3.11 and a local copy of [Football Data from Transfermarkt by David Caribou](https://www.kaggle.com/datasets/davidcariboo/player-scores). The notebook reads `player_valuations.csv` and `appearances.csv` directly from the ZIP. The source dataset is kept outside this branch. The original university notebook is available in [Git history](https://github.com/thunder121x/FootballPlayerPerformance/blob/842eaa8/main.ipynb).

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
FOOTBALL_DATA_ZIP="$HOME/Downloads/player-scores.zip" jupyter execute --timeout=300 main.ipynb
python -m unittest -v
```

Execution regenerates the aggregate CSVs and chart in `results/`. The reference ZIP SHA-256 is `5971ec002b9d7b3e99358ed28b0518e7f384549db53075efc273cc57f7dacdf1`. It contains 656,301 valuations through June 12, 2026 and 1,894,350 appearances through June 28, 2026. A different dataset release may produce different results.
