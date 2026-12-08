# Football Match Outcome Model vs Bookmaker Odds

A Poisson model that estimates home / draw / away probabilities for Premier League matches, tested against Bet365 pre-match odds with the bookmaker margin removed.

The goal is not to "beat the bookmaker". It is to measure honestly how close a simple, transparent model gets to the market, and to understand why it falls short.

> Educational project. This is not betting advice.

## Results (out-of-sample, 2025/26 season, 380 matches)

| Model | Log loss (lower is better) |
|---|---|
| Bookmaker (Bet365 pre-match odds, margin removed) | 1.0185 |
| **This model** (shrinkage k=5, 365-day half-life) | **1.0389** |
| Baseline: always predict league home/draw/away rates | 1.0845 |

- The model closes roughly 70% of the gap between the naive baseline and the bookmaker.
- Settings were chosen on the 2024/25 season only. The 2025/26 season was scored once, after tuning.
- Training data: 2021/22 to 2024/25 (1,520 matches). Total data used: 1,900 matches over five seasons.

### What I learned along the way

| Step | Test log loss |
|---|---|
| Single season, ratings from raw averages (fitted on 70% of the season) | 1.0878 (worse than the baseline) |
| Same data with shrinkage towards the league average | about 1.057 |
| Five seasons, shrinkage and recency weighting, season-based split | 1.0389 |

Fitting and scoring on the same matches gave a log loss of 0.9616, which looked better than the bookmaker. On unseen matches the same model scored 1.0878. That gap is overfitting, and it is the main reason the final version uses a strict season-based split.

## Method

1. **Bookmaker benchmark.** Convert Bet365 home/draw/away odds to probabilities (1 / odds) and divide by their sum to remove the margin (about 5.5% on average).
2. **Team ratings.** For each team, home and away attack and defence strengths are measured relative to the league average goals.
3. **Shrinkage.** Each rating is pulled towards the league average using `k` pseudo-matches of average evidence, because a rating from about 13 to 19 matches is noisy.
4. **Recency weighting.** Matches get exponentially decaying weights with a configurable half-life in days.
5. **Prediction.** Expected goals for each side are `own attack x opponent defence x league average`. Independent Poisson distributions over 0 to 10 goals give the scoreline grid, which is summed into home / draw / away probabilities. Promoted teams with no history get an average rating of 1.0.
6. **Evaluation.** Log loss on the actual result, compared with the bookmaker and a league-rates baseline.

## Run it

```bash
pip install -r requirements.txt
```

Download the Premier League season files from <https://www.football-data.co.uk/englandm.php> and save them next to `pl_model.py` as:

`E0_2122.csv`, `E0_2223.csv`, `E0_2324.csv`, `E0_2425.csv`, `E0_2526.csv`

```bash
python pl_model.py
```

The data files are not included in this repository. Please download them from the source and check its terms of use.

## Limitations

- Ratings are fitted once per run, not updated week by week, while a bookmaker updates continuously.
- Teams are rated from goals only. There is no xG, injury, lineup or schedule information.
- Home and away goals are modelled as independent Poisson variables, which tends to underestimate draws.
- Overround is removed proportionally. Other methods (for example Shin's) may be more accurate.
- One league and one test season. A single season of 380 matches is a noisy test, so small differences should not be over-interpreted.
- The benchmark is Bet365 pre-match odds. Closing odds (`B365CH`, `B365CD`, `B365CA` in the data files) are usually sharper and would be a tougher benchmark.

## Next steps

- Walk-forward evaluation: refit before every matchday using only earlier matches.
- Joint Poisson regression for attack and defence, with Dixon-Coles low-score correction.
- Over/under 2.5 goals market, scored against Bet365 totals odds.
- Calibration plots, and evaluation against closing odds across several seasons.

## Data

Match results and odds: football-data.co.uk.
