"""Poisson model for Premier League match outcomes, benchmarked against bookmaker odds.

Loads five seasons of football-data.co.uk files, removes the margin from Bet365
pre-match odds, fits shrunk and recency-weighted team ratings, tunes on 2024/25
and reports a single out-of-sample score on 2025/26 (log loss).

Usage: place E0_2122.csv ... E0_2526.csv next to this file, then `python pl_model.py`.
"""

import math

import numpy as np
import pandas as pd

# ---------------------------------------------------------------
# 1. Load all seasons (files must be in the same folder as this script)
# ---------------------------------------------------------------
FILES = {
    "2021/22": "E0_2122.csv",
    "2022/23": "E0_2223.csv",
    "2023/24": "E0_2324.csv",
    "2024/25": "E0_2425.csv",
    "2025/26": "E0_2526.csv",
}
NEEDED = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "B365H", "B365D", "B365A"]

frames = []
for season, path in FILES.items():
    part = pd.read_csv(path)
    missing = [c for c in NEEDED if c not in part.columns]
    if missing:
        raise SystemExit(f"{path} is missing columns: {missing}\nColumns found: {part.columns.tolist()}")
    part = part[NEEDED].dropna().copy()
    part["Season"] = season
    frames.append(part)

df = pd.concat(frames, ignore_index=True)
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
df = df.sort_values("Date").reset_index(drop=True)

print(df.groupby("Season").size().to_string())
print("Total matches:", len(df))

# ---------------------------------------------------------------
# 2. Bookmaker probabilities with the margin removed
# ---------------------------------------------------------------
df["pH"] = 1 / df["B365H"]
df["pD"] = 1 / df["B365D"]
df["pA"] = 1 / df["B365A"]
df["total"] = df["pH"] + df["pD"] + df["pA"]
df["fH"] = df["pH"] / df["total"]
df["fD"] = df["pD"] / df["total"]
df["fA"] = df["pA"] / df["total"]
df["book_p"] = df.apply(lambda row: row["f" + row["FTR"]], axis=1)


# ---------------------------------------------------------------
# 3. Ratings: shrinkage (k) and recency weighting (halflife, in days)
# ---------------------------------------------------------------
def fit_ratings(data, k=0, halflife=None):
    """Attack/defence strengths relative to the league average.
    k: pseudo-matches of 'average' evidence added to every rating.
    halflife: days after which a match counts half as much (None = no decay)."""
    if halflife is None:
        w = pd.Series(1.0, index=data.index)
    else:
        age = (data["Date"].max() - data["Date"]).dt.days
        w = 0.5 ** (age / halflife)

    d = data.assign(w=w, wh=w * data["FTHG"], wa=w * data["FTAG"])
    lh = d["wh"].sum() / d["w"].sum()   # weighted league average home goals
    la = d["wa"].sum() / d["w"].sum()   # weighted league average away goals

    def rating(team_col, goal_wcol, league):
        g = d.groupby(team_col)[["w", goal_wcol]].sum()
        ratio = (g[goal_wcol] / g["w"]) / league
        return (g["w"] * ratio + k * 1.0) / (g["w"] + k)

    return {
        "lh": lh,
        "la": la,
        "home_att": rating("HomeTeam", "wh", lh),
        "home_def": rating("HomeTeam", "wa", la),
        "away_att": rating("AwayTeam", "wa", la),
        "away_def": rating("AwayTeam", "wh", lh),
    }


def poisson(k, mu):
    return math.exp(-mu) * mu**k / math.factorial(k)


def predict(home, away, R, max_goals=10):
    """Teams with no history (e.g. newly promoted) get an average rating of 1.0."""
    mu_h = R["home_att"].get(home, 1.0) * R["away_def"].get(away, 1.0) * R["lh"]
    mu_a = R["away_att"].get(away, 1.0) * R["home_def"].get(home, 1.0) * R["la"]
    p_h = p_d = p_a = 0.0
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            p = poisson(i, mu_h) * poisson(j, mu_a)
            if i > j:
                p_h += p
            elif i == j:
                p_d += p
            else:
                p_a += p
    return p_h, p_d, p_a


def model_prob(row, R):
    ph, pdraw, pa = predict(row["HomeTeam"], row["AwayTeam"], R)
    return {"H": ph, "D": pdraw, "A": pa}[row["FTR"]]


def log_loss(probs):
    return -np.log(probs).mean()


def score(train, test, k, halflife):
    R = fit_ratings(train, k=k, halflife=halflife)
    return log_loss(test.apply(lambda row: model_prob(row, R), axis=1))


# ---------------------------------------------------------------
# 4. Split by season: choose settings on VALIDATION, report once on TEST
# ---------------------------------------------------------------
train_val = df[df["Season"].isin(["2021/22", "2022/23", "2023/24"])]
validation = df[df["Season"] == "2024/25"]
train_full = df[df["Season"].isin(["2021/22", "2022/23", "2023/24", "2024/25"])]
test = df[df["Season"] == "2025/26"]

print(f"\nTrain (for tuning): {len(train_val)}  Validation: {len(validation)}")
print(f"Train (final): {len(train_full)}  Test: {len(test)}")

rates = train_val["FTR"].value_counts(normalize=True)
print("\n--- VALIDATION 2024/25 ---")
print("Baseline (league rates):", round(log_loss(validation["FTR"].map(rates)), 4))
print("Bookmaker:              ", round(log_loss(validation["book_p"]), 4))

results = []
for halflife in [None, 365, 730]:
    for k in [0, 5, 10, 20]:
        s = score(train_val, validation, k, halflife)
        results.append((s, k, halflife))
        print(f"halflife = {str(halflife):>4}  k = {k:>2}   validation log loss: {s:.4f}")

best_score, best_k, best_halflife = min(results, key=lambda r: r[0])
print(f"\nBest on validation: k = {best_k}, halflife = {best_halflife} ({best_score:.4f})")

# ---------------------------------------------------------------
# 5. Final test on 2025/26, run once with the chosen settings
# ---------------------------------------------------------------
rates_full = train_full["FTR"].value_counts(normalize=True)
final = score(train_full, test, best_k, best_halflife)
print("\n--- TEST 2025/26 (reported once) ---")
print("Baseline (league rates):", round(log_loss(test["FTR"].map(rates_full)), 4))
print("Bookmaker:              ", round(log_loss(test["book_p"]), 4))
print("Model:                  ", round(final, 4))
