import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, brier_score_loss

"""
### Playcaller Attribution & Feature Engineering (`step2_features.py`)

This script links every offensive snap from `clean_plays.parquet` to the exact coach calling the play using
`master_playcallers.csv`. It expands each coordinator's active week range into individual game weeks, verifies
there are no overlapping assignments or duplicate plays during the join, 
and flags any team-weeks that have not been mapped yet.

Once the plays are attributed to a playcaller, the script engineers core situational features 
including play success, pass rate over expected, red-zone indicators, 
explosive plays, and down-and-distance buckets. It also trains a baseline logistic regression 
model on game-state context to score how predictable each offense's 
run-pass tendencies are, merges season-level quarterback efficiency baselines onto every snap,
and saves the enriched dataset as `featured_plays.parquet`.
"""
# Load data
off_pbp = pd.read_parquet("clean_plays.parquet")
playcallers_raw = pd.read_csv("master_playcallers.csv")

# Rename 'team' - 'posteam' to match nflreadpy   (this is using my master_playcallers.csv)
if "team" in playcallers_raw.columns:
    playcallers_raw = playcallers_raw.rename(columns={"team": "posteam"})

# Bug-free merge 
def expand_playcaller_weeks(df):
    rows = []
    for _, r in df.iterrows():
        for w in range(int(r["week_start"]), int(r["week_end"]) + 1):
            row_dict = r.to_dict()
            row_dict["week"] = w
            rows.append(row_dict)
    return pd.DataFrame(rows)

playcallers_expanded = expand_playcaller_weeks(playcallers_raw)

# Check for accidental overlapping weeks in the CSV itself
dupes = playcallers_expanded.duplicated(subset=["season", "posteam", "week"])
assert not dupes.any(), f"Overlapping weeks found in CSV:\n{playcallers_expanded[dupes]}"

# Left merge on exact keys (keeps all plays visible even if CSV is still partial!)
merged = off_pbp.merge(
    playcallers_expanded.drop(columns=["week_start", "week_end"]),
    on=["season", "posteam", "week"],
    how="left"
)

# Bug Fix #1: Safely inspect unmatched rows without silently dropping them
unmatched = merged[merged["playcaller_id"].isna()][["season", "posteam", "week"]].drop_duplicates()
if len(unmatched) > 0:
    print(f"Warning: {len(unmatched)} team-weeks not yet in master_playcallers.csv (expected while CSV is partial).")
else:
    print("All team-weeks matched 100%!")

# Bug Fix #2: Safe duplicate check that works on both partial and complete CSVs
assert not merged.duplicated(subset=["game_id", "play_id"]).any(), "Duplicate plays created during merge!"

#play-level feature engineering
print("Engineering play-level features...")
merged["is_pass"] = (merged["play_type"] == "pass").astype(int)
merged["success"] = (merged["epa"] > 0).astype(int)
merged["pass_rate_over_expected"] = merged["is_pass"] - merged["xpass"]
merged["is_redzone"] = (merged["yardline_100"] <= 20).astype(int)
merged["is_explosive"] = (
    ((merged["play_type"] == "run") & (merged.get("yards_gained", 0) >= 10)) |
    ((merged["play_type"] == "pass") & (merged.get("yards_gained", 0) >= 20))
).astype(int)

# Situational down/distance buckets
def get_situation_bucket(row):
    d = int(row["down"])
    ytg = row["ydstogo"]
    if d == 1:
        return "1st_down"
    elif d == 2:
        return "2nd_short" if ytg <= 4 else ("2nd_med" if ytg <= 7 else "2nd_long")
    elif d == 3:
        return "3rd_short" if ytg <= 3 else ("3rd_med" if ytg <= 7 else "3rd_long")
    else:
        return "4th_down"

merged["situation_bucket"] = merged.apply(get_situation_bucket, axis=1)

# Predictability Model prototype (Run/Pass Log-Loss & Brier Score)
print("Training baseline run/pass predictability model...")
feature_cols = [c for c in ["down", "ydstogo", "yardline_100", "score_differential", "game_seconds_remaining", "shotgun", "no_huddle"] if c in merged.columns]
model_df = merged.dropna(subset=feature_cols + ["is_pass"]).copy()

# Train on earlier seasons, test out-of-sample on the latest season in your data
max_season = model_df["season"].max()
train = model_df[model_df["season"] < max_season]
test = model_df[model_df["season"] == max_season]

if len(train) > 0 and len(test) > 0:
    clf = LogisticRegression(max_iter=500)
    clf.fit(train[feature_cols], train["is_pass"])
    test["pred_pass_prob"] = clf.predict_proba(test[feature_cols])[:, 1]

    # Compute predictability score per (season, posteam)
    pred_scores = (
        test.groupby(["season", "posteam"])
        .apply(lambda g: pd.Series({
            "pred_log_loss": log_loss(g["is_pass"], g["pred_pass_prob"], labels=[0, 1]),
            "pred_brier": brier_score_loss(g["is_pass"], g["pred_pass_prob"])
        }), include_groups=False)
        .reset_index()
    )
    merged = merged.merge(pred_scores, on=["season", "posteam"], how="left")

# QB & Roster Baseline
qb_stats = (
    merged[merged["passer_player_id"].notna()]
    .groupby(["season", "posteam", "passer_player_id"])
    .agg(
        qb_epa_per_play=("epa", "mean"),
        qb_cpoe=("cpoe", "mean") if "cpoe" in merged.columns else ("epa", "count"),
        qb_dropbacks=("play_id", "count")
    )
    .reset_index()
)
merged = merged.merge(qb_stats, on=["season", "posteam", "passer_player_id"], how="left")

# Save checkpoint ready for Qiskit optimization & quadrant plotting
merged.to_parquet("featured_plays.parquet", index=False)
print("featured_plays.parquet successfully!")
