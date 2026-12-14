# First you need to download these 
pip install nflreadpy polars pandas pyarrow
pip install -q qiskit qiskit-aer
pip install -q adjustText
sed -i '' '/pip install/d' step1_data.py && python step1_data.py
"""
Data Preparation & Feature Engineering (`step1_data.py`)

This script downloads 20 years of NFL play-by-play data (2006–2025) using `nflreadpy`, strips out special teams and incomplete records,
and keeps only valid offensive runs and passes along with the core game-state columns needed for modeling. 
To keep the optimization clean and consistent, it simplifies every offensive snap into four strategic buckets
(`run`, `play_action`, `deep_pass`, and `short_pass`) and adds a simple `is_turnover` flag whenever a play ends in an interception or lost fumble.

Next, the script measures quarterback injury impact through a Roster Volatility ($R_v$) score. For every team and season, 
it identifies the primary starting quarterback based on total pass attempts and calculates what share of passes in each individual game
were thrown by a backup instead of the main starter, producing a score from `0` (healthy starter played the entire game) up toward `1` .
Finally, the cleaned dataset is exported as `clean_plays.parquet` for the downstream modeling scripts.
"""
import nflreadpy as nfl
import polars as pl
import pandas as pd

# Load data 
seasons = list(range(2006, 2026))
print(f"Downloading play-by-play data for {len(seasons)} seasons...")
pbp = nfl.load_pbp(seasons)

# Filter to standard offensive plays (passes and rushes) with valid down and EPA
offense_pbp = pbp.filter(
    (pl.col("play_type").is_in(["pass", "run"])) &
    (pl.col("down").is_not_null()) &
    (pl.col("epa").is_not_null())
)

# Select only the columns needed for your models (saves memory)
cols = [
    "play_id", "game_id", "season", "week", "posteam", "defteam",
    "down", "ydstogo", "yardline_100", "score_differential",
    "game_seconds_remaining", "play_type", "pass_length", "play_action",
    "epa", "wpa", "xpass", "interception", "fumble_lost",
    "passer_player_id", "passer_player_name", "rusher_player_id"
]
# Keep only columns that exist in the dataset
available_cols = [c for c in cols if c in offense_pbp.columns]
df = offense_pbp.select(available_cols).to_pandas()

# Categorize into 4 strategic play buckets for the Quantum Optimizer
def categorize_play(row):
    if row["play_type"] == "run":
        return "run"
    elif row.get("play_action", 0) == 1:
        return "play_action"
    elif row.get("pass_length") == "deep":
        return "deep_pass"
    else:
        return "short_pass"

df["strategy_bucket"] = df.apply(categorize_play, axis=1)

# Flag turnover / ball-danger events
df["is_turnover"] = ((df["interception"] == 1) | (df["fumble_lost"] == 1)).astype(int)

# Calculate Roster Volatility (Rv) based on primary starting QB availability
print("Calculating Roster Volatility (Rv)...")
qb_counts = (
    df[df["passer_player_id"].notna()]
    .groupby(["season", "posteam", "passer_player_id"])
    .size()
    .reset_index(name="dropbacks")
)
primary_qbs = (
    qb_counts.sort_values("dropbacks", ascending=False)
    .drop_duplicates(subset=["season", "posteam"])
    .rename(columns={"passer_player_id": "primary_qb_id"})
    [["season", "posteam", "primary_qb_id"]]
)

df = df.merge(primary_qbs, on=["season", "posteam"], how="left")

game_qb_share = (
    df[df["passer_player_id"].notna()]
    .assign(is_starter=lambda x: (x["passer_player_id"] == x["primary_qb_id"]).astype(int))
    .groupby(["game_id", "posteam"])["is_starter"]
    .mean()
    .reset_index(name="starter_qb_share")
)

df = df.merge(game_qb_share, on=["game_id", "posteam"], how="left")
df["starter_qb_share"] = df["starter_qb_share"].fillna(1.0)
df["roster_volatility_rv"] = 1.0 - df["starter_qb_share"]

# Save checkpoint file
df.to_parquet("clean_plays.parquet", index=False)
print(f"Done! Saved {len(df):,} plays to clean_plays.parquet")
print(df[["game_id", "posteam", "down", "ydstogo", "strategy_bucket", "epa", "roster_volatility_rv"]].head(10))
