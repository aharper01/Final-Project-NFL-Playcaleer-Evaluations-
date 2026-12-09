import nflreadpy as nfl
import polars as pl
import pandas as pd

# Load data 
seasons = list(range(2006, 2027))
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

# Load master playcallers lookup table from repo root
playcallers = pd.read_csv("master_playcallers.csv")

# Merge on season and team, then keep the active week window for each stint
merged = df.merge(
    playcallers,
    left_on=["season", "posteam"],
    right_on=["season", "team"],
    how="left",)
merged = merged[
    (merged["week"] >= merged["week_start"]) &
    (merged["week"] <= merged["week_end"])
].copy()

# Guardrails to catch dropped plays or overlapping week windows
assert len(merged) == len(df), (
    f"Row count changed after merge: expected {len(df)}, got {len(merged)}")
assert merged["playcaller_id"].isna().sum() == 0, (
    f"Unmatched playcaller_id rows: {merged['playcaller_id'].isna().sum()}")

# Optional: drop redundant 'team' column since 'posteam' is already present
merged = merged.drop(columns=["team"])
df = merged

# Save checkpoint file
df.to_parquet("clean_plays.parquet", index=False)
print(f"Done! Saved {len(df):,} plays to clean_plays.parquet")
df[["game_id", "posteam", "down", "ydstogo", "strategy_bucket", "epa", "roster_volatility_rv"]].head(10)
