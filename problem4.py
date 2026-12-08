import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from adjustText import adjust_text

# Load quantum-scored plays from script 3
df = pd.read_parquet("data/quantum_scored_plays.parquet")
os.makedirs("output", exist_ok=True)

# Filter out rows where playcaller name hasn't been mapped yet
df_mapped = df[df["name"].notna()].copy()

# Compute play-level yield & danger components
# High-leverage situations: 3rd/4th downs or red zone plays
df_mapped["is_high_leverage"] = (
    (df_mapped["down"].isin([3, 4])) | (df_mapped["is_redzone"] == 1)
).astype(int)

# Ball Danger: Turnovers + calling risky deep passes when roster volatility (Rv) is high
df_mapped["risky_call_penalty"] = np.where(
    (df_mapped["strategy_bucket"] == "deep_pass") & (df_mapped["roster_volatility_rv"] > 0.25),
    0.15,
    0.0
)
df_mapped["play_danger_score"] = df_mapped["is_turnover"] + df_mapped["risky_call_penalty"]

# Aggregate by playcaller
print("Aggregating playcaller metrics...")
summary = (
    df_mapped.groupby(["playcaller_id", "name"])
    .agg(
        total_plays=("play_id", "count"),
        seasons_active=("season", "nunique"),
        policy_agreement=("policy_agreement", "mean"),      # % agreement with Qiskit QAOA optimal play
        mean_epa=("epa", "mean"),
        high_lev_success=("success", lambda s: s[df_mapped.loc[s.index, "is_high_leverage"] == 1].mean()),
        ball_danger_raw=("play_danger_score", "mean"),
        avg_rv=("roster_volatility_rv", "mean")
    )
    .reset_index()
)

# Require a minimum sample size (e.g., 300 plays) so 1-game interim coaches don't skew the chart
summary = summary[summary["total_plays"] >= 300].copy()

# Normalize axes into clean 0-100 index scores for readability
def min_max_scale(series):
    if series.max() == series.min():
        return pd.Series(50.0, index=series.index)
    return 100.0 * (series - series.min()) / (series.max() - series.min())

# Y-Axis: Efficiency Yield Index (combines QAOA policy alignment + high-leverage conversion + EPA)
raw_yield = (
    0.50 * summary["policy_agreement"] +
    0.30 * summary["high_lev_success"].fillna(summary["high_lev_success"].mean()) +
    0.20 * summary["mean_epa"]
)
summary["efficiency_yield_index"] = min_max_scale(raw_yield)

# X-Axis: Ball Danger Index (turnover rate + unadjusted risk under roster volatility)
summary["ball_danger_index"] = min_max_scale(summary["ball_danger_raw"])

# Assign quadrants
y_mid = summary["efficiency_yield_index"].median()
x_mid = summary["ball_danger_index"].median()

def classify_quadrant(row):
    if row["efficiency_yield_index"] >= y_mid and row["ball_danger_index"] < x_mid:
        return "Master Strategists"
    elif row["efficiency_yield_index"] >= y_mid and row["ball_danger_index"] >= x_mid:
        return "Aggressive Gamblers"
    elif row["efficiency_yield_index"] < y_mid and row["ball_danger_index"] < x_mid:
        return "Conservative Callers"
    else:
        return "Sub-Optimal Callers"

summary["quadrant"] = summary.apply(classify_quadrant, axis=1)
summary.to_csv("output/playcaller_rankings.csv", index=False)

#  Plot 4-quadrant matrix
print("Generating Risk vs. Reward quadrant matrix...")
plt.figure(figsize=(13, 9), dpi=300)
sns.set_style("whitegrid")

palette = {
    "Master Strategists": "#1b9e77",   # Green (High Yield, Low Danger)
    "Aggressive Gamblers": "#d95f02",  # Orange (High Yield, High Danger)
    "Conservative Callers": "#7570b3", # Purple (Low Yield, Low Danger)
    "Sub-Optimal Callers": "#e7298a"   # Red/Pink (Low Yield, High Danger)
}

ax = sns.scatterplot(
    data=summary,
    x="ball_danger_index",
    y="efficiency_yield_index",
    hue="quadrant",
    palette=palette,
    size="total_plays",
    sizes=(60, 350),
    alpha=0.85,
    edgecolor="black",
    linewidth=0.7
)

# Quadrant divider lines (League Medians)
plt.axhline(y_mid, color="#333333", linestyle="--", linewidth=1.2, alpha=0.7)
plt.axvline(x_mid, color="#333333", linestyle="--", linewidth=1.2, alpha=0.7)

# Corner Quadrant Watermark Labels
pad = 3
plt.text(summary["ball_danger_index"].min() + pad, summary["efficiency_yield_index"].max() - pad,
         "MASTER STRATEGISTS\n(High Yield, Low Danger)", fontsize=10, fontweight="bold", color="#1b9e77", alpha=0.8)
plt.text(summary["ball_danger_index"].max() - pad, summary["efficiency_yield_index"].max() - pad,
         "AGGRESSIVE GAMBLERS\n(High Yield, High Danger)", fontsize=10, fontweight="bold", color="#d95f02", ha="right", alpha=0.8)
plt.text(summary["ball_danger_index"].min() + pad, summary["efficiency_yield_index"].min() + pad,
         "CONSERVATIVE CALLERS\n(Low Yield, Low Danger)", fontsize=10, fontweight="bold", color="#7570b3", alpha=0.8)
plt.text(summary["ball_danger_index"].max() - pad, summary["efficiency_yield_index"].min() + pad,
         "SUB-OPTIMAL CALLERS\n(Low Yield, High Danger)", fontsize=10, fontweight="bold", color="#e7298a", ha="right", alpha=0.8)

# Auto-adjust coach names so labels don't collide
texts = [
    plt.text(row["ball_danger_index"], row["efficiency_yield_index"], row["name"], fontsize=8.5, fontweight="medium")
    for _, row in summary.iterrows()
]
adjust_text(texts, arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))

plt.title("NFL Playcaller Evaluation Matrix (2006–2026): Quantum Policy Yield vs. Ball Danger", fontsize=14, fontweight="bold", pad=15)
plt.xlabel("Ball Danger Index (Turnover Rate & Unadjusted Roster Risk) →", fontsize=11, fontweight="bold")
plt.ylabel("Efficiency Yield Index (QAOA Policy Agreement & Leverage Conversion) →", fontsize=11, fontweight="bold")
plt.legend(title="Playcaller Archetype & Sample Size", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)

plt.tight_layout()
plt.savefig("output/playcaller_matrix.png", dpi=300)
print("Saved high-res graph to output/playcaller_matrix.png and rankings to output/playcaller_rankings.csv!")


