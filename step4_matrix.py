import numpy as np
import pandas as pd
import plotly.graph_objects as go
"""
### Playcaller Risk vs. Reward Matrix (`step4_matrix.py`)

This script takes the quantum-scored plays from `quantum_scored_plays.parquet`, groups the data by individual playcaller, 
and rolls up their career performance across key efficiency and risk metrics. To keep one-year interim coordinators from 
skewing the rankings, it filters for coaches with at least 300 plays and converts their raw stats into percentile scores 
from `0` to `100` across two main axes: an Efficiency Yield index (combining quantum policy agreement, high-leverage success, 
and EPA) and a Ball Danger index (combining turnover rate and risky deep passes thrown with a backup quarterback).

Using the 50th percentile as the center line, the script sorts every playcaller into four strategic archetypes—Master Strategists,
Aggressive Gamblers, Conservative Callers, and Sub-Optimal Callers—and exports the full rankings to `playcaller_rankings.csv`. 
Finally, it builds an interactive Plotly scatter chart saved as `playcaller_matrix.html` where users can hover over coaches to 
inspect their full stats, toggle archetypes in the legend, and use dropdown menus to filter by NFL era or minimum play count.
"""
# load quantum-scored plays from step 3
df = pd.read_parquet("quantum_scored_plays.parquet")


def assign_era(season):
    if season <= 2009:
        return "2000s (2006-2009)"
    elif season <= 2019:
        return "2010s (2010-2019)"
    else:
        return "2020s (2020-2025)"


df["era"] = df["season"].apply(assign_era)


# Compute Percentile-Normalized (0-100) Quadrant Metrics
def compute_coach_matrix(subset_df, min_plays=300):
    work = subset_df.dropna(subset=["playcaller_id"]).copy()
    work["is_high_leverage"] = ((work["down"].isin([3, 4])) | (work["yardline_100"] <= 20)).astype(int)
    work["high_lev_success"] = np.where(work["is_high_leverage"] == 1, work["success"], np.nan)
    work["risky_deep_rv"] = np.where(
        (work["strategy_bucket"] == "deep_pass") & (work["roster_volatility_rv"] > 0),
        work["roster_volatility_rv"],
        0.0
    )

    agg = (
        work.groupby(["playcaller_id", "name"], dropna=False)
        .agg(
            plays=("play_id", "count"),
            seasons=("season", lambda s: f"{int(s.min())}-{int(s.max())}" if s.min() != s.max() else f"{int(s.min())}"),
            num_seasons=("season", "nunique"),
            teams=("posteam", lambda t: "/".join(sorted(t.unique()))),
            avg_epa=("epa", "mean"),
            quantum_agreement=("policy_agreement", "mean"),
            high_lev_rate=("high_lev_success", "mean"),
            turnover_rate=("is_turnover", "mean"),
            risky_deep_penalty=("risky_deep_rv", "mean"),
            avg_rv=("roster_volatility_rv", "mean")
        )
        .reset_index()
    )

    agg = agg[agg["plays"] >= min_plays].copy()
    if agg.empty:
        return agg

    # Percentile rank (0-100) prevents single outliers from bunching all coaches into one corner and guarantees the exact league median sits squarely at (50, 50).
    def pct_rank_100(series):
        return series.rank(pct=True, method="average") * 100.0

    # Efficiency Yield Index (Y-axis): 50% Quantum Agreement + 30% High-Leverage Success + 20% EPA
    yield_raw = (
        0.50 * pct_rank_100(agg["quantum_agreement"]) +
        0.30 * pct_rank_100(agg["high_lev_rate"].fillna(agg["high_lev_rate"].mean())) +
        0.20 * pct_rank_100(agg["avg_epa"])
    )
    agg["efficiency_yield"] = pct_rank_100(yield_raw)

    # Ball Danger Index (X-axis): 70% Turnover Rate + 30% High-Rv Deep Pass Aggression
    danger_raw = (
        0.70 * pct_rank_100(agg["turnover_rate"]) +
        0.30 * pct_rank_100(agg["risky_deep_penalty"])
    )
    agg["ball_danger"] = pct_rank_100(danger_raw)

    # Assign 4 Strategic Archetypes cleanly at the 50/50 median crosshairs
    def get_archetype(row):
        if row["efficiency_yield"] >= 50.0 and row["ball_danger"] < 50.0:
            return "Master Strategists"
        elif row["efficiency_yield"] >= 50.0 and row["ball_danger"] >= 50.0:
            return "Aggressive Gamblers"
        elif row["efficiency_yield"] < 50.0 and row["ball_danger"] < 50.0:
            return "Conservative Callers"
        else:
            return "Sub-Optimal Callers"

    agg["archetype"] = agg.apply(get_archetype, axis=1)
    return agg


# Pre-compute datasets for each era & save all-time rankings csv
eras = ["All Eras (2006-2025)", "2000s (2006-2009)", "2010s (2010-2019)", "2020s (2020-2025)"]
era_tables = {}

for era_label in eras:
    sub = df if era_label == "All Eras (2006-2025)" else df[df["era"] == era_label]
    era_tables[era_label] = compute_coach_matrix(sub, min_plays=300)

all_time_df = era_tables["All Eras (2006-2025)"].sort_values("efficiency_yield", ascending=False)
all_time_df.to_csv("playcaller_rankings.csv", index=False)
print(f"Saved {len(all_time_df)} ranked playcallers to playcaller_rankings.csv")


# build interactive plotly matrix
archetype_colors = {
    "Master Strategists": "#2E7D32",   # Deep Green
    "Aggressive Gamblers": "#D97706",  # Amber / Gold
    "Conservative Callers": "#2563EB", # Royal Blue
    "Sub-Optimal Callers": "#DC2626"   # Crimson Red
}
archetype_order = [
    "Master Strategists",
    "Aggressive Gamblers",
    "Conservative Callers",
    "Sub-Optimal Callers"
]

play_thresholds = [
    ("300+ Plays (All Qualifying)", 300),
    ("1,000+ Plays (~2+ Seasons)", 1000),
    ("2,500+ Plays (~4+ Seasons)", 2500),
    ("5,000+ Plays (Veterans Only)", 5000),
]

fig = go.Figure()
trace_meta = []

for e_idx, era_label in enumerate(eras):
    era_df = era_tables[era_label]
    for t_idx, (thresh_label, min_p) in enumerate(play_thresholds):
        filtered = era_df[era_df["plays"] >= min_p]
        is_default = (e_idx == 0 and t_idx == 0)

        for arch in archetype_order:
            sub_arch = filtered[filtered["archetype"] == arch]
            hover_text = [
                f"<b>{r['name']}</b> ({r['teams']})<br>"
                f"Seasons: {r['seasons']} ({r['num_seasons']} yr{'s' if r['num_seasons'] > 1 else ''})<br>"
                f"Total Plays: {r['plays']:,}<br>"
                f"────────────────────<br>"
                f"Efficiency Yield: <b>{r['efficiency_yield']:.1f}</b> / 100<br>"
                f"Ball Danger: <b>{r['ball_danger']:.1f}</b> / 100<br>"
                f"Quantum Agreement: <b>{r['quantum_agreement']*100:.1f}%</b><br>"
                f"Avg EPA / Play: <b>{r['avg_epa']:.3f}</b><br>"
                f"Turnover Rate: <b>{r['turnover_rate']*100:.2f}%</b><br>"
                f"Avg Roster Volatility (Rv): <b>{r['avg_rv']*100:.1f}%</b>"
                for _, r in sub_arch.iterrows()
            ]

            fig.add_trace(
                go.Scatter(
                    x=sub_arch["ball_danger"],
                    y=sub_arch["efficiency_yield"],
                    mode="markers+text",
                    name=arch,
                    legendgroup=arch,
                    visible=is_default,
                    text=sub_arch["name"].apply(lambda n: str(n).split()[-1]),
                    textposition="top center",
                    textfont=dict(size=9, color="#333333"),
                    marker=dict(
                        size=np.clip(np.sqrt(sub_arch["plays"]) / 4.2, 8, 26),
                        color=archetype_colors[arch],
                        opacity=0.85,
                        line=dict(width=1.2, color="white")
                    ),
                    hovertemplate="%{customdata}<extra></extra>",
                    customdata=hover_text
                )
            )
            trace_meta.append((e_idx, t_idx))

# Era Dropdown Buttons
era_buttons = []
for e_idx, era_label in enumerate(eras):
    vis = [(m[0] == e_idx and m[1] == 0) for m in trace_meta]
    era_buttons.append(
        dict(
            label=era_label,
            method="update",
            args=[
                {"visible": vis},
                {"title.text": f"NFL Playcaller Risk vs. Reward Matrix — {era_label}<br><sup>Bubble size = total plays | Click legend items to show/hide archetypes</sup>"}
            ]
        )
    )

# Minimum Play Count Filter Buttons
play_buttons = []
for t_idx, (thresh_label, _) in enumerate(play_thresholds):
    vis = [(m[0] == 0 and m[1] == t_idx) for m in trace_meta]
    play_buttons.append(
        dict(
            label=thresh_label,
            method="update",
            args=[
                {"visible": vis},
                {"title.text": f"NFL Playcaller Risk vs. Reward Matrix — {thresh_label}<br><sup>Bubble size = total plays | Click legend items to show/hide archetypes</sup>"}
            ]
        )
    )

# Quadrant Median Crosshairs at exact 50/50 center
fig.add_hline(y=50, line_dash="dash", line_color="gray", opacity=0.6)
fig.add_vline(x=50, line_dash="dash", line_color="gray", opacity=0.6)

quadrant_labels = [
    dict(x=3, y=98, text="<b>MASTER STRATEGISTS</b><br>(High Yield, Low Danger)", showarrow=False, xanchor="left", font=dict(color="#2E7D32", size=11)),
    dict(x=97, y=98, text="<b>AGGRESSIVE GAMBLERS</b><br>(High Yield, High Danger)", showarrow=False, xanchor="right", font=dict(color="#D97706", size=11)),
    dict(x=3, y=2, text="<b>CONSERVATIVE CALLERS</b><br>(Low Yield, Low Danger)", showarrow=False, xanchor="left", font=dict(color="#2563EB", size=11)),
    dict(x=97, y=2, text="<b>SUB-OPTIMAL CALLERS</b><br>(Low Yield, High Danger)", showarrow=False, xanchor="right", font=dict(color="#DC2626", size=11)),
]

fig.update_layout(
    title=dict(
        text="NFL Playcaller Risk vs. Reward Matrix — All Eras (2006-2025)<br><sup>Bubble size = total plays | Click legend items to show/hide archetypes</sup>",
        x=0.5,
        y=0.96,
        xanchor="center",
        yanchor="top"
    ),
    margin=dict(t=145, b=65, l=70, r=40),
    xaxis=dict(title="Ball Danger Percentile (Turnover Rate + High-Rv Deep Pass Risk) →", range=[-5, 105], gridcolor="#EEEEEE"),
    yaxis=dict(title="Efficiency Yield Percentile (Quantum Agreement + Leverage + EPA) →", range=[-5, 105], gridcolor="#EEEEEE"),
    plot_bgcolor="white",
    width=1080,
    height=740,
    annotations=quadrant_labels,
    legend=dict(
        title="<b>Archetype (Click to Toggle)</b>",
        orientation="v",
        yanchor="top",
        y=0.95,
        xanchor="left",
        x=1.02,
        bgcolor="rgba(255,255,255,0.9)",
        bordercolor="#DDDDDD",
        borderwidth=1
    ),
    updatemenus=[
        dict(
            type="dropdown",
            direction="down",
            x=0.0,
            y=1.10,
            xanchor="left",
            yanchor="top",
            showactive=True,
            buttons=era_buttons,
            bgcolor="#F8F9FA",
            bordercolor="#CCCCCC"
        ),
        dict(
            type="dropdown",
            direction="down",
            x=0.25,
            y=1.10,
            xanchor="left",
            yanchor="top",
            showactive=True,
            buttons=play_buttons,
            bgcolor="#F8F9FA",
            bordercolor="#CCCCCC"
        )
    ]
)

fig.write_html("playcaller_matrix.html")
print("Saved interactive chart to playcaller_matrix.html")

fig.show()
