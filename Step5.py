import difflib
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

"""
This script lets anyone look up an individual NFL playcaller by name even if the spelling has a small typo or missing 
apostrophe and generates a complete breakdown of their coaching tendencies. Using the scored play-by-play dataset from `quantum_scored_plays.parquet`, 
it first cleans and matches the typed name against the playcaller roster before pulling every offensive snap that coach called.

Once a coach is matched, the script prints two summary tables and draws a three panel chart. The first table and panel track their career season by season, 
showing which team and head coach they worked for alongside how often their play calls matched the model's ideal choice and how efficiently their offense scored. 
The second table and panel split their games into healthy starter weeks versus backup quarterback weeks to reveal whether the coach adapted their deep-passing risk when injuries hit, 
while the third panel compares overall passing aggression against turnover rates across each year.
"""

#  load quantum-scored plays
df = pd.read_parquet("quantum_scored_plays.parquet")

def normalize_text(text):
    """
    Lowercases and strips spaces/punctuation so 'O'connell' and 'oconnell' match cleanly.
    """
    return re.sub(r"[^a-z0-9]", "", str(text).lower())

def resolve_playcaller(query, data):
    """
    Matches a user query to the right playcaller_id using exact, substring, and fuzzy typo matching.
    """
    coaches = data[["playcaller_id", "name"]].dropna().drop_duplicates().copy()
    coaches["norm_name"] = coaches["name"].apply(normalize_text)
    coaches["norm_id"] = coaches["playcaller_id"].apply(normalize_text)

    norm_query = normalize_text(query)
    if not norm_query:
        return None, None

    # Exact or partial substring match
    direct = coaches[
        coaches["norm_name"].str.contains(norm_query, na=False) |
        coaches["norm_id"].str.contains(norm_query, na=False)
    ]
    if len(direct) == 1:
        return direct.iloc[0]["playcaller_id"], direct.iloc[0]["name"]
    elif len(direct) > 1:
        print(f"Multiple matches found: {list(direct['name'])}. Narrowing to closest match...")

    # Fuzzy typo match using Python's built-in difflib
    pool = direct if len(direct) > 1 else coaches
    best_matches = difflib.get_close_matches(norm_query, pool["norm_name"].tolist(), n=1, cutoff=0.6)

    if best_matches:
        matched_row = pool[pool["norm_name"] == best_matches[0]].iloc[0]
        return matched_row["playcaller_id"], matched_row["name"]

    return None, None

def search_coordinator_deep_dive(query_name, data=df):
    """
    Displays multi-lens stats (Injuries, Predictability, Coaching Context) and a 3-panel chart.
    """
    pid, display_name = resolve_playcaller(query_name, data)

    if not pid:
        print(f"No playcaller found matching '{query_name}'. Try checking the spelling or entering a last name.\n")
        return None

    matches = data[data["playcaller_id"] == pid].copy()

    # Check optional columns from Step 2
    has_hc = "head_coach" in matches.columns
    has_role = "role" in matches.columns
    has_proe = "pass_rate_over_expected" in matches.columns
    has_logloss = "pred_log_loss" in matches.columns

    # ---Table 1: year-by-year & coaching context---
    group_cols = ["season", "posteam"]
    if has_hc:
        group_cols.append("head_coach")
    if has_role:
        group_cols.append("role")

    agg_dict = {
        "plays": ("play_id", "count"),
        "weeks": ("week", lambda w: f"W{int(w.min())}-W{int(w.max())}"),
        "avg_epa": ("epa", "mean"),
        "success_rate": ("success", "mean"),
        "quantum_agreement": ("policy_agreement", "mean"),
        "turnover_rate": ("is_turnover", "mean"),
        "avg_rv": ("roster_volatility_rv", "mean"),
        "pass_rate": ("is_pass", "mean"),
    }
    if has_proe:
        agg_dict["proe"] = ("pass_rate_over_expected", "mean")
    if has_logloss:
        agg_dict["predictability_logloss"] = ("pred_log_loss", "mean")

    yearly = (
        matches.groupby(group_cols, dropna=False)
        .agg(**agg_dict)
        .reset_index()
        .sort_values(["season", "plays"], ascending=[True, False])
    )

    # --- table 2: injury resilience (healthy starter vs. backup / high volatility) ---
    matches["roster_state"] = np.where(
        matches["roster_volatility_rv"] == 0,
        "Healthy Starter (Rv = 0)",
        "Backup / Injured (Rv > 0)"
    )
    injury_split = (
        matches.groupby("roster_state")
        .agg(
            plays=("play_id", "count"),
            avg_epa=("epa", "mean"),
            success_rate=("success", "mean"),
            quantum_agreement=("policy_agreement", "mean"),
            turnover_rate=("is_turnover", "mean"),
            pass_rate=("is_pass", "mean"),
            deep_pass_rate=("strategy_bucket", lambda s: (s == "deep_pass").mean())
        )
        .reset_index()
    )

    # Format Tables for Clean Printout
    disp_yearly = yearly.copy()
    pct_cols = ["success_rate", "quantum_agreement", "turnover_rate", "avg_rv", "pass_rate"]
    if has_proe:
        pct_cols.append("proe")
    for c in pct_cols:
        disp_yearly[c] = (disp_yearly[c] * 100).round(1).astype(str) + "%"
    disp_yearly["avg_epa"] = disp_yearly["avg_epa"].round(3)
    if has_logloss:
        disp_yearly["predictability_logloss"] = disp_yearly["predictability_logloss"].round(3)

    disp_inj = injury_split.copy()
    for c in ["success_rate", "quantum_agreement", "turnover_rate", "pass_rate", "deep_pass_rate"]:
        disp_inj[c] = (disp_inj[c] * 100).round(1).astype(str) + "%"
    disp_inj["avg_epa"] = disp_inj["avg_epa"].round(3)

    print(f"  COORDINATOR DEEP DIVE: {display_name} ({pid})")
    print("\n1. YEAR-BY-YEAR & COACHING CONTEXT:")
    print(disp_yearly.to_string(index=False))

    print("\n2. INJURY IMPACT (HEALTHY STARTER VS. INJURED/BACKUP GAMES):")
    print(disp_inj.to_string(index=False))
    print()

    # -- Graph Visualizations --
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    fig.suptitle(f"{display_name} — Multi-Lens Strategy Breakdown", fontsize=14, fontweight="bold", y=1.02)

    # Graph 1: Coaching Timeline (Quantum Agreement & EPA across Teams/Head Coaches)
    ax1 = axes[0]
    labels = []
    for _, r in yearly.iterrows():
        lbl = f"{r['season']}\n{r['posteam']}"
        if has_hc and pd.notna(r.get("head_coach")):
            hc_last = str(r["head_coach"]).split()[-1]
            lbl += f"\n(HC: {hc_last})"
        labels.append(lbl)

    x_idx = np.arange(len(labels))
    ax1.plot(x_idx, yearly["quantum_agreement"] * 100, marker="o", color="#4A1936", linewidth=2.5, label="Quantum Agreement %")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylabel("Quantum Agreement (%)", color="#4A1936", fontweight="bold")
    ax1.set_title("1. Timeline & Coaching Context", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax1_twin = ax1.twinx()
    ax1_twin.bar(x_idx, yearly["avg_epa"], alpha=0.25, color="#F3626A", width=0.5, label="Avg EPA")
    ax1_twin.set_ylabel("Avg EPA / Play", color="#F3626A", fontweight="bold")

    # Graph 2: Injury Resilience (Healthy vs. Backup QB)
    ax2 = axes[1]
    states = injury_split["roster_state"].tolist()
    x_inj = np.arange(len(states))
    width = 0.35

    ax2.bar(x_inj - width/2, injury_split["quantum_agreement"] * 100, width, color="#4A1936", label="Quantum Agreement %")
    ax2.bar(x_inj + width/2, injury_split["deep_pass_rate"] * 100, width, color="#A2A57E", label="Deep Pass Rate %")
    ax2.set_xticks(x_inj)
    ax2.set_xticklabels(["Healthy\n(Rv = 0)", "Injured / Backup\n(Rv > 0)"], fontsize=9)
    ax2.set_ylabel("Percentage (%)", fontweight="bold")
    ax2.set_title("2. Injury Adaptation (Rv)", fontweight="bold")
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)

    #  Graph 3: Predictability vs. Aggression
    ax3 = axes[2]
    if has_proe:
        ax3.plot(x_idx, yearly["proe"] * 100, marker="s", color="#F3626A", linewidth=2, label="Pass Rate Over Expected (%)")
        ax3.axhline(0, color="gray", linestyle=":", linewidth=1)
        ax3.set_ylabel("PROE (%)", color="#F3626A", fontweight="bold")
    else:
        ax3.plot(x_idx, yearly["pass_rate"] * 100, marker="s", color="#F3626A", linewidth=2, label="Pass Rate (%)")
        ax3.set_ylabel("Pass Rate (%)", color="#F3626A", fontweight="bold")

    ax3.set_xticks(x_idx)
    ax3.set_xticklabels([f"{r['season']}\n{r['posteam']}" for _, r in yearly.iterrows()], fontsize=8)
    ax3.set_title("3. Tendency & Ball Security", fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.4)

    ax3_twin = ax3.twinx()
    ax3_twin.plot(x_idx, yearly["turnover_rate"] * 100, marker="^", linestyle="--", color="#2B2D42", linewidth=2, label="Turnover Rate %")
    ax3_twin.set_ylabel("Turnover Rate (%)", color="#2B2D42", fontweight="bold")

    plt.tight_layout()
    plt.show()

    return yearly, injury_split

# Single-prompt lookup (runs once per cell execution—never locks up colab)
user_query = input("Search playcaller (e.g., 'Josh McDaniels', 'kevin oconnell', or 'Shanahan'): ").strip()
if user_query:
    search_coordinator_deep_dive(user_query)




