# Final-Project-NFL-Playcaleer-Evaluations-

# Quantum-Optimized NFL Playcaller Evaluation (2006–2026)

A hybrid classical–quantum analytics pipeline that evaluates 20 years of NFL offensive playcalling decisions by separating coaching strategy from player execution and roster injuries.

![Playcaller Risk vs. Reward Matrix](playcaller_matrix.png)
*(Graph will be added once the full 20-year dataset finishes running.)*

---

## What This Project Does
Traditional football stats (like points scored or raw Expected Points Added) mix together a coach's playcalling decisions with player talent and injury luck. This project isolates **decision quality** from **execution** in four steps:

1. **Roster Volatility Score ($R_v$):** Measures missing starting quarterback and key roster availability per game so coordinators aren't penalized when playing with backups.
2. **Classical Baselines:** Trains a logistic regression predictability model and calculates average Expected Points Added (EPA) and turnover rates across game situations (down, distance, field position).
3. **Quantum Policy Optimization (Qiskit QAOA):** Models play selection (`Run`, `Short Pass`, `Deep Pass`, `Play-Action`) as a 4-qubit optimization problem, dynamically increasing the penalty on risky plays when Roster Volatility ($R_v$) is high.
4. **Risk vs. Reward Quadrant Matrix:** Ranks playcallers along **Efficiency Yield** (how often their calls match the quantum-optimal policy + high-leverage conversion rate) vs. **Ball Danger** (turnover rate + unadjusted injury risk), grouping them into four strategic archetypes.

---

## Repository Structure

```text
├── step1_data.py           # Pulls 2006–2026 nflverse play-by-play data & computes Roster Volatility (Rv)
├── step2_features.py       # Merges playcaller attribution CSV, engineers features & predictability baselines
├── step3_quantum.py        # Runs 4-qubit QAOA state-vector optimization via Qiskit Aer
├── step4_matrix.py         # Aggregates coordinator scores & plots the 4-quadrant matrix
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
