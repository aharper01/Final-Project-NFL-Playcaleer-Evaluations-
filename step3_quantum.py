import numpy as np
import pandas as pd
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

# Load featured plays from scrpit 2
df = pd.read_parquet("data/featured_plays.parquet")

BUCKETS = ["run", "short_pass", "deep_pass", "play_action"]
SIMULATOR = AerSimulator()

# Compute empirical reward (EPA) & risk (turnover rate) by state
print("Building situational baseline lookup tables...")

# Discretize Roster Volatility (Rv) into 3 clean tiers: Low (healthy), Med, High (backup QB/injuries)
df["rv_tier"] = pd.cut(
    df["roster_volatility_rv"],
    bins=[-0.01, 0.15, 0.50, 1.01],
    labels=["low_rv", "med_rv", "high_rv"]
).astype(str)

# Compute average Expected Reward (EPA) and Decision Risk (turnover rate) per (situation_bucket, rv_tier, strategy_bucket)
state_stats = (
    df.groupby(["situation_bucket", "rv_tier", "strategy_bucket"])
    .agg(
        mean_epa=("epa", "mean"),
        turnover_rate=("is_turnover", "mean"),
        sample_size=("play_id", "count")
    )
    .reset_index()
)

#  Build 4-qubit QAOA circuit for optimal play selection
def build_qaoa_circuit(gamma, beta, linear_weights, penalty_weight=2.5):
    """
    4 qubits representing [run, short_pass, deep_pass, play_action].
    Minimizes Cost Hamiltonian:
      H_C = sum_i (w_i * x_i) + penalty * (sum_i x_i - 1)^2
    where x_i = (1 - Z_i) / 2 enforces selecting exactly ONE optimal play.
    """
    qc = QuantumCircuit(4)
    qc.h(range(4))  # Initial equal superposition across all 4 play choices

    # Map binary x_i in {0, 1} to Ising Z_i in {+1, -1}
    # (sum x_i - 1)^2 expands to: sum_{i<j} 0.5 * Z_i Z_j + constant
    h = np.zeros(4)
    J = np.zeros((4, 4))

    for i in range(4):
        h[i] = -0.5 * linear_weights[i]

    for i in range(4):
        for j in range(i + 1, 4):
            J[i, j] = 0.5 * penalty_weight

    # Cost unitary exp(-i * gamma * H_C)
    for i in range(4):
        qc.rz(2 * gamma * h[i], i)
    for i in range(4):
        for j in range(i + 1, 4):
            qc.rzz(2 * gamma * J[i, j], i, j)

    # Mixer unitary exp(-i * beta * sum X_i)
    for i in range(4):
        qc.rx(2 * beta, i)

    qc.measure_all()
    return qc

def solve_state_with_qaoa(epa_vec, risk_vec, rv_score, risk_aversion=1.8):
    """
    Finds the optimal play bucket for a given game state using QAOA.
    Higher Roster Volatility (rv_score) amplifies the penalty on turnover-prone plays.
    """
    # Objective to minimize: -Expected_EPA + (risk_aversion * (1 + rv_score) * Turnover_Risk)
    effective_risk_weight = risk_aversion * (1.0 + rv_score)
    linear_weights = -np.array(epa_vec) + effective_risk_weight * np.array(risk_vec)

    def expectation_value(params):
        gamma, beta = params
        qc = build_qaoa_circuit(gamma, beta, linear_weights)
        counts = SIMULATOR.run(qc, shots=512).result().get_counts()

        total_cost = 0.0
        for bitstring, count in counts.items():
            # Qiskit bitstrings are little-endian (rightmost bit is qubit 0)
            bits = [int(b) for b in reversed(bitstring)]
            one_hot_penalty = 2.5 * (sum(bits) - 1) ** 2
            play_cost = sum(w * x for w, x in zip(linear_weights, bits))
            total_cost += (play_cost + one_hot_penalty) * count

        return total_cost / 512.0

    # Classical optimizer tunes QAOA variational angles (gamma, beta)
    res = minimize(expectation_value, x0=[0.5, 0.5], method="COBYLA", options={"maxiter": 40})
    best_qc = build_qaoa_circuit(res.x[0], res.x[1], linear_weights)
    final_counts = SIMULATOR.run(best_qc, shots=1024).result().get_counts()

    # Extract highest-probability valid one-hot bitstring (exactly one '1')
    valid_states = {
        bs: cnt for bs, cnt in final_counts.items() if bs.count("1") == 1
    }
    if valid_states:
        best_bs = max(valid_states, key=valid_states.get)
        chosen_idx = list(reversed(best_bs)).index("1")
    else:
        chosen_idx = int(np.argmin(linear_weights))

    return BUCKETS[chosen_idx]

#  Solve optimal policy across all unique game states
print("Running QAOA quantum optimization across unique situational states...")
rv_map = {"low_rv": 0.0, "med_rv": 0.3, "high_rv": 0.8}
optimal_rows = []

for (sit, rv_t), group in state_stats.groupby(["situation_bucket", "rv_tier"]):
    # Align EPA and turnover risk vectors in fixed BUCKETS order
    epa_vec = []
    risk_vec = []
    for b in BUCKETS:
        row = group[group["strategy_bucket"] == b]
        epa_vec.append(float(row["mean_epa"].iloc[0]) if len(row) > 0 else -0.1)
        risk_vec.append(float(row["turnover_rate"].iloc[0]) if len(row) > 0 else 0.05)

    opt_play = solve_state_with_qaoa(epa_vec, risk_vec, rv_map[rv_t])
    optimal_rows.append({
        "situation_bucket": sit,
        "rv_tier": rv_t,
        "qaoa_optimal_play": opt_play
    })

optimal_policy_df = pd.DataFrame(optimal_rows)
optimal_policy_df.to_csv("data/optimal_policies.csv", index=False)

# Merge optimal recommendations back to plays & score policy agreement
df = df.merge(optimal_policy_df, on=["situation_bucket", "rv_tier"], how="left")
df["policy_agreement"] = (df["strategy_bucket"] == df["qaoa_optimal_play"]).astype(int)

df.to_parquet("data/quantum_scored_plays.parquet", index=False)
print("Done! Saved data/quantum_scored_plays.parquet")
print("\nSample QAOA Policy Table:")
print(optimal_policy_df.head(12))
