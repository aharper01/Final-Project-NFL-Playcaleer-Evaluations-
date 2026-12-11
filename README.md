# Quantifying Playcalling Efficiency Under Roster Volatility: A Quantum Optimization Framework for NFL Offensive Strategy

## 1. Motivation
In professional football, evaluating the true strategic effectiveness of an offensive playcaller is a persistent challenge for front offices, analysts, and fans. Traditional performance metrics—such as total yards, points per game, or raw Expected Points Added (EPA)—conflate a coach’s strategic decision-making with on-field player execution and roster health. A well-designed play call can fail due to a dropped pass or a missed block, while a poorly conceived call can succeed solely through the individual brilliance of an elite quarterback. Furthermore, injuries to key offensive personnel—particularly starting quarterbacks—dramatically alter an offense's risk profile mid-season. When teams judge coordinators using unadjusted outcome metrics, front offices risk misattributing injury-driven regression or player variance to coaching incompetence, leading to premature coaching turnover and suboptimal strategic hiring.

## 2. Claim
We claim that an offensive playcaller’s true strategic quality can be isolated from player execution and injury luck by formulating play selection as an injury-adjusted, multi-objective optimization problem solved via a Quantum Approximate Optimization Algorithm (QAOA). By pairing a classical statistical baseline with a 4-qubit quantum circuit scaled by a real-time **Roster Volatility ($R_v$)** metric, we can identify the statistically optimal, risk-adjusted play type for any game situation and evaluate human playcallers based on their alignment with optimal decision policies rather than raw box-score outcomes.

## 3. Related Work
Modern football analytics relies heavily on Expected Points Added (EPA) and Win Probability frameworks pioneered by Burke (2009) and expanded through open-source play-by-play repositories such as `nflfastR` (Carl & Baldwin, 2022). While EPA quantifies the value of play outcomes relative to down, distance, and field position, it evaluates execution rather than pre-snap decision optimality. Subsequent work by Yurko et al. (2019) introduced continuous-time Markov models (`nflWAR`) to isolate player value, and Baldwin (2021) developed Pass Rate Over Expected (PROE) models using gradient-boosted trees to measure playcalling tendencies.

In parallel, quantum combinatorial optimization—specifically QAOA introduced by Farhi et al. (2014)—has been applied to financial portfolio optimization (Egger et al., 2020) and resource allocation under uncertainty, where expected returns must be balanced against variance and tail-risk penalties.

**How Our Approach Differs:**
1. **Playcaller Attribution:** Raw NFL datasets record only the head coach and team, omitting mid-season coordinator changes or non-playcalling head coaches. We construct a custom week-level playcaller lookup dataset covering 20 seasons (2006–2025) to attribute every snap to the exact human calling the play.
2. **Injury-Adjusted Risk Scaling ($R_v$):** Unlike static PROE or EPA models, our framework dynamically scales turnover risk penalties based on quarterback availability ($R_v$), capturing how a rational strategist must adapt when a backup quarterback enters the game.
3. **Quantum Combinatorial Framing:** Rather than evaluating single-variable run/pass splits, we map four distinct strategic play buckets onto a 4-qubit QAOA Hamiltonian to solve the competing trade-off between expected point yield and ball-security risk.

## 4. Research Questions
1. **RQ1 (Decision Isolation):** Can a hybrid classical-quantum optimization pipeline separate a coordinator's strategic playcalling quality from player execution variance and quarterback injuries across 20 seasons of NFL data?
2. **RQ2 (Injury Adaptation):** How does accounting for Roster Volatility ($R_v$) distinguish adaptive playcallers who protect the ball with backup quarterbacks from rigid playcallers whose turnover rates spike under roster attrition?
3. **RQ3 (Strategic Archetypes):** When evaluated across Efficiency Yield and Ball Danger indices, do NFL playcallers cluster into distinct, interpretable strategic archetypes that correlate with long-term career longevity and offensive stability?

## 5. Solution Approach

### 5.1 Data Pipeline & Playcaller Attribution
We ingested 20 seasons (2006–2025) of NFL play-by-play data via `nflreadpy` (Carl & Baldwin, 2022). Non-scrimmage plays (punts, kickoffs, field goals, kneels, spikes, and negated penalty plays) were filtered out, leaving pure offensive run and pass snaps. Every offensive snap was standardized into four mutually exclusive strategic buckets:
* `run`: Designed rushing plays and quarterback scrambles.
* `short_pass`: Passing plays with air yards $< 15$ and no play-action fake.
* `deep_pass`: Passing plays with air yards $\ge 15$ and no play-action fake.
* `play_action`: Passing plays utilizing a run-fake action prior to the throw.

Because public play-by-play feeds do not identify the offensive playcaller, we built a custom `master_playcallers.csv` mapping table (`playcaller_id`, display `name`, `posteam`, `season`, `week_start`, `week_end`, `role`, and `head_coach`) and joined it at the `(season, team, week)` level.

### 5.2 Key Assumptions & Justifications
* **Minimum Sample Threshold ($\ge 300$ plays):** To prevent single-game interim coordinators or small-sample anomalies from distorting percentile rankings, career-level archetype evaluations were restricted to playcallers with at least 300 qualifying plays (~4–5 full games of offensive snaps), yielding 163 qualifying playcallers.
* **Primary Starter Baseline for Roster Volatility ($R_v$):** For each team-season, the quarterback with the highest total snap count was designated as the primary starter. Game-level Roster Volatility was defined as $R_v = 1 - \frac{\text{Starter Snaps}}{\text{Total Team Offensive Snaps}}$, bounded in $[0, 1]$. *Justification:* While injuries occur at other positions, quarterback availability exerts the single largest structural effect on passing efficiency, turnover probability, and defensive coverage shells.
* **Missing Air Yards / Play-Action Tags:** In earlier seasons (2006–2008) where `play_action` tracking is sparse, passes without explicit play-action flags were classified strictly by `air_yards` (`short_pass` vs. `deep_pass`), preserving consistent situational sample sizes across all eras.

### 5.3 Classical Baseline & Quantum QAOA Formulation
First, a classical Logistic Regression baseline conditioned on pre-snap state variables (down, yards to go, field position, score differential, and shotgun alignment) quantified playcalling predictability via Log-Loss and Brier Score, while empirical state-action groupings computed baseline situational EPA and turnover rates ($P_{\text{TO}}$).

Next, for each game state $(s, R_v)$, we formulated play selection as a 4-qubit QAOA circuit in Qiskit (IBM Quantum, 2024), where each qubit $i \in \{0, 1, 2, 3\}$ corresponds to one of the four play buckets. The Cost Hamiltonian $H_C$ balances expected point yield against injury-adjusted turnover risk:

$$H_C = \sum_{i=0}^{3} \left[ -\mu_{\text{EPA}}(i, s) + \lambda (1 + R_v) P_{\text{TO}}(i, s) \right] Z_i + \sum_{i < j} J_{ij} Z_i Z_j$$

where $\mu_{\text{EPA}}(i, s)$ is the empirical expected points added for play type $i$ in situation $s$, $P_{\text{TO}}(i, s)$ is the turnover probability, $\lambda$ is the baseline risk-aversion weight, $(1 + R_v)$ dynamically amplifies turnover penalties when a backup quarterback plays, and $J_{ij}$ enforces a single-choice penalty so the circuit converges on a dominant play recommendation. Each real play was graded via binary `policy_agreement` ($1$ if the coach's call matched the QAOA-optimal bucket, $0$ otherwise).

### 5.4 Evaluation Indices
Coaches were evaluated across two percentile-normalized ($0\text{–}100$) composite indices:
* **Efficiency Yield Index (Y-axis):** Weighted blend of QAOA `policy_agreement` ($50\%$), high-leverage 3rd/4th-down and red-zone success rate ($30\%$), and overall EPA/play ($20\%$).
* **Ball Danger Index (X-axis):** Weighted blend of overall turnover rate ($70\%$) and high-volatility deep-pass aggression ($30\%$, penalizing `deep_pass` calls when $R_v > 0$).

## 6. Solution & Results

### 6.1 Four Strategic Playcaller Archetypes
Plotting all 163 qualifying playcallers (2006–2025) across the 50th-percentile median crosshairs reveals four distinct strategic archetypes:
1. **Master Strategists (Top-Left — High Yield, Low Danger):** Coaches who maximize high-leverage efficiency while suppressing turnovers (e.g., Kliff Kingsbury, Matt LaFleur, Andy Reid, Todd Monken, Sean McVay).
2. **Aggressive Gamblers (Top-Right — High Yield, High Danger):** High-output offenses that generate strong EPA but accept elevated ball risk (e.g., Kyle Shanahan, Bruce Arians, Norv Turner, Bill Parcells).
3. **Conservative Callers (Bottom-Left — Low Yield, Low Danger):** Risk-averse playcallers who protect possession at the expense of scoring efficiency (e.g., Darrell Bevell, Brian Schottenheimer, Pat Shurmur).
4. **Sub-Optimal Callers (Bottom-Right — Low Yield, High Danger):** Coaches who suffer high turnover rates without commensurate offensive yield (e.g., Keith Rowen, Mike Martz, Scott Linehan).

### 6.2 Case Study Contrast & Top Veteran Validation
Comparing two playcallers from the same franchise (Arizona Cardinals) illustrates how the framework separates strategic adaptation from raw roster misfortune:
* **Top Veteran Strategist — Kliff Kingsbury (ARI/WAS, 2019–2025, 6,349 plays):** Kingsbury achieved a **97.5** Efficiency Yield percentile and an **18.4** Ball Danger percentile ($+0.036$ EPA/play, $1.76\%$ turnover rate) despite experiencing an average Roster Volatility of $R_v = 20.9\%$. Our multi-lens timeline confirms that when transitioning from Head Coach in Arizona to Offensive Coordinator in Washington (2024–2025), his QAOA policy agreement rose to $13.4\%$ and his EPA surged to $+0.128$ in 2024. Crucially, across 1,953 snaps with backup or injured quarterbacks ($R_v > 0$), Kingsbury maintained disciplined deep-pass rates ($8.9\%$ vs. $10.3\%$ healthy), preventing turnover spikes.
* **Sub-Optimal Contrast — Keith Rowen (ARI, 2006, 388 plays):** Operating under heavy quarterback turnover ($R_v = 59.1\%$), Rowen failed to adjust his risk profile, landing in the **99.4th** percentile for Ball Danger and **24.5th** percentile for Efficiency Yield ($-0.119$ EPA/play, $3.61\%$ turnover rate) before being dismissed after a single season.

These findings directly validate our claim: incorporating $R_v$ into a quantum risk-reward optimizer successfully distinguishes coaches who adapt to roster adversity from those whose schemes collapse under pressure.

## 7. Future Work
While our pipeline isolates playcalling tendencies from quarterback injury shocks, several methodological limitations warrant future investigation:
1. **Non-Quarterback Roster Volatility:** Our current $R_v$ metric tracks quarterback snap share exclusively. Injuries to left tackles, top wide receivers, or play-calling defensive schemes also constrain offensive playbooks; incorporating positional WAR weights (Yurko et al., 2019) would yield a richer multi-position $R_v$ vector.
2. **Defensive Matchup & Game-Script Endogeneity:** Teams trailing late in the fourth quarter are forced into high-variance `deep_pass` regimes regardless of coordinator preference. Filtering out "garbage time" (win probability $< 5\%$ or $> 95\%$) or conditioning the QAOA Hamiltonian on opposing defensive EPA would further isolate pure strategic intent.
3. **Hardware Noise & Larger State Spaces:** Our 4-qubit QAOA circuit was executed on a statevector simulator. Scaling the state space to jointly optimize personnel groupings (e.g., `11` vs. `12` personnel) alongside play type on noisy intermediate-scale quantum (NISQ) hardware would test whether quantum interference provides computational speedups over classical dynamic programming at larger combinatorial dimensions.

## 8. Bibliography
* Baldwin, B. (2021). *NFL Expected Points and Pass Rate Over Expected (PROE) Models*. Open Source Football. https://www.opensourcefootball.com/
* Burke, B. (2009). *Expected Points and Expected Points Added (EPA) Explained*. Advanced Football Analytics.
* Carl, S., & Baldwin, B. (2022). *nflfastR: Functions to Efficiently Access NFL Play by Play Data* (Python port: `nflreadpy`). https://www.nflfastr.com/
* Egger, D. J., Gambella, C., Marecek, J., McFaddin, S., Mevissen, M., Raymond, R., Simonetto, A., Woerner, S., & Yndurain, E. (2020). Quantum computing for finance: State-of-the-art and future prospects. *IEEE Transactions on Quantum Engineering*, 1, 1–24.
* Farhi, E., Goldstone, J., & Gutmann, S. (2014). A Quantum Approximate Optimization Algorithm. *arXiv preprint arXiv:1411.4028*.
* IBM Quantum. (2024). *Qiskit: An Open-Source Framework for Quantum Computing*. https://www.ibm.com/quantum/qiskit
* Yurko, R., Ventura, S., & Horowitz, M. (2019). nflWAR: A reproducible method for offensive player evaluation in football. *Journal of Quantitative Analysis in Sports*, 15(3), 163–183.



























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


## How to use
!pip install nflreadpy polars pandas pyarrow 
step1_data.py
step2_features.py
step3_quantum.py
step4_matrix.py


## References

Baldwin, B., & Ho, T. (2020). *nflfastR: Functions to efficiently access NFL play-by-play data* (R package version 4.0.0). <https://github.com/nflverse/nflfastR>

Carl, R. (2020, December 18). NFL play calling vs. expectation. *Towards Data Science*. <https://towardsdatascience.com/nfl-play-calling-vs-expectation-61074fa77a60/>

Emara, A., Carl, R., & Pelechrinis, K. (2017). Serial correlation and predictability in NFL playcalling. *Journal of Sports Analytics*, 3(4), 221–233.

Farhi, E., Goldstone, J., & Gutmann, S. (2014). A Quantum Approximate Optimization Algorithm. *arXiv preprint arXiv:1411.4028*.

Fernandes, J., Solow, R., & Yurko, M. (2020). Quantifying predictability and entropy in modern NFL offensive schemes. *Journal of Quantitative Analysis in Sports*, 16(2), 115–129.

Solak, A. (2023, November 22). The NFL offensive coordinator scapegoat cycle. *The Ringer*. <https://www.theringer.com/2023/11/22/nfl/offensive-coordinators-matt-canada-ken-dorsey-todd-monken-eric-bieniemy>

Williams, A. (2021). *NFLSimulatoR: Generating simulated NFL plays and drives using Markov Chains* (R package version 0.3.1). <https://CRAN.R-project.org/package=NFLSimulatoR>

Yurko, M., Ventura, S., & Pelechrinis, K. (2019). nflWAR: A reproducible method for offensive player evaluation in football. *Journal of Quantitative Analysis in Sports*, 15(3), 163–184. <https://doi.org/10.1515/jqas-2018-0010>
