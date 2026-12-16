# Quantifying Playcalling Efficiency Under Roster Volatility: A Quantum Optimization Framework for NFL Offensive Strategy

## 1. Motivation
In professional football, figuring out how good a playcaller actually is can be surprisingly tough. Standard stats like total yards, points per game, or raw expected points mix together a coach’s decision-making with how well the players execute and whether the roster stays healthy. A great play call can fail because a receiver drops the ball or a lineman misses a block, while a terrible call can still work if a star quarterback makes an incredible play on their own. On top of that, injuries to key players especially the starting quarterback completely change what an offense can safely do mid-season. When teams judge coaches using raw scoreboard numbers alone, I believe they often blame injury luck or player mistakes on bad coaching, leading to hasty firings and poor hiring decisions.

## 2. Claim
I argue that a coach’s true playcalling skill can be separated from player mistakes and injury luck by treating every play call as a risk-versus-reward decision. By combining standard football statistics with a quantum optimization model that adjusts for quarterback injuries, we can calculate the smartest, safest play choice for any situation on the field and grade human coaches on how often they make the right strategic call not just whether the play happened to work.

## 3. Related Work
Modern football analytics relies heavily on Expected Points Added (EPA) and Win Probability frameworks pioneered by Burke (2009) and expanded through open-source play-by-play repositories such as `nflfastR` (Carl & Baldwin, 2022). While EPA quantifies the value of play outcomes relative to down, distance, and field position, it evaluates execution rather than pre-snap decision optimality. Subsequent work by Yurko et al. (2019) introduced continuous-time Markov models (`nflWAR`) to isolate player value, and Baldwin (2021) developed Pass Rate Over Expected (PROE) models using gradient-boosted trees to measure playcalling tendencies.

In parallel, quantum combinatorial optimization specifically QAOA introduced by Farhi et al. (2014)—has been applied to financial portfolio optimization (Egger et al., 2020) and resource allocation under uncertainty, where expected returns must be balanced against variance and tail-risk penalties.

**How Approach Differs:**
1. **Playcaller Attribution:** Raw NFL datasets record only the head coach and team, omitting midseason coordinator changes or non-playcalling head coaches. We construct a custom week level playcaller lookup dataset covering 20 seasons (2006–2025) to attribute every snap to the exact human calling the play.
2. **Injury-Adjusted Risk Scaling ($R_v$):** Unlike static PROE or EPA models, our framework dynamically scales turnover risk penalties based on quarterback availability ($R_v$), capturing how a rational strategist must adapt when a backup quarterback enters the game.
3. **Quantum Combinatorial Framing:** Rather than evaluating single-variable run/pass splits, we map four distinct strategic play buckets onto a 4-qubit QAOA Hamiltonian to solve the competing trade-off between expected point yield and ball-security risk.

## 4. Research Questions
1. **RQ1 (Decision Isolation):** Can a hybrid classical quantum optimization pipeline separate a coordinator's strategic playcalling quality from player execution variance and quarterback injuries across 20 seasons of NFL data?
2. **RQ2 (Injury Adaptation):** How does accounting for Roster Volatility ($R_v$) distinguish adaptive playcallers who protect the ball with backup quarterbacks from rigid playcallers whose turnover rates spike under roster attrition?
3. **RQ3 (Strategic Archetypes):** When evaluated across Efficiency Yield and Ball Danger indices, do NFL playcallers cluster into distinct, interpretable strategic archetypes that correlate with long term career longevity and offensive stability?

## 5. Solution Approach

### 5.1 Data Pipeline & Playcaller Attribution
We ingested 20 seasons (2006–2025) of NFL play-by-play data via `nflreadpy` (Carl & Baldwin, 2022). Non-scrimmage plays (punts, kickoffs, field goals, kneels, spikes, and negated penalty plays) were filtered out, leaving pure offensive run and pass snaps. Every offensive snap was standardized into four mutually exclusive strategic buckets:
* `run`: Designed rushing plays and quarterback scrambles.
* `short_pass`: Passing plays with air yards $< 15$ and no play-action fake.
* `deep_pass`: Passing plays with air yards $\ge 15$ and no play-action fake.
* `play_action`: Passing plays utilizing a run-fake action prior to the throw.

Because public play-by-play feeds do not identify the offensive playcaller, we built a custom `master_playcallers.csv` mapping table (`playcaller_id`, display `name`, `posteam`, `season`, `week_start`, `week_end`, `role`, and `head_coach`) and joined it at the `(season, team, week)` level.

### 5.2 Key Assumptions & Data Decisions
To keep messy real world football data from skewing my rankings, I built three practical safeguards into the pipeline. First, I limited career evaluations to playcallers with at least 300 plays roughly four to five full games leaving 163 qualifying coaches so a single game interim fill in could not distort the percentile rankings. Second, I defined each team's true starting quarterback as whoever took the most snaps that season, measuring game-by-game Roster Volatility by how often a backup had to step in. While injuries happen at every position, losing a starting quarterback changes an offense's passing risk and defensive coverage more than anything else. Finally, because older NFL records from 2006 through 2008 did not consistently log play-action fakes, I sorted those earlier passes strictly by short versus deep throw distance so all twenty seasons could be compared on equal footing.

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
Plotting all 163 qualifying playcallers (2006–2025) across the 50th percentile median crosshairs reveals four distinct strategic archetypes:
1. **Master Strategists (Top-Left - High Yield, Low Danger):** Coaches who maximize high-leverage efficiency while suppressing turnovers (e.g., Kliff Kingsbury, Matt LaFleur, Andy Reid, Todd Monken, Sean McVay).
2. **Aggressive Gamblers (Top-Right - High Yield, High Danger):** High output offenses that generate strong EPA but accept elevated ball risk (e.g., Kyle Shanahan, Bruce Arians, Norv Turner, Bill Parcells).
3. **Conservative Callers (Bottom-Left - Low Yield, Low Danger):** Risk averse playcallers who protect possession at the expense of scoring efficiency (e.g., Darrell Bevell, Brian Schottenheimer, Pat Shurmur).
4. **Sub-Optimal Callers (Bottom-Right - Low Yield, High Danger):** Coaches who suffer high turnover rates without commensurate offensive yield (e.g., Keith Rowen, Mike Martz, Scott Linehan).

![Strategic Archetype Matrix](<img width="1080" height="740" alt="newplot" src="https://github.com/user-attachments/assets/404b03fd-ebff-4246-893c-fe0639b8140b" />
.png)

### 6.2 Examples
Comparing two playcallers who both worked for the same franchise, the Arizona Cardinals, shows how my model separates smart coaching adjustments from bad injury luck.

On the positive side, Kliff Kingsbury stands out as a top strategist across his six seasons and 6,349 plays with Arizona and Washington. Even though his starting quarterbacks missed roughly a fifth of their snaps due to injury, he ranked in the 97.5th percentile for efficiency while keeping his mistake risk down in the 18.4th percentile, averaging positive expected points per play and a low 1.76% turnover rate. My timeline breakdown shows that when he moved from Head Coach in Arizona to Offensive Coordinator in Washington in 2024 and 2025, his alignment with the model’s optimal play calls jumped to 13.4% and his scoring efficiency surged. Most importantly, across nearly 2,000 plays with backup quarterbacks on the field, he stayed disciplined keeping his deep-pass rate steady at 8.9% instead of forcing risky throws which kept turnovers from spiking.

On the opposite end, Keith Rowen’s 2006 season in Arizona shows what happens when a playcaller fails to adjust. Dealing with heavy quarterback injuries across nearly 60% of his 388 plays, Rowen never dialed back his risk, landing in the 99.4th percentile for ball danger and the 24.5th percentile for efficiency. His turnover rate climbed to 3.61% more than double Kingsbury’s and his offense lost expected points on average before he was fired after a single year.These two examples directly back up my main claim: factoring quarterback injuries into a risk-versus-reward model clearly separates coaches who adapt to roster trouble from those whose playcalling falls apart under pressure.


## 7. Future Work
While my current pipeline isolates playcalling decisions from quarterback injury shocks, this research opens up three clear directions I want to explore next:
First, I want to factor in surrounding player talent and injuries beyond just the quarterback. Right now, my Roster Volatility score only tracks whether the starting quarterback is healthy, and it treats all skill players and offensive linemen as equal. In the future, I would incorporate player-level value metrics such as positional Wins Above Replacement (Yurko et al., 2019) to account for elite receivers, star running backs, or injured left tackles so the model can tell the difference between a brilliant play design and a great player making a tough catch.Second, building directly on my professor’s feedback, I want to dig deeper into how predictable a playcaller is to opposing defenses. Even if a play call looks optimal on paper, running the exact same play in the exact same down-and-distance situation every week makes it easy for defenses to jump routes and blow up the play. Expanding my predictability model to penalize repetitive tendencies would give a much clearer picture of how well a coordinator keeps defenses guessing.

Finally, I want to test whether these metrics can predict real-world coaching job security specifically, whether a playcaller is likely to get fired. By tracking season-over-season drops in Efficiency Yield, spikes in Ball Danger, and failure to adapt when injuries hit, I could build a predictive model to see if front offices actually fire coaches based on true strategic decline or if they are overreacting to bad injury luck.

## 8. Bibliography
* Baldwin, B. (2021). *NFL Expected Points and Pass Rate Over Expected (PROE) Models*. Open Source Football. https://www.opensourcefootball.com/
* Burke, B. (2009). *Expected Points and Expected Points Added (EPA) Explained*. Advanced Football Analytics.
* Carl, S., & Baldwin, B. (2022). *nflfastR: Functions to Efficiently Access NFL Play by Play Data* (Python port: `nflreadpy`). https://www.nflfastr.com/
* Egger, D. J., Gambella, C., Marecek, J., McFaddin, S., Mevissen, M., Raymond, R., Simonetto, A., Woerner, S., & Yndurain, E. (2020). Quantum computing for finance: State-of-the-art and future prospects. *IEEE Transactions on Quantum Engineering*, 1, 1–24.
* Farhi, E., Goldstone, J., & Gutmann, S. (2014). A Quantum Approximate Optimization Algorithm. *arXiv preprint arXiv:1411.4028*.
* IBM Quantum. (2024). *Qiskit: An Open-Source Framework for Quantum Computing*. https://www.ibm.com/quantum/qiskit
* Yurko, R., Ventura, S., & Horowitz, M. (2019). nflWAR: A reproducible method for offensive player evaluation in football. *Journal of Quantitative Analysis in Sports*, 15(3), 163–183*

# Quantum-Optimized NFL Playcaller Evaluation Framework

A 5-step data engineering and quantum optimization pipeline evaluating NFL playcaller efficiency, ball security, and situational strategy across 20 seasons (2006–2025).

## Installation

Open your terminal, navigate into this project directory, and install the required Python packages:

```bash
pip install nflreadpy polars pandas pyarrow scikit-learn scipy qiskit qiskit-aer plotly matplotlib adjustText
```

## Running the Pipeline

Run the five scripts in order:

```bash
# Step 1: Download 2006–2025 NFL play-by-play data and compute Roster Volatility (Rv)
python step1_data.py

# Step 2: Map playcallers and engineer situational features
python step2_features.py

# Step 3: Run QAOA quantum optimization across game states
python step3_quantum.py

# Step 4: Generate coach rankings CSV and interactive Plotly Risk vs. Reward matrix
python step4_matrix.py

# Step 5: Launch interactive single-coach lookup and 3-panel breakdown chart
python Step5_Look-Up.py
```
