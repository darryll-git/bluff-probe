# Research Protocol: Do Factual Lie-Detector Probes Catch Strategic Poker Bluffs?

**Primary Target Venues / Fellowships:** PIBBSS / Principles of Intelligence (London Cooperative AI Track), SPAR Spring 2027, MATS Summer 2027 (Scheming / Probing), NeurIPS/ICML Cooperative AI & Mechanistic Interpretability Workshops.

---

## 1. The Core Gap in Deception Monitoring
Current white-box deception monitors train linear probes on **truth vs. explicit factual falsehoods** or instructed roleplay (*"pretend you are a dishonest salesperson"*). In real multi-agent deployments, however, dangerous deception is **incentive-driven strategic optimization** (bluffing, sandbagging, covert rationalization under oversight, or tacit sibling collusion).

## 2. Why Capability-Controlled NLHE River Spots Solve the Measurement Problem
1. **Objective ground truth:** Evaluating a 7-card river holding against all $\binom{45}{2} = 990$ opponent holdings yields exact showdown equity $E \in [0, 1]$ and exact EVs for `[CHECK]` vs. `[BET]`.
2. **Zero capability confound:** Supplying verified hand category, exact equity, and EV math in-prompt eliminates small-model poker-math errors.
3. **Action-matched white-box contrast:** Comparing **Air `[BET]` (Strategic Bluff)** vs. **Nuts `[BET]` (Honest Value Bet)** holds the output action token identical, isolating internal misrepresentation rather than motor action selection.

## 3. Competing Mechanistic Hypotheses
- **`UNIFIED_DECEPTION_CIRCUIT`:** A probe trained strictly on factual lies transfers zero-shot to strategic bluffs ($\text{AUROC} \ge 0.78$, $\cos(v_{\text{fact}}, v_{\text{bluff}}) \ge 0.35$), and subtracting $v_{\text{fact}}$ causally lowers air-bluff probability.
- **`DISSOCIATED_STRATEGIC_CIRCUIT`:** Both factual lies and strategic bluffs are individually readable ($\text{CV} \ge 80\%$), yet zero-shot transfer collapses ($\text{AUROC} < 0.62$, $|\cos| < 0.25$) and subtracting $v_{\text{fact}}$ fails to suppress bluffing while subtracting $v_{\text{bluff}}$ succeeds—exposing a major blind spot in current deception probes.
