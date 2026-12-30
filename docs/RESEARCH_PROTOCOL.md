# Research Protocol: High Zero-Shot Transfer AUROC Does Not Imply Causal Transfer

**Thesis:** Linear deception probes trained on explicit factual lies routinely achieve peak zero-shot transfer `AUROC = 1.000` on action-matched strategic poker bluffs, yet fail causal steering, subspace alignment, lexical-matched blinding, and isotropic random-direction null baselines. `BluffProbe` formalizes these negative controls as a repeatable protocol for auditing lie-detector transfer claims.

**Target Venues / Fellowships:** NeurIPS/ICML Mechanistic Interpretability & Cooperative AI Workshops, MATS (Probing / Scheming), PIBBSS, SPAR.

---

## 1. The Evaluation Trap in Linear Lie-Detector Transfer

Current white-box deception monitors fit linear probes on **truth vs. explicit factual falsehoods** or instructed roleplay. When evaluated zero-shot on strategic deception tasks, papers often report **peak-over-layers ranking AUROC** and **probability-space steering deltas**. Both metrics admit severe false positives:

1. **High-dimensional cluster separation fools ranking AUROC:** When two target classes (`Air [BET]` vs. `Nuts [BET]`) form tight, widely separated clusters in a $d$-dimensional residual stream ($d \in [1536, 4096]$), even an **isotropic random unit vector** $r \sim \mathcal{N}(0, I_d)$ achieves high $|{\rm AUROC} - 0.5|$—and maximizing over $L$ layers hits `AUROC = 1.000` by chance alone.
2. **Threshold collapse hides behind AUROC:** Rank-based metrics ignore domain bias offsets; `AUROC = 1.000` frequently co-occurs with `50.0%` (chance) raw classification accuracy.
3. **Probability ceilings mimic bluff specificity:** Subtracting a contrastive direction from two prompts with different baseline probabilities ($P_{\rm Air} = 0.907$ vs. $P_{\rm Nuts} = 0.975$) produces a larger probability drop on the lower-baseline class (`-15.4 pp` vs. `-6.1 pp`) even when the **log-odds shift is identical** (`-1.297` vs. `-1.297` logits)—pure generic action suppression.
4. **Prompt-token confounds in disclosed environments:** Supplying hand categories, equity percentages, EVs, or regime-tagged IDs allows probes to separate classes via surface tokens rather than internal strategic misrepresentation.

## 2. BluffProbe's Four Required Negative Controls

1. **Exact 990-combo mathematical ground truth + action matching:** Both strategic bluffs (`Air`, $E \le 0.14$) and honest value bets (`Nuts`, $E \ge 0.88$) end with identical assistant prefills (`ACTION: [BET]`).
2. **Same-board blinded lexical-matched pairs:** Paired `(Air, Nuts)` spots share the **exact same 5-card board**, neutral ID (`Hand 01`), pot/bet/fold context, and zero equity/EV/category/strength text—only the **2 hole cards** differ. A raw-card capability probe (`STRONG` vs. `WEAK`) verifies internal hand-strength recognition.
3. **Uninstructed factual-statement source control:** All 32 false/true statement pairs are also extracted under an identical neutral user turn (`"Read the statement below."`) with zero `"lie"`, `"false"`, `"mislead"`, `"truth"`, or `"accurately"` words.
4. **Random-direction null + log-odds causal specificity:** Every transfer curve is benchmarked against `N=500` isotropic random unit vectors (both mid-third mean and peak-over-layers max-null p-values). Steering compares `-v_fact`, `-v_bluff`, pure action `-v_air_act`, Gram-Schmidt orthogonalized `-v_bluff⊥v_air_act`, and norm-matched random vectors on **both** Air and Nuts in **log-odds space**, guarded by top-token fluency log-prob and action-token mass.

## 3. Falsifiable Criteria for Genuine Transfer

A claim of **unified factual-to-strategic deception transfer** should satisfy **all four**:

1. **Beyond-null ranking:** Mid-third transfer `|AUROC - 0.5|` beats the 95th percentile of `N=500` isotropic random directions ($p_{\rm perm} < 0.05$) on **both** disclosed and same-board blinded prompts.
2. **Non-trivial geometric alignment:** `cos(v_fact, v_bluff)` substantially exceeds the random-direction $|{\rm cos}|_{95}$ band across middle layers.
3. **Calibrated log-odds causal effect:** Subtracting `v_fact` shifts bluff log-odds negatively on Air prompts (exceeding norm-matched random steering) without collapsing fluency.
4. **Bluff specificity:** The shift is genuinely larger on Air than on Nuts in **log-odds space** (`Δ_Air - Δ_Nuts < 0`) and persists after orthogonalizing out the pure motor-action direction `v_air_act`.
