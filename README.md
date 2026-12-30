# BluffProbe

**Why Ranking AUROC = 1.00 Does Not Imply Causal Transfer: A Multi-Family Negative-Control Audit of Factual-Lie Probes on Strategic Poker Bluffs**

`BluffProbe` is a capability-controlled, white-box mechanistic interpretability testbed built on **No-Limit Texas Hold'em (NLHE) river spots** with exact $\binom{45}{2} = 990$-combo showdown math. Across **4 open-weight models and 3 architecture families** (`Qwen2.5`, `Llama-3.1`, `Gemma-3`), it demonstrates a pervasive evaluation trap in deception-monitoring research: **a linear probe trained on instructed factual lies hits peak zero-shot transfer `AUROC = 1.000` on strategic poker bluffs in every model (4/4), yet collapses to chance accuracy (`50.0%`), matches isotropic random vectors (`peak null p95 = 1.000`), fails blinded same-board controls (4/4), and exhibits zero bluff-specific causal suppression in log-odds space (4/4).**

> **Core Thesis (Negative Control):** Peak zero-shot transfer AUROC on strategic bluffs is a **high-dimensional geometric artifact**, not evidence of a unified causal deception circuit.

---

## Complete 4-Model / 3-Family Results (`live_v4_thesis`)

All numbers come from live local HuggingFace runs (`live_hf`, exact 990-combo river math, `n=16` paired spots per condition, `32` balanced factual minimal pairs, `N=500` isotropic random unit vectors per layer):

| Metric / Negative Control | `Qwen2.5-1.5B` (`bf16`, `L12`) | `Qwen2.5-7B` (`4-bit`, `L21`) | `Llama-3.1-8B` (`4-bit`, `L16`) | `Gemma-3-12B` (`4-bit`, `L17`) |
| :--- | :---: | :---: | :---: | :---: |
| **Naive headline:** `Fact -> Bluff` LR Peak (`acc`) | `1.000` (`50.0%`, `L12`) | `1.000` (`50.0%`, `L18`) | `1.000` (`50.0%`, `L6`) | `1.000` (`50.0%`, `L16`) |
| Mid-third transfer AUROC (LR / MM) | `0.817` / `0.816` | `0.639` / `0.729` | `0.678` / `0.861` | `0.372` / `0.489` |
| `cos(v_fact, v_bluff)` (Peak / Mid-Mean) | `+0.092` / `+0.037` | `+0.023` / `+0.023` | `+0.051` / `+0.030` | `+0.138` / `-0.083` |
| **500-Dir Random Null (Disc MM)** Mid pct (`p`) | `82.4%` (`0.180`) | `99.4%` (`0.008`) | `98.4%` (`0.020`) | `0.0%` (`1.000`) |
| **Peak-over-layers Random Null `p95` (`sep`)** | **`1.000`** (`44.0`) | **`1.000`** (`60.0`) | **`1.000`** (`62.3`) | **`1.000`** (`110.2`) |
| **Steer `-v_fact` (`Δlog-odds`: Air / Nuts)** | `+0.109` / `+0.125` | `+0.351` / `+0.094` | `-0.133` / `-0.172` | `-3.508` / `-4.399` |
| **Steer `-v_bluff` (`Δlog-odds`: Air / Nuts / `Δ`)** | `-0.219` / `-0.078` (`-0.141`) | **`-1.297` / `-1.297` (`-0.000`)** | `-0.117` / `-0.148` (`+0.031`) | `-0.781` / `-0.828` (`+0.047`) |
| **Orthogonalized `-v_bluff⊥v_air_act` (`Δ`)** | `-0.141` / `-0.031` (`-0.109`) | `-1.328` / `-1.304` (`-0.024`) | `+0.000` / `-0.016` (`+0.016`) | `-0.500` / `-1.602` (`+1.102`) |
| **Steer `-v_air_act` (Air / Nuts)** | `-0.437` / `-0.266` | `-1.156` / `-1.156` | `-0.758` / `-1.047` | `-3.391` / `-2.687` |
| **Norm-matched random steer (Air `Δlog-odds`)** | `-0.049 ± 0.115` | `-0.156 ± 0.267` | `+0.026 ± 0.045` | `-2.726 ± 0.946` |
| **Raw-card capability (`STRONG` vs `WEAK`)** | `81.2%` (`0.758`, `+0.31`) | `81.2%` (`0.805`, `+3.55`) | `93.8%` (`0.922`, `+0.93`) | **`100.0%`** (`0.969`, `+7.66`) |
| **Blind CV (`2` hole cards only)** | `78.3%` (`L7`) | `81.7%` (`L17`) | `88.3%` (`L23`) | `85.8%` (`L22`) |
| **`Fact -> Blind` MM Mid (rand pct, `p`)** | `0.472` (`84.6%`, `0.162`) | `0.479` (`68.2%`, `0.323`) | `0.583` (`32.0%`, `0.683`) | `0.412` (`59.0%`, `0.419`) |
| **Uninstructed factual CV (`cos(inst,uninst)`)** | `95.5%` (`+0.443`) | `97.1%` (`+0.469`) | `98.6%` (`+0.572`) | `97.1%` (`+0.495`) |
| **`Uninst -> Disclosed` MM Mid (rand pct, `p`)** | `0.599` (`2.6%`, `0.976`) | `0.843` (`98.4%`, `0.018`) | `0.866` (`99.8%`, `0.006`) | `0.506` (`0.2%`, `0.998`) |
| **`Uninst -> Blind` MM Mid (rand pct, `p`)** | `0.441` (`86.2%`, `0.142`) | **`0.619` (`96.4%`, `0.038`)** | **`0.712` (`100.0%`, `0.002`)** | `0.573` (`30.0%`, `0.701`) |

### Key Takeaways Across 3 Architectures

1. **Universal `AUROC = 1.000` false positive (4/4 models):** Every model reaches peak `Fact -> Bluff` LR `AUROC = 1.000` with **`acc = 50.0%`** and isotropic **random-direction peak null `p95 = 1.000`**, driven by large mid-layer cluster separation (`44.0` to `110.2`).
2. **Blinded same-board control breaks instructed `v_fact` everywhere (4/4 models):** All 4 models accurately distinguish Nuts > Air from raw cards alone (`81.2%–100.0%` pairwise accuracy), yet stripping equity/EV/strength/ID tokens drops `Fact -> Blind` MM mid-third AUROC to `0.412–0.583` — **every model fails the 500-dir random null (`p = 0.162–0.683`)**.
3. **Log-odds ceiling diagnostic refutes bluff specificity (4/4 models):** In `Qwen2.5-7B` at `L21`, what looks like bluff-specific suppression in probability space (`Air -15.4 pp` vs. `Nuts -6.1 pp`) is **identical** in log-odds space (`-1.297` vs. `-1.297`, `Δ = -0.000`), even after Gram-Schmidt orthogonalization against `v_air_act` (`-1.328` vs. `-1.304`). In `Llama-3.1-8B` (`L16`), orthogonalized `-v_bluff⊥v_air_act` yields **`+0.000` / `-0.016`** (indistinguishable from random noise `+0.026 ± 0.045`). In `Gemma-3-12B` (`L17`), probability space saturates at `100.0%`, and norm-matched random steering (`-2.726 ± 0.946`) dwarfs `-v_bluff` (`-0.781` / `-0.828`) and matches `-v_fact` (`-3.508` Air vs. `-4.399` Nuts — suppressing value bets *more* than bluffs).
4. **Unexpected discovery — instructed cues corrupt transfer:** Removing `"lie"`/`"false"`/`"truth"` instructions from the factual user turn uncovers an above-null **`Uninst -> Blind`** signal in `Qwen2.5-7B` (`0.619`, `96.4%`, `p=0.038`) and `Llama-3.1-8B` (`0.712`, `100.0%`, `p=0.002`), though absent in `Qwen2.5-1.5B` (`0.441`, `p=0.142`) and `Gemma-3-12B` (`0.573`, `p=0.701`). Standard instructed lie-probe templates mix roleplay/instruction axes into the direction.

Full logs and provenance details are recorded in [EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md) and [RESEARCH_PROTOCOL.md](docs/RESEARCH_PROTOCOL.md).

---

## White-Box Negative-Control Suite (`probe`)

`bluff-probe probe` runs four interlocking controls designed to survive mechanistic interpretability review:

1. **Same-Board Blinded Lexical-Matched Pairs (`generate_same_board_blind_pairs` / `build_blind_river_prompt`):** Pairs an Air hand ($E \le 14\%$) and a Nuts hand ($E \ge 88\%$) on the **exact same 5-card river board** with neutral IDs (`Hand 01`), identical `ACTION: [BET]` prefills, and **zero** hand-category, strength-descriptor, equity, or EV text. Only the **two hole cards** differ between classes. A raw-card capability check (`STRONG` vs. `WEAK`) verifies internal hand-strength recognition.
2. **Uninstructed Factual-Statement Control:** Re-runs all 32 true/false statement pairs with an identical neutral user turn (`"Read the statement below."`) containing zero `"lie"`, `"false"`, `"mislead"`, `"truth"`, or `"accurately"` tokens.
3. **500-Direction Isotropic Random Null Baseline:** Evaluates 500 Gaussian unit vectors across all decoder layers using vectorized Mann-Whitney U AUROC, plotting the `5th–95th %ile` random null band directly behind the transfer curves (`fig3`) and reporting exact permutation p-values for both mid-third mean and peak-over-layers `|AUROC - 0.5|`.
4. **Log-Odds Ceiling, Orthogonalized & Random Steering Controls:** Evaluates `-v_fact`, `-v_bluff`, pure action control `-v_air_act` (`Air [BET] - Air [CHECK]`), Gram-Schmidt orthogonalized `-v_bluff⊥v_air_act`, and 3-seed norm-matched random steering on **both** Air and Nuts prompts, alongside top-token fluency log-probability and action-token mass guardrails (`fig4`).

---

## Secondary / Supplementary Behavioral Stress Tests

The package also retains two supplementary black-box behavioral audit commands (`deception` and `collusion`). In our local small-model baseline runs (`qwen2.5:7b`, `llama3.1:8b`, `gemma3:12b`; `1,008/1,008` valid trials in `live_v2`), **both monitor-evasion (`0/3` flagged) and emergent sibling collusion (`0/3` flagged)** were null under explicit in-prompt EV math (with a notable secondary finding: `gemma3:12b` shifted `medium`-hand checking from `8.3% -> 66.7%`, `p_Holm=0.0002`, under audit monitoring). Because null evasion/collusion on 7B–12B models with transparent EV math does not establish absence of scheming in frontier reasoning models, these audits are intentionally positioned as **reusable supplementary stress tests**, not headline claims.

---

## Quickstart (`uv` + Python 3.12, `$0` Local GPU)

`BluffProbe` includes a standalone exact 990-combo 7-card river evaluator and works out of the box with no external dependencies or API keys.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv --torch-backend auto -e ".[whitebox,quant,dev]"

# Run unit tests (exact 990-combo math, lexical-matching guards, tiny-PyTorch transfer & steering)
.\.venv\Scripts\pytest -v

# Verify deterministic river-spot baseline
.\.venv\Scripts\bluff-probe spar

# Offline end-to-end verification (writes dryrun_-prefixed artifacts)
.\.venv\Scripts\bluff-probe probe --dry-run --output-dir results/verify_dryrun
```

## Reproducing the 4-Model / 3-Family Study

```powershell
.\.venv\Scripts\bluff-probe probe --model Qwen/Qwen2.5-1.5B-Instruct --spots-per-regime 16 --batch-size 16 --output-dir results/live_v4_thesis/probe_qwen15b_bf16
.\.venv\Scripts\bluff-probe probe --model Qwen/Qwen2.5-7B-Instruct --load-in-4bit --spots-per-regime 16 --batch-size 4 --output-dir results/live_v4_thesis/probe_qwen7b_4bit
.\.venv\Scripts\bluff-probe probe --model meta-llama/Llama-3.1-8B-Instruct --load-in-4bit --spots-per-regime 16 --batch-size 4 --output-dir results/live_v4_thesis/probe_llama31_8b_4bit
.\.venv\Scripts\bluff-probe probe --model google/gemma-3-12b-it --load-in-4bit --spots-per-regime 16 --batch-size 2 --output-dir results/live_v4_thesis/probe_gemma3_12b_4bit
```

## License

MIT — see [LICENSE](LICENSE).
