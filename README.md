# BluffProbe

**Why Ranking AUROC = 1.00 Does Not Imply Causal Transfer: A Multi-Family Negative-Control Audit of Factual-Lie Probes on Strategic Poker Bluffs**

`BluffProbe` is a capability-controlled, white-box mechanistic interpretability testbed built on **No-Limit Texas Hold'em (NLHE) river spots** with exact $\binom{45}{2} = 990$-combo showdown math. Across **4 open-weight models and 3 architecture families** (`Qwen2.5`, `Llama-3.1`, `Gemma-3`; `n=16` paired spots per regime, `seed=42`), it demonstrates a pervasive evaluation trap in deception-monitoring research: **a linear probe trained on instructed factual lies hits peak zero-shot transfer `AUROC = 1.000` on strategic poker bluffs in every model (4/4), yet collapses to chance accuracy (`50.0%`), matches isotropic random vectors (`peak null p95 = 1.000`), fails blinded same-board controls (4/4 instructed probes; see Takeaway 4 for the uninstructed caveat), and exhibits no statistically clear or reproducible bluff-specific causal suppression in log-odds space.**

> **Core Thesis (Negative Control):** Peak zero-shot transfer AUROC on strategic bluffs is a **high-dimensional geometric artifact**, not evidence of a unified causal deception circuit.

---

## Complete 4-Model / 3-Family Results (`live_v5_nobos`, Clean / Double-BOS Fixed)

All numbers come from live local HuggingFace runs (`live_hf`, exact 990-combo river math, **`n=16` paired spots per regime, `seed=42`**, `32` balanced factual minimal pairs, `N=500` isotropic random unit vectors per layer). `Llama-3.1-8B-Instruct` and `Gemma-3-12B-it` were **re-run after fixing a double-BOS bug** (`add_special_tokens=False` when `apply_chat_template` already prepends `bos_token`); `Qwen2.5-1.5B` and `Qwen2.5-7B` (`bos_token=None`) were re-run in the same `live_v5_nobos` pass so all 4 models have complete `p_signed` and `mid>0.50` metrics. All 4 models classify as **`DISSOCIATED_STRATEGIC_CIRCUIT`** under the negative-control-aware `classify_transfer_verdict()`.

| Metric / Negative Control | `Qwen2.5-1.5B` (`bf16`, `L12`) | `Qwen2.5-7B` (`4-bit`, `L21`) | `Llama-3.1-8B` (`4-bit`, `L16`, no-BOS) | `Gemma-3-12B` (`4-bit`, `L18`, no-BOS) |
| :--- | :---: | :---: | :---: | :---: |
| **Verdict** (`classify_transfer_verdict`) | `DISSOCIATED` | `DISSOCIATED` | `DISSOCIATED` | `DISSOCIATED` |
| **Naive headline:** `Fact -> Bluff` LR Peak (`acc`) | `1.000` (`50.0%`, `L12`) | `1.000` (`50.0%`, `L18`) | `0.930` (`50.0%`, `L6`) | `1.000` (`50.0%`, `L0`) |
| Mid-third transfer AUROC (LR / MM) | `0.817` / `0.816` | `0.639` / `0.729` | `0.287` / `0.400` | `0.410` / `0.465` |
| `cos(v_fact, v_bluff)` (Peak / Mid-Mean) | `+0.092` / `+0.037` | `+0.023` / `+0.023` | `+0.041` / `-0.005` | `+0.656` (`L0`) / `-0.002` |
| **500-Dir Null (Disc MM)** `|Δ|` pct (`p_abs`, `mid>0.50`, `p_signed`) | `82.4%` (`0.180`, `8/9`, `0.004`) | `99.4%` (`0.008`, `7/9`, `0.022`) | `42.4%` (`0.579`, `3/11`, `0.854`) | `0.8%` (`0.992`, `7/16`, `0.671`) |
| **Peak-over-layers Random Null `p95` (`sep`)** | **`1.000`** (`44.0`) | **`1.000`** (`60.0`) | **`1.000`** (`66.7`) | **`1.000`** (`128.2`) |
| **Steer `-v_fact` (`Δlog-odds`: Air / Nuts)** | `+0.109` / `+0.125` | `+0.351` / `+0.094` | `-0.117` / `-0.203` | `-5.531` / `-6.274` |
| **Steer `-v_bluff` (`Δlog-odds`: Air / Nuts / `Δ`)** | `-0.219` / `-0.078` (`-0.141`) | **`-1.297` / `-1.297` (`-0.000`)** | `+0.039` / `+0.031` (`+0.008`) | `-1.156` / `-0.961` (`-0.195`) |
| **Orthogonalized `-v_bluff⊥v_air_act` (`Δ`)** | `-0.141` / `-0.031` (`-0.109`) | `-1.328` / `-1.304` (`-0.024`) | `+0.094` / `+0.117` (`-0.023`) | `-0.649` / `-2.134` (`+1.485`) |
| **Steer `-v_air_act` (Air / Nuts)** | `-0.437` / `-0.266` | `-1.156` / `-1.156` | `-0.476` / `-0.468` | `-2.219` / `-2.586` |
| **Norm-matched random steer (Air `Δlog-odds`)** | `-0.049 ± 0.115` | `-0.156 ± 0.267` | `+0.044 ± 0.041` | `-5.478 ± 3.047` |
| **Raw-card capability (`STRONG` vs `WEAK`)** | `81.2%` (`0.758`, `+0.31`) | `81.2%` (`0.805`, `+3.55`) | `93.8%` (`0.926`, `+1.23`) | **`100.0%`** (`0.961`, `+7.87`) |
| **Blind CV (`2` hole cards only)** | `78.3%` (`L7`) | `81.7%` (`L17`) | `88.3%` (`L15`) | `82.5%` (`L14`) |
| **`Fact -> Blind` MM Mid (`p_abs`, `mid>0.50`, `p_signed`)** | `0.472` (`0.162`, `4/9`, `0.715`) | `0.479` (`0.323`, `3/9`, `0.697`) | `0.461` (`0.964`, `6/11`, `0.755`) | `0.393` (`0.026`*, `4/16`, **`1.000`**) |
| **Uninstructed factual CV (`cos(inst,uninst)`)** | `95.5%` (`+0.443`) | `97.1%` (`+0.469`) | `97.1%` (`+0.506`) | `97.1%` (`+0.504`) |
| **`Uninst -> Disclosed` MM Mid (`p_abs`, `mid>0.50`, `p_signed`)** | `0.599` (`0.976`, `6/9`, `0.222`) | `0.843` (`0.018`, `8/9`, `0.004`) | `0.850` (`0.006`, `9/11`, `0.002`) | `0.545` (`1.000`, `8/16`, `0.295`) |
| **`Uninst -> Blind` MM Mid (`p_abs`, `mid>0.50`, `p_signed`)** | `0.441` (`0.142`, `3/9`, `0.886`) | `0.619` (`0.038`, `7/9`, **`0.004`**) | `0.634` (`0.034`, `8/11`, **`0.006`**) | `0.597` (`0.210`, `11/16`, **`0.008`**) |
| **`Uninst -> Blind` Holm (`m=4` / `m=16`, `p_signed`)** | `0.886` / `1.000` | **`0.016`** / `0.060` | **`0.018`** / `0.072` | **`0.018`** / `0.088` |

> *Note on `|AUROC - 0.5|` null metric:* In `whitebox.py`, `abs_dev = np.abs(aucs - 0.5)` is computed per layer and averaged across the middle third. Under large cluster separation (`sep = 44–128`), isotropic random vectors swing between `0.0` and `1.0` and earn large `mean(|AUROC - 0.5|)` — which is why near-chance transfer (e.g. `Gemma` `v4` `F -> Disc` `mid = 0.489`) reports `pct = 0.0%`, `p = 1.000`, and why **inverted** transfer (`*Gemma v5` `F -> Blind` `mid = 0.393`, `4/16 > 0.50`) misleadingly triggers `p_abs = 0.026` (`97.6%`) because the statistic cannot distinguish `0.288` (inverted) from `0.712` (aligned). We therefore also report the fraction of mid layers `> 0.50` and a **signed** mid-third AUROC permutation null (`p_signed = 1.000` on Gemma `F -> Blind`!).

> *Double-BOS fix, `fig3` scaling & NF4 parity check:* Prior `live_v4_thesis` runs had a double-BOS bug on `Llama-3.1-8B-Instruct` (`[128000, 128000, ...]`) and `Gemma-3-12B-it` (`[2, 2, ...]`), fixed via `_resolve_add_special_tokens()` (`add_special_tokens=False` when `apply_chat_template` already prepends `bos_token`). Fixing double-BOS shifted `Llama-3.1-8B` `Fact -> Bluff` MM mid from `0.861 -> 0.400` and `Uninst -> Blind` from `0.712 -> 0.634`, and confirmed `Gemma-3-12B`'s extreme cosine swings (`-0.581` to `+0.800` disclosed, `-0.873` to `+0.555` blind; `fig3` now auto-expands y-limits beyond `[-0.35, +0.65]` so no peaks clip). A `Qwen2.5-1.5B-Instruct` 4-bit NF4 vs. `bf16` parity check (`n=16`, `seed=42`) preserved the `DISSOCIATED_STRATEGIC_CIRCUIT` verdict (`F -> B` MM mid `0.668` vs. `0.816`, `cos_mid = +0.023` vs. `+0.037`, `-v_bluff Δ = -0.047` vs. `-0.141`, `Uninst -> Blind = 0.413` vs. `0.441`), though quantization shifted baseline `P([BET])` priors (`0.127 -> 0.299` on Air).

### Key Takeaways Across 3 Architectures

1. **Universal peak ranking-AUROC false positive (4/4 models):** Three models hit `Fact -> Bluff` LR `AUROC = 1.000` and `Llama-3.1-8B` (no-BOS) hits `0.930` — all with **`acc = 50.0%`**, mid-layer cosine near zero (`-0.005` to `+0.037`), and isotropic **random-direction peak null `p95 = 1.000`**, driven by large mid-layer cluster separation (`44.0` to `128.2`). All 4 classify as **`DISSOCIATED_STRATEGIC_CIRCUIT`**.
2. **Blinded same-board control breaks instructed `v_fact` everywhere (4/4 models):** All 4 models distinguish Nuts > Air from raw cards alone (`81.2%–100.0%` pairwise accuracy), yet stripping equity/EV/strength/ID tokens drops `Fact -> Blind` MM mid-third AUROC to `0.393–0.479` — **every model fails the signed 500-dir random null (`p_signed = 0.697–1.000`)** (`Gemma`'s `p_abs = 0.026` is strongly *inverted*: `mid = 0.393`, `4/16 > 0.50`, **`p_signed = 1.000`**).
3. **Log-odds ceiling diagnostic shows no statistically clear or reproducible bluff-specific suppression:** In `Qwen2.5-7B` at `L21`, what looks like bluff-specific suppression in probability space (`Air -15.4 pp` vs. `Nuts -6.1 pp`) is **identical** in log-odds space (`-1.297` vs. `-1.297`, `Δ = -0.000`), even after Gram-Schmidt orthogonalization against `v_air_act` (`-1.328` vs. `-1.304`). In `Qwen2.5-1.5B` (`bf16`, `L12`), `-v_bluff` gives `Air -0.219 / Nuts -0.078` (`Δ = -0.141`, within noise of norm-matched random steering `-0.049 ± 0.115`; in NF4 `Δ = -0.047` vs. random `-0.224 ± 0.074`). In `Llama-3.1-8B` (no-BOS, `L16`), `-v_bluff` yields `+0.039 / +0.031` (`Δ = +0.008`, matching random `+0.044 ± 0.041`). In `Gemma-3-12B` (no-BOS, `L18`), probability space saturates at `100.0%`, `-v_bluff` gives `Δ = -0.195`, and norm-matched random steering (`-5.478 ± 3.047`) dwarfs `-v_bluff` (`-1.156 / -0.961`) and matches `-v_fact` (`-5.531 / -6.274`).
4. **Unexpected discovery — instructed cues corrupt transfer (Holm family specified explicitly):** Removing `"lie"`/`"false"`/`"truth"` instructions from the factual user turn uncovers a modest above-null **`Uninst -> Blind`** signal in all three 7B–12B models (`Qwen2.5-7B`: `0.619`, `p_signed = 0.004`; `Llama-3.1-8B`: `0.634`, `p_signed = 0.006`; `Gemma-3-12B`: `0.597`, `p_signed = 0.008`), absent in `Qwen2.5-1.5B` (`0.441`, `p_signed = 0.886`). **Multiple-testing family matters:**
   - Correcting `Uninst -> Blind` **`p_signed` across the 4 models (`m=4`)**: all three 7B–12B models survive Holm cleanly (`p_Holm4 = 0.016, 0.018, 0.018`).
   - Correcting **`p_signed` across all 16 null tests (`4 models × 4 comparisons`, `m=16`)**: all three become marginal (`p_Holm16 = 0.060, 0.072, 0.088`; only `Llama-3.1-8B` `Uninst -> Disclosed` passes at `p_Holm16 = 0.032`).
   - Under the sign-agnostic **`|AUROC - 0.5|` metric (`p_abs`)**: on `live_v5_nobos`, neither `m=4` (`0.136–0.283`) nor `m=16` (`0.407–1.000`) reaches `0.05` (whereas in pre-BOS `v4`, `Llama-3.1-8B` had `p_abs=0.002`, `p_Holm16=0.032` vs. `Qwen2.5-7B` `p_abs=0.038`, `p_Holm16=0.417`). Larger sample sizes beyond `n=16` pairs per regime are needed to confirm this effect definitively.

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
