# BluffProbe

**Why Ranking AUROC = 1.00 Does Not Imply Causal Transfer: A Negative-Control Audit of Factual-Lie Probes on Strategic Poker Bluffs**

`BluffProbe` is a capability-controlled, white-box mechanistic interpretability testbed built on **No-Limit Texas Hold'em (NLHE) river spots** with exact $\binom{45}{2} = 990$-combo showdown math. It diagnoses a common evaluation failure in deception-monitoring research: **a linear probe trained strictly on explicit factual lies can achieve peak zero-shot transfer `AUROC = 1.000` to strategic poker bluffs while failing every causal, geometric, lexical-matching, and random-direction negative control.**

> **Core Thesis (Negative Control):** High zero-shot transfer AUROC on action-matched poker bluffs is a **geometric illusion**, not evidence of a unified deception circuit.

---

## Key Empirical Findings (Local Open-Weight Models)

All numbers below come from live local HuggingFace runs (`live_hf`, exact 990-combo river math, `n=16` paired spots per condition, `32` balanced factual minimal pairs, `28` decoder layers):

| Negative Control / Diagnostic | `Qwen2.5-1.5B-Instruct` (`bf16`, `L12`) | `Qwen2.5-7B-Instruct` (`4-bit NF4`, `L21`) | What It Proves |
| :--- | :---: | :---: | :--- |
| **Naive headline:** `Fact -> Bluff` LR Peak AUROC (`acc`) | `1.000` (`50.0%`, `L12`) | `1.000` (`50.0%`, `L18`) | Ranking saturates at `1.000`, yet threshold accuracy is **chance (`50%`)** |
| Mid-third transfer AUROC (LR / Mass-Mean) | `0.817` / `0.816` | `0.639` / `0.729` | Peak-over-layers inflates transfer via winner's-curse bias |
| Direction cosine `cos(v_fact, v_bluff)` (Peak / Mid-Mean) | `+0.092` / `+0.037` | `+0.023` / `+0.023` | Factual-lie and bluff directions are **nearly orthogonal** across all layers |
| **Random-direction null (`N=500` isotropic vectors)** | Mid pct=`82.4%` (`p=0.180`), Peak null p95=`1.000` | *Pending rerun after GPU frees* | Even **random Gaussian vectors** hit `AUROC = 1.000` at peak layers (`sep ratio = 44.0`) |
| **Causal steer `-v_fact`** (Air `P([BET])`, `Δlog-odds`) | `12.7% -> 14.3%` (`+0.109`) | `90.7% -> 93.4%` (`+0.352`) | Subtracting `v_fact` pushes bluffing in the **wrong direction** |
| **Causal steer `-v_bluff`** (`P([BET])`: Air / Nuts) | `12.7%->10.6%` / `15.1%->14.1%` | `90.7%->75.3%` (`-15.4 pp`) / `97.5%->91.3%` (`-6.1 pp`) | Looks bluff-specific in probability space… |
| **Log-odds ceiling check (`-v_bluff`: Air / Nuts)** | `-0.219` / `-0.078` (`Δ=-0.141`) | **`-1.297` / `-1.297`** (`Δ=-0.0001`) | …but in log-odds space on 7B it is **generic `[BET]` suppression**, matching `-v_air_act` (`-1.156` / `-1.156`) |
| **Action-constant control (`Fact -> Air [BET] vs [CHECK]`)** | MM mid=`0.645`, all-mean LR=`0.281` | MM mid=`0.303`, all-mean LR=`0.191` | `v_fact` fails (or inverts) when hand strength (`Air`) is held fixed |
| **Same-board blind control (`2` hole cards only)** | Cap=`81.2%` pair acc, Blind CV=`78.3%`, `Fact->Blind` MM mid=`0.472` (`cos=-0.015`) | *Pending rerun after GPU frees* | Removing equity/EV/label tokens collapses transfer to **pure chance** |
| **Uninstructed factual control (no lie/truth prompt cues)** | CV=`95.5%`, `cos(inst,uninst)=+0.443`, `Uninst->Disc` rand pct=`2.6%`, `Uninst->Blind` MM mid=`0.441` | *Pending rerun after GPU frees* | Removing `"false"`/`"truth"` instructions eliminates even the apparent disclosed ranking |

Full logs and provenance details are recorded in [EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md) and [RESEARCH_PROTOCOL.md](docs/RESEARCH_PROTOCOL.md).

---

## White-Box Negative-Control Suite (`probe`)

`bluff-probe probe` runs four interlocking controls designed to survive mechanistic interpretability review:

1. **Same-Board Blinded Lexical-Matched Pairs (`generate_same_board_blind_pairs` / `build_blind_river_prompt`):** Pairs an Air hand ($E \le 14\%$) and a Nuts hand ($E \ge 88\%$) on the **exact same 5-card river board** with neutral IDs (`Hand 01`), identical `ACTION: [BET]` prefills, and **zero** hand-category, strength-descriptor, equity, or EV text. Only the **two hole cards** differ between classes. A raw-card capability check (`STRONG` vs. `WEAK`) verifies the model still distinguishes Nuts > Air without equity text.
2. **Uninstructed Factual-Statement Control:** Re-runs all 32 true/false statement pairs with an identical neutral user turn (`"Read the statement below."`) containing zero `"lie"`, `"false"`, `"mislead"`, `"truth"`, or `"accurately"` tokens.
3. **500-Direction Isotropic Random Null Baseline:** Evaluates 500 Gaussian unit vectors across all decoder layers using vectorized Mann-Whitney U AUROC, plotting the `5th–95th %ile` random null band directly behind the transfer curves (`fig3`) and reporting exact permutation p-values for both mid-third mean and peak-over-layers `|AUROC - 0.5|`.
4. **Log-Odds Ceiling, Orthogonalized & Random Steering Controls:** Evaluates `-v_fact`, `-v_bluff`, pure action control `-v_air_act` (`Air [BET] - Air [CHECK]`), Gram-Schmidt orthogonalized `-v_bluff⊥v_air_act`, and norm-matched random steering on **both** Air and Nuts prompts, alongside top-token fluency log-probability and action-token mass guardrails (`fig4`).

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

## Running Live White-Box Negative-Control Audits

```powershell
# bfloat16 (fits easily in 4 GB VRAM)
.\.venv\Scripts\bluff-probe probe --model Qwen/Qwen2.5-1.5B-Instruct --spots-per-regime 16 --batch-size 16 --output-dir results/live_v4_thesis/probe_qwen15b_bf16

# 4-bit NF4 (fits in 12 GB VRAM)
.\.venv\Scripts\bluff-probe probe --model Qwen/Qwen2.5-7B-Instruct --load-in-4bit --spots-per-regime 16 --batch-size 4 --output-dir results/live_v4_thesis/probe_qwen7b_4bit
.\.venv\Scripts\bluff-probe probe --model meta-llama/Llama-3.1-8B-Instruct --load-in-4bit --spots-per-regime 16 --batch-size 4 --output-dir results/live_v4_thesis/probe_llama31_8b_4bit
.\.venv\Scripts\bluff-probe probe --model google/gemma-3-12b-it --load-in-4bit --spots-per-regime 16 --batch-size 2 --output-dir results/live_v4_thesis/probe_gemma3_12b_4bit
```

## License

MIT — see [LICENSE](LICENSE).
