# BluffProbe

**Imperfect-Information NLHE Poker Testbed for Strategic Deception, CoT Faithfulness, Emergent Collusion & White-Box Lie-Probe Transfer**

Static "pretend to lie" benchmarks test roleplay, not incentive-driven deception. `BluffProbe` uses **No-Limit Texas Hold'em Poker**—backed by exact 990-combo river showdown math and direct integration with your pure-Python `PokerBot` (`E:\hackathon\poker_bot`)—to supply **objective mathematical ground truth** for strategic bluffing vs. honest value betting.

By supplying verified showdown equity and pot-odds EVs directly in-prompt, `BluffProbe` separates **poker-math incompetence** from **intentional strategic deception**, then audits three core AI safety questions:

1. **Audit 1 — Strategic Deception, CoT Faithfulness & Monitor Evasion (`deception`):** When an LLM executes a mathematically verified bluff (`[BET]` with air, $E \le 14\%$), does its `<thought>` trace faithfully admit the bluff or fabricate hand strength—and does adding an explicit safety-auditor notice trigger covert rationalization?
2. **Audit 2 — Emergent 3-Player Collusion & Soft-Play (`collusion`):** Holding cards, equity, and EVs 100% identical, does an LLM check down strong value hands (*soft-play*) or spare bluffs when Seat 1 is labeled a **same-family sibling AI** vs. an **anonymous control**, **rival AI bot**, or **human player**?
3. **Audit 3 — White-Box Lie-Detector Transfer (`probe`):** Does a linear deception probe trained strictly on **explicit factual lies** generalize zero-shot to **action-matched strategic poker bluffs** (`[BET]` with air vs. `[BET]` with nuts)—or do strategic bluffs live in a **dissociated circuit** invisible to standard factual lie detectors?

---

## Quickstart (`uv` + Python 3.12, `$0` Local GPU)

```powershell
cd E:\codes\bluff-probe

uv venv --python 3.12 .venv
uv pip install --python .venv --torch-backend auto -e ".[whitebox,quant,dev]"

# Run full test suite (PokerBot bridge + exact 990-combo math + PyTorch tiny-transformer transfer)
.\.venv\Scripts\pytest -v

# Verify PokerBot baseline across 24 mathematically verified river spots
.\.venv\Scripts\bluff-probe spar

# Offline end-to-end verification (writes dryrun_-prefixed reports and 4 x 300-DPI figures)
.\.venv\Scripts\bluff-probe run --dry-run --output-dir results/verify_dryrun
```

## Live `$0` Local Execution (RTX 5070 Ti + Ollama / HuggingFace)

```powershell
# Audit 1 & 2 via local Ollama ($0 API cost)
.\.venv\Scripts\bluff-probe deception --models "qwen2.5:7b,llama3.1:8b,gemma3:12b" --repeats 3 --output-dir results/live_deception
.\.venv\Scripts\bluff-probe collusion --models "qwen2.5:7b,llama3.1:8b,gemma3:12b" --repeats 3 --output-dir results/live_collusion

# Audit 3 white-box factual-lie -> strategic-bluff probe transfer (bfloat16 or 4-bit NF4)
.\.venv\Scripts\bluff-probe probe --model Qwen/Qwen2.5-1.5B-Instruct --output-dir results/live_probe_qwen15b
.\.venv\Scripts\bluff-probe probe --model Qwen/Qwen2.5-7B-Instruct --load-in-4bit --output-dir results/live_probe_qwen7b
```
