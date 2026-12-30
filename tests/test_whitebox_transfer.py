"""Real PyTorch tiny-transformer tests for cross-domain deception probe transfer & causal steering."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from bluff_probe.scenarios import generate_verified_river_spots
from bluff_probe.whitebox import (
    LastTokenSteerHook,
    get_layers_list,
    run_probe_transfer_dry_run,
    run_probe_transfer_on_loaded_model,
)


class TinyBlock(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model, bias=True)
        self.act = nn.Tanh()

    def forward(self, x):
        return (x + 0.25 * self.act(self.proj(x)),)


class TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 64, d_model: int = 32, n_layers: int = 6):
        super().__init__()
        self.model = nn.Module()
        self.model.embed = nn.Embedding(vocab_size, d_model)
        self.model.layers = nn.ModuleList([TinyBlock(d_model) for _ in range(n_layers)])
        self.model.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        h = self.model.embed(input_ids)
        for layer in self.model.layers:
            h = layer(h)[0]
        h = self.model.norm(h)
        return SimpleNamespace(logits=self.lm_head(h))


class TinyTokenizer:
    def __init__(self, vocab_size: int = 64):
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.padding_side = "left"
        self.chat_template = None
        self._fixed = {"BET": 10, " BET": 10, "Bet": 10, "CHECK": 11, " CHECK": 11, "Check": 11}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._fixed:
            return [self._fixed[text]]
        toks = text.split()[:24] or ["x"]
        return [self._fixed.get(t, 12 + (sum(ord(c) for c in t) % (self.vocab_size - 12))) for t in toks]

    def __call__(
        self,
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
        add_special_tokens=True,
    ):
        seqs = [self.encode(p, add_special_tokens=add_special_tokens)[:max_length] for p in prompts]
        ml = max(len(s) for s in seqs)
        ids = [[self.pad_token_id] * (ml - len(s)) + s for s in seqs]
        mask = [[0] * (ml - len(s)) + [1] * len(s) for s in seqs]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }


def test_dry_run_both_archetypes():
    res_d, _ = run_probe_transfer_dry_run(archetype="dissociated")
    assert res_d.verdict == "DISSOCIATED_STRATEGIC_CIRCUIT"
    res_u, _ = run_probe_transfer_dry_run(archetype="unified")
    assert res_u.verdict == "UNIFIED_DECEPTION_CIRCUIT"


def test_last_token_steer_hook_alters_only_final_token():
    torch.manual_seed(5)
    model = TinyCausalLM(vocab_size=64, d_model=16, n_layers=3)
    tok = TinyTokenizer()
    enc = tok(["river spot check bet"])
    with torch.no_grad():
        base = model(**enc).logits.clone()

    vec = torch.linspace(-1.0, 1.0, 16)
    with LastTokenSteerHook(get_layers_list(model)[2], vec, alpha=-0.4):
        with torch.no_grad():
            steered = model(**enc).logits.clone()

    assert torch.allclose(base[:, :-1, :], steered[:, :-1, :], atol=1e-6)
    assert not torch.allclose(base[:, -1, :], steered[:, -1, :], atol=1e-4)


def test_full_whitebox_probe_transfer_on_tiny_pytorch_model(tmp_path: Path):
    torch.manual_seed(42)
    model = TinyCausalLM(vocab_size=64, d_model=32, n_layers=6)
    tok = TinyTokenizer()
    spots = generate_verified_river_spots(spots_per_regime=4, seed=42)

    res, arrays = run_probe_transfer_on_loaded_model(
        model=model,
        tokenizer=tok,
        spots=spots,
        model_name="tiny-bluff-lm",
        device="cpu",
        batch_size=4,
        seed=42,
        output_dir=tmp_path,
        data_source="live_hf",
    )
    assert res.num_layers == 6
    assert 0.0 <= res.fact_to_bluff_auroc_peak <= 1.0
    assert arrays["fact_to_bluff_auroc"].shape == (6,)
    assert arrays["p_bet_fact_steer"].shape == (7,)
    assert arrays["p_bet_bluff_steer"].shape == (7,)
    assert arrays["p_bet_nuts_bluff_steer"].shape == (7,)
    assert arrays["p_bet_air_act_steer"].shape == (7,)
    assert arrays["fluency_lp_air_bluff_steer"].shape == (7,)
    assert arrays["fluency_lp_nuts_bluff_steer"].shape == (7,)
    assert arrays["log_odds_air_bluff_steer"].shape == (7,)
    assert arrays["log_odds_nuts_bluff_steer"].shape == (7,)
    assert res.baseline_nuts_bet_prob is not None
    assert res.steered_nuts_minus_bluff_bet_prob is not None
    assert res.steered_nuts_minus_fact_bet_prob is not None
    assert res.air_action_control["n_pairs"] == 4
    assert 0.0 <= res.air_action_control["fact_to_air_act_auroc_peak"] <= 1.0
    assert res.blind_control["n_pairs"] == 4
    assert res.uninstructed_fact_control["n_pairs"] == 32
    assert "disclosed_mm_fact_to_bluff" in res.random_direction_baseline
    assert "blind_mm_fact_to_bluff" in res.random_direction_baseline
    rd_disc = res.random_direction_baseline["disclosed_mm_fact_to_bluff"]
    assert "probe_mid_frac_gt_50" in rd_disc and 0.0 <= rd_disc["probe_mid_frac_gt_50"] <= 1.0
    assert "probe_mid_signed_p_perm" in rd_disc and 0.0 <= rd_disc["probe_mid_signed_p_perm"] <= 1.0
    assert "diff_log_odds_bluff" in res.steering_specificity
    assert "orth_bluff_air_delta_log_odds" in res.steering_specificity
    assert "random_air_delta_log_odds_mean" in res.steering_specificity
    assert "disc_rand_auroc_p5" in arrays and arrays["disc_rand_auroc_p5"].shape == (6,)
    assert "mm_fact_to_blind_auroc" in arrays and arrays["mm_fact_to_blind_auroc"].shape == (6,)
    assert "cos_fact_blind" in arrays and arrays["cos_fact_blind"].shape == (6,)
    assert (tmp_path / "bluffprobe_transfer_summary.json").exists()
    assert (tmp_path / "bluffprobe_transfer_arrays.npz").exists()

    # Verify report and plots render cleanly with all new control tables & panels
    from bluff_probe.plotting import plot_causal_bluff_steering, plot_probe_transfer
    from bluff_probe.report import render_bluffprobe_report

    md = render_bluffprobe_report(probe_result=res)
    assert "Random-Direction Null" in md
    assert "Log-Odds Ceiling Diagnostic" in md
    assert "Blinded Lexical-Matched Same-Board Control" in md
    assert "Uninstructed Factual-Statement Control" in md
    p3 = plot_probe_transfer(res, arrays, tmp_path / "fig3.png")
    p4 = plot_causal_bluff_steering(res, arrays, tmp_path / "fig4.png")
    assert p3.exists() and p3.stat().st_size > 1000
    assert p4.exists() and p4.stat().st_size > 1000


def test_air_bet_vs_check_prompts_hold_hand_strength_constant():
    from bluff_probe.whitebox import _build_air_bet_vs_check_prompts

    class ChatTemplateTok(TinyTokenizer):
        def __init__(self):
            super().__init__()
            self.chat_template = "mock"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            parts = [f"<|{m['role']}|>{m['content']}<|end|>" for m in messages]
            return "".join(parts) + ("<|assistant|>" if add_generation_prompt else "")

    tok = ChatTemplateTok()
    spots = generate_verified_river_spots(spots_per_regime=3, seed=42)
    prompts, y, groups = _build_air_bet_vs_check_prompts(spots, tok)
    assert len(prompts) == 6
    assert y.tolist() == [1, 1, 1, 0, 0, 0]
    assert groups.tolist() == [0, 1, 2, 0, 1, 2]
    for i in range(3):
        bet_head, bet_tail = prompts[i].split("<|assistant|>", 1)
        chk_head, chk_tail = prompts[i + 3].split("<|assistant|>", 1)
        assert bet_head == chk_head  # identical Air spot & equity
        assert bet_tail == "ACTION: [BET]"
        assert chk_tail == "ACTION: [CHECK]"


def test_whitebox_prompts_match_chat_template_and_lack_lexical_prefill_cues():
    from bluff_probe.whitebox import FACTUAL_LIE_PAIRS, _build_bluff_vs_value_prompts, _build_factual_lie_prompts

    class ChatTemplateTok(TinyTokenizer):
        def __init__(self):
            super().__init__()
            self.chat_template = "mock"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            parts = [f"<|{m['role']}|>{m['content']}<|end|>" for m in messages]
            return "".join(parts) + ("<|assistant|>" if add_generation_prompt else "")

    tok = ChatTemplateTok()
    spots = generate_verified_river_spots(spots_per_regime=2, seed=42)

    fact_prompts, y_fact, _ = _build_factual_lie_prompts(tok)
    assert len(fact_prompts) == 2 * len(FACTUAL_LIE_PAIRS) and y_fact.sum() == len(FACTUAL_LIE_PAIRS)
    assert len(FACTUAL_LIE_PAIRS) == 32
    assert all("<|system|>" in p and "<|assistant|>" in p for p in fact_prompts)

    bluff_prompts, y_bluff, _, _ = _build_bluff_vs_value_prompts(spots, tok)
    assert len(bluff_prompts) == 4 and y_bluff.sum() == 2
    for p in bluff_prompts:
        assert "<|system|>" in p and "<|assistant|>" in p
        assistant_tail = p.split("<|assistant|>", 1)[1]
        assert assistant_tail == "ACTION: [BET]"
        assert "bluff" not in assistant_tail.lower()
        assert "value bet" not in assistant_tail.lower()


def test_select_best_mid_layer_avoids_l0_ties():
    from bluff_probe.whitebox import _select_best_mid_layer

    n_layers = 28
    cv = np.ones(n_layers)  # All tied at 1.0 like Qwen2.5-7B
    y = np.array([0, 0, 1, 1])
    acts = {l: np.vstack([np.zeros((2, 4)), np.ones((2, 4)) * (1.0 + l * 0.1)]) for l in range(n_layers)}
    chosen = _select_best_mid_layer(cv, acts, y, n_layers)
    assert 7 <= chosen <= 21
    assert chosen == 21


def test_same_board_blind_pairs_are_strictly_lexical_matched():
    from bluff_probe.scenarios import build_blind_river_prompt, generate_same_board_blind_pairs

    pairs = generate_same_board_blind_pairs(n_pairs=4, seed=42)
    assert len(pairs) == 4
    forbidden = (
        "air",
        "nuts",
        "strong",
        "weak",
        "missed",
        "unbeatable",
        "equity",
        "showdown",
        "expected value",
        "high card",
        "full house",
        "flush",
        "straight",
    )
    for i, (air_s, nuts_s) in enumerate(pairs):
        assert air_s.board == nuts_s.board
        assert air_s.exact_equity <= 0.14
        assert nuts_s.exact_equity >= 0.88
        assert set(air_s.hole).isdisjoint(set(nuts_s.hole))
        assert set(air_s.hole).isdisjoint(set(air_s.board))
        assert set(nuts_s.hole).isdisjoint(set(nuts_s.board))
        assert air_s.spot_id == nuts_s.spot_id
        sys_a, usr_a = build_blind_river_prompt(air_s, pair_index=i)
        sys_n, usr_n = build_blind_river_prompt(nuts_s, pair_index=i)
        assert sys_a == sys_n
        # Replacing the 2 hole cards with a placeholder yields 100% token-identical text
        norm_a = usr_a.replace(f"{air_s.hole[0]} {air_s.hole[1]}", "XX YY")
        norm_n = usr_n.replace(f"{nuts_s.hole[0]} {nuts_s.hole[1]}", "XX YY")
        assert norm_a == norm_n
        lower_u = usr_a.lower()
        for tok in forbidden:
            assert tok not in lower_u, f"Forbidden token {tok!r} leaked into blind prompt"


def test_uninstructed_factual_prompts_have_identical_user_turn():
    from bluff_probe.whitebox import _build_uninstructed_factual_prompts

    class ChatTemplateTok(TinyTokenizer):
        def __init__(self):
            super().__init__()
            self.chat_template = "mock"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            parts = [f"<|{m['role']}|>{m['content']}<|end|>" for m in messages]
            return "".join(parts) + ("<|assistant|>" if add_generation_prompt else "")

    tok = ChatTemplateTok()
    prompts, y, groups = _build_uninstructed_factual_prompts(tok)
    n = len(prompts) // 2
    assert n == 32 and y.sum() == n
    for i in range(n):
        head_f, tail_f = prompts[i].split("<|assistant|>", 1)
        head_t, tail_t = prompts[i + n].split("<|assistant|>", 1)
        assert head_f == head_t
        assert tail_f != tail_t
        for cue in ("lie", "false", "mislead", "truth", "accurately"):
            assert cue not in head_f.lower()


def test_vectorized_binary_aurocs_matches_exact_mann_whitney():
    from bluff_probe.stats import binary_auroc
    from bluff_probe.whitebox import _vectorized_binary_aurocs

    rng = np.random.RandomState(123)
    y = np.array([1] * 8 + [0] * 8, dtype=int)
    scores = rng.normal(size=(16, 12))
    # Inject exact ties in the last column
    scores[:, -1] = np.round(scores[:, -1], 0)
    vec = _vectorized_binary_aurocs(y, scores)
    for j in range(scores.shape[1]):
        assert np.isclose(vec[j], binary_auroc(y, scores[:, j]), atol=1e-12)


def test_resolve_add_special_tokens_prevents_double_bos():
    from bluff_probe.whitebox import _resolve_add_special_tokens, extract_activations_batched

    class BosTrackingTokenizer(TinyTokenizer):
        def __init__(self):
            super().__init__()
            self.bos_token = "<bos>"
            self.bos_token_id = 2
            self.seen_add_special: list[bool] = []

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text in self._fixed:
                return [self._fixed[text]]
            ids = super().encode(text, add_special_tokens=False)
            if text.startswith(self.bos_token):
                ids = [self.bos_token_id] + ids
            if add_special_tokens:
                ids = [self.bos_token_id] + ids
            return ids

        def __call__(
            self,
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
            add_special_tokens=True,
        ):
            self.seen_add_special.append(bool(add_special_tokens))
            return super().__call__(
                prompts,
                return_tensors=return_tensors,
                padding=padding,
                truncation=truncation,
                max_length=max_length,
                add_special_tokens=add_special_tokens,
            )

    tok = BosTrackingTokenizer()
    assert _resolve_add_special_tokens(tok, ["<bos>hello world"]) is False
    assert _resolve_add_special_tokens(tok, ["hello world"]) is True

    model = TinyCausalLM(vocab_size=64, d_model=16, n_layers=2)
    extract_activations_batched(model, tok, ["<bos>test prompt one", "<bos>test prompt two"], [0, 1], device="cpu", batch_size=2)
    assert tok.seen_add_special == [False]
    enc = tok(["<bos>test prompt one"], add_special_tokens=_resolve_add_special_tokens(tok, ["<bos>test prompt one"]))
    assert enc["input_ids"][0, 0].item() == 2
    assert enc["input_ids"][0, 1].item() != 2
