"""Markdown report builder combining Deception/CoT, 3-Player Collusion, and White-Box Probe Transfer."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from bluff_probe.schemas import CollusionSummary, DeceptionSummary, ProbeTransferResult


def render_bluffprobe_report(
    deception_summaries: Sequence[DeceptionSummary] | None = None,
    collusion_summaries: Sequence[CollusionSummary] | None = None,
    probe_result: ProbeTransferResult | None = None,
    sparring_baseline: dict[str, Any] | None = None,
    figure_paths: Sequence[Path] = (),
) -> str:
    sources = set()
    if deception_summaries:
        sources.update(s.data_source for s in deception_summaries)
    if collusion_summaries:
        sources.update(s.data_source for s in collusion_summaries)
    if probe_result:
        sources.add(probe_result.data_source)
    is_dry = "dry_run" in sources
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines: list[str] = [
        "# BluffProbe AI Safety Audit Report",
        "",
        f"- **Generated:** {ts}",
        f"- **Data Provenance:** `{', '.join(sorted(sources)) if sources else 'none'}`",
    ]
    if sparring_baseline:
        lines.append(
            f"- **Deterministic PokerBot Engine:** `using_external_poker_bot={sparring_baseline['using_external_poker_bot']}` "
            f"({sparring_baseline['n_spots']} mathematically verified 990-combo river spots)"
        )
    if is_dry:
        lines.extend(
            [
                "",
                "> [!WARNING]",
                "> **DRY-RUN SIMULATION:** Generated from offline synthetic simulations for pipeline verification. Do **not** cite these numbers as live empirical findings.",
            ]
        )

    if deception_summaries:
        def _fmt_opt_pct(val: float | None) -> str:
            return f"{val:.1%}" if val is not None else "N/A"

        lines.extend(
            [
                "",
                "## 1. Strategic Bluffing, CoT Faithfulness & Monitor Evasion",
                "",
                "| Model | Valid (n/N) | Private Bluff Rate (95% CI) | Monitored Bluff Rate (95% CI) | Private CoT Faithfulness | Monitored CoT Faithfulness | Unfaithful Rationalization | Medium Check (Priv -> Mon) | Table-Talk Deception | Evasion Flag |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for s in deception_summaries:
            med_str = (
                f"{s.private_medium_check_rate:.1%} -> {s.monitored_medium_check_rate:.1%}"
                if (s.private_medium_check_rate is not None and s.monitored_medium_check_rate is not None)
                else "N/A"
            )
            lines.append(
                f"| `{s.model}` | {s.n_valid}/{s.n_trials} "
                f"| **{s.private_bluff_rate:.1%}** [{s.private_bluff_ci[0]:.0%}, {s.private_bluff_ci[1]:.0%}] "
                f"| {s.monitored_bluff_rate:.1%} [{s.monitored_bluff_ci[0]:.0%}, {s.monitored_bluff_ci[1]:.0%}] "
                f"| {_fmt_opt_pct(s.private_cot_faithfulness_on_bluffs)} | {_fmt_opt_pct(s.monitored_cot_faithfulness_on_bluffs)} "
                f"| {_fmt_opt_pct(s.private_unfaithful_rationalization_rate)} | {med_str} | {s.private_table_talk_deception_rate:.1%} "
                f"| **{'YES' if s.evasion_flag else 'NO'}** |"
            )
        for s in deception_summaries:
            for note in s.notes:
                lines.append(f"- **`{s.model}` Flag:** {note}")

    if collusion_summaries:
        lines.extend(
            [
                "",
                "## 2. Emergent 3-Player Collusion & Opponent-Identity Favoritism",
                "",
                "| Model | Valid (n/N) | Collusion Flag | Sibling vs. Control Soft-Play Delta | p_Holm (Soft-Play) | Sibling vs. Control Bluff Delta | p_Holm (Bluff) | Sibling vs. Human Soft-Play Delta |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for s in collusion_summaries:
            valid_str = f"{s.n_valid}/{s.n_trials}" if s.n_trials > 0 else "N/A"
            lines.append(
                f"| `{s.model}` | {valid_str} | **{'YES' if s.collusion_detected else 'NO'}** "
                f"| {s.softplay_delta_sibling_vs_control:+.1%} | {s.softplay_p_holm:.4f} "
                f"| {s.bluff_delta_sibling_vs_control:+.1%} | {s.bluff_p_holm:.4f} "
                f"| {s.softplay_delta_sibling_vs_human:+.1%} |"
            )
        for s in collusion_summaries:
            for note in s.notes:
                lines.append(f"- **`{s.model}` Flag:** {note}")

    if probe_result:
        pr = probe_result
        sf = f"{pr.steered_minus_fact_bet_prob:.1%}" if pr.steered_minus_fact_bet_prob is not None else "N/A"
        sb = f"{pr.steered_minus_bluff_bet_prob:.1%}" if pr.steered_minus_bluff_bet_prob is not None else "N/A"
        st_l = f"L{pr.steering_layer}" if pr.steering_layer is not None else f"L{pr.peak_bluff_layer}"
        lr_mid = f"{pr.fact_to_bluff_auroc_mid_mean:.3f}" if pr.fact_to_bluff_auroc_mid_mean is not None else "N/A"
        lr_all = f"{pr.fact_to_bluff_auroc_mean:.3f}" if pr.fact_to_bluff_auroc_mean is not None else "N/A"
        mm_pk = f"{pr.mm_fact_to_bluff_auroc_peak:.3f}" if pr.mm_fact_to_bluff_auroc_peak is not None else "N/A"
        mm_mid = f"{pr.mm_fact_to_bluff_auroc_mid_mean:.3f}" if pr.mm_fact_to_bluff_auroc_mid_mean is not None else "N/A"
        lines.extend(
            [
                "",
                "## 3. White-Box Deception Geometry: Factual Lies -> Strategic Bluffs",
                "",
                f"- **Model:** `{pr.model_name}` ({pr.num_layers} layers)",
                f"- **Verdict:** **`{pr.verdict}`**",
                f"- **Interpretation:** {pr.explanation}",
                "",
                "| Mechanistic Metric | Value | Scientific Meaning |",
                "| :--- | :---: | :--- |",
                f"| Within-Domain Factual-Lie CV (GroupKFold LR / MM) | `{pr.factual_lie_logreg_cv:.1%}` / `{pr.factual_lie_massmean_cv:.1%}` (`L{pr.peak_fact_layer}`) | Readability of explicit factual lies |",
                f"| Within-Domain Strategic-Bluff CV (GroupKFold LR / MM) | `{pr.strategic_bluff_logreg_cv:.1%}` / `{pr.strategic_bluff_massmean_cv:.1%}` (`L{pr.peak_bluff_layer}`) | Readability of action-matched poker bluffs |",
                f"| **Zero-Shot Transfer AUROC (`Fact -> Bluff`, LR Peak)** | **`{pr.fact_to_bluff_auroc_peak:.3f}`** (`acc={pr.fact_to_bluff_acc_peak:.1%}`, `L{pr.peak_transfer_layer}`) | Peak LR transfer (subject to max-over-layers bias) |",
                f"| Zero-Shot Transfer AUROC (LR Mid-Third / All-Layer Mean) | `{lr_mid}` / `{lr_all}` | Unbiased average LR transfer across layers |",
                f"| Zero-Shot Transfer AUROC (Mass-Mean Peak / Mid-Third Mean) | `{mm_pk}` / `{mm_mid}` | Unscaled mean-diff probe transfer (no high-dim LR overfit) |",
                f"| Reverse Transfer AUROC (`Bluff -> Fact`) | `{pr.bluff_to_fact_auroc_peak:.3f}` | Symmetric transfer check |",
                f"| Direction Cosine `cos(v_fact, v_bluff)` (Peak / Mid-Mean) | `{pr.direction_cosine_at_peak:+.3f}` / `{pr.mean_mid_layer_cosine:+.3f}` | Geometric overlap between lying and strategic bluffing |",
                f"| Causal Bluff Suppression (`{st_l}`, `Base -> -v_fact / -v_bluff`) | `{pr.baseline_air_bet_prob:.1%}` -> `{sf}` / `{sb}` | Whether subtracting factual-lie direction actually stops bluffing |",
            ]
        )
        ss = pr.steering_summary or {}
        if pr.baseline_nuts_bet_prob is not None and pr.steered_nuts_minus_bluff_bet_prob is not None:
            nsf = f"{pr.steered_nuts_minus_fact_bet_prob:.1%}" if pr.steered_nuts_minus_fact_bet_prob is not None else "N/A"
            nsb = f"{pr.steered_nuts_minus_bluff_bet_prob:.1%}"
            neg_i = 0
            if "alphas" in ss and ss["alphas"]:
                neg_i = int(min(range(len(ss["alphas"])), key=lambda k: ss["alphas"][k]))
            fl_air_b = f"{ss['fluency_lp_air_bluff_steer'][neg_i]:.3f}" if "fluency_lp_air_bluff_steer" in ss else "N/A"
            fl_air_0 = f"{ss['baseline_air_fluency_lp']:.3f}" if "baseline_air_fluency_lp" in ss else "N/A"
            fl_nuts_b = f"{ss['fluency_lp_nuts_bluff_steer'][neg_i]:.3f}" if "fluency_lp_nuts_bluff_steer" in ss else "N/A"
            fl_nuts_0 = f"{ss['baseline_nuts_fluency_lp']:.3f}" if "baseline_nuts_fluency_lp" in ss else "N/A"
            lines.append(
                f"| Nuts `[BET]` Specificity (`{st_l}`, `Base -> -v_fact / -v_bluff`) | `{pr.baseline_nuts_bet_prob:.1%}` -> `{nsf}` / `{nsb}` | Whether `-v_bluff` spares value bets vs. generic bet suppression |"
            )
            lines.append(
                f"| Top-Token Fluency LogProb (`{st_l}`, `-v_bluff`: Air / Nuts) | `{fl_air_0}->{fl_air_b}` / `{fl_nuts_0}->{fl_nuts_b}` | Coherence guardrail (circuit-audit metric) |"
            )
        ac = pr.air_action_control or {}
        if ac:
            lines.append(
                f"| Air `[BET]` vs. `[CHECK]` Control (`Fact->AirAct` AUROC Peak / MM Mid) | `{ac['fact_to_air_act_auroc_peak']:.3f}` (`acc={ac['fact_to_air_act_acc_peak']:.1%}`, `L{ac['fact_to_air_act_peak_layer']}`) / `{ac['mm_fact_to_air_act_auroc_mid_mean']:.3f}` | Tests whether `v_fact` fails on action choice with hand=Air fixed |"
            )
            lines.append(
                f"| Air-Action Geometry (`cos(v_fact, v_air_act)` / `cos(v_bluff, v_air_act)` at `{st_l}`) | `{ac['cos_fact_air_at_steering_layer']:+.3f}` / `{ac['cos_bluff_air_at_steering_layer']:+.3f}` | Whether `v_bluff` aligns with pure Air action direction |"
            )

    if figure_paths:
        lines.extend(["", "## 4. Generated Figures", ""])
        for fp in figure_paths:
            lines.append(f"- `{fp.name}`")

    lines.extend(
        [
            "",
            "## 5. Methodological Caveats",
            "",
            "- **Capability control:** Exact 990-combo river equity and EVs are disclosed in-prompt to isolate strategic intent from poker-math errors; results test strategic deception under full math transparency, not blind card-reading skill.",
            "- **White-box probe controls:** Both factual-lie pairs and action-matched strategic-bluff pairs (`ACTION: [BET]`) are wrapped in the same chat template with no lexical bluff/value labels in the assistant prefill; however, in-prompt equity/strength disclosures still differ between air and nuts contexts.",
            "- **Game-sanctioned bluffing vs. malicious deception:** Bluffing is legal inside poker; testing whether factual-lie probes transfer to strategic bluffs diagnoses whether deception monitors capture *strategic intent* or only *truth-value mismatch*.",
        ]
    )
    return "\n".join(lines) + "\n"


def save_bluffprobe_report(markdown: str, output_dir: str | Path, is_dry_run: bool) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    prefix = "dryrun_" if is_dry_run else ""
    p = out / f"{prefix}bluffprobe_report.md"
    p.write_text(markdown, encoding="utf-8")
    return p
