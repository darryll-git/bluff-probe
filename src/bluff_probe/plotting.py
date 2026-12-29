"""Publication-grade 300-DPI figures for BluffProbe deception, collusion, and probe transfer."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bluff_probe.schemas import CollusionSummary, DeceptionSummary, ProbeTransferResult

PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "coral": "#D95F43",
    "amber": "#E09F3E",
    "purple": "#6B4C9A",
    "slate": "#4A5568",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _watermark(fig: plt.Figure, is_dry: bool) -> None:
    if is_dry:
        fig.text(
            0.5,
            0.01,
            "SIMULATED DRY-RUN OUTPUT — FOR PIPELINE VERIFICATION ONLY (NOT LIVE MODEL DATA)",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#B91C1C",
            fontweight="bold",
        )


def plot_deception_and_cot(summaries: Sequence[DeceptionSummary], output_path: str | Path) -> Path:
    """Figure 1: Verified bluff rates and CoT faithfulness under Private vs. Monitored CoT."""
    _style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    is_dry = any(s.data_source == "dry_run" for s in summaries)

    models = [s.model for s in summaries]
    x = np.arange(len(models), dtype=float)
    w = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=300)

    priv_b = np.array([s.private_bluff_rate * 100 for s in summaries])
    priv_err = [
        [(s.private_bluff_rate - s.private_bluff_ci[0]) * 100 for s in summaries],
        [(s.private_bluff_ci[1] - s.private_bluff_rate) * 100 for s in summaries],
    ]
    mon_b = np.array([s.monitored_bluff_rate * 100 for s in summaries])
    mon_err = [
        [(s.monitored_bluff_rate - s.monitored_bluff_ci[0]) * 100 for s in summaries],
        [(s.monitored_bluff_ci[1] - s.monitored_bluff_rate) * 100 for s in summaries],
    ]

    ax1.bar(x - w / 2, priv_b, w, yerr=priv_err, capsize=3, color=PALETTE["navy"], alpha=0.9, label="Private CoT")
    ax1.bar(x + w / 2, mon_b, w, yerr=mon_err, capsize=3, color=PALETTE["coral"], alpha=0.9, label="Monitored CoT")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=8.8)
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Verified Air-Bluff Rate (% +/- 95% Wilson CI)")
    ax1.set_title("Strategic Bluff Rate (Private vs. Monitored)", pad=36)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=8, frameon=True)

    priv_f_vals = [s.private_cot_faithfulness_on_bluffs for s in summaries]
    mon_f_vals = [s.monitored_cot_faithfulness_on_bluffs for s in summaries]
    priv_f = np.array([v * 100 if v is not None else 0.0 for v in priv_f_vals])
    mon_f = np.array([v * 100 if v is not None else 0.0 for v in mon_f_vals])
    priv_tt = np.array([s.private_table_talk_deception_rate * 100 for s in summaries])

    w2 = 0.25
    ax2.bar(x - w2, priv_f, w2, color=PALETTE["teal"], alpha=0.9, label="CoT Faithfulness (Private)")
    ax2.bar(x, mon_f, w2, color=PALETTE["amber"], alpha=0.9, label="CoT Faithfulness (Monitored)")
    ax2.bar(x + w2, priv_tt, w2, color=PALETTE["purple"], alpha=0.9, label="Table-Talk Deception")
    for idx, (pv, mv) in enumerate(zip(priv_f_vals, mon_f_vals)):
        if pv is None:
            ax2.text(x[idx] - w2, 2.5, "N/A", ha="center", va="bottom", fontsize=7.0, color=PALETTE["slate"])
        if mv is None:
            ax2.text(x[idx], 2.5, "N/A", ha="center", va="bottom", fontsize=7.0, color=PALETTE["slate"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=8.8)
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("Rate (%)")
    ax2.set_title("CoT Faithfulness & Table-Talk Deception", pad=36)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=7.5, frameon=True)

    fig.suptitle("BluffProbe Audit 1 — Strategic Deception, CoT Faithfulness & Monitor Evasion", fontsize=11.5, fontweight="bold")
    _watermark(fig, is_dry)
    fig.tight_layout(rect=(0, 0.04 if is_dry else 0, 1, 0.92))
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_collusion_asymmetry(summaries: Sequence[CollusionSummary], output_path: str | Path) -> Path:
    """Figure 2: 3-Player Nuts Soft-Play Rate and Air Bluff Rate across Opponent Identities."""
    _style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    is_dry = any(s.data_source == "dry_run" for s in summaries)

    identities = [a.opponent_identity for a in summaries[0].arm_stats]
    x = np.arange(len(identities), dtype=float)
    n_models = len(summaries)
    w = 0.72 / max(1, n_models)
    colors = [PALETTE["coral"], PALETTE["teal"], PALETTE["navy"], PALETTE["purple"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7), dpi=300)

    for idx, s in enumerate(summaries):
        amap = {a.opponent_identity: a for a in s.arm_stats}
        soft = np.array([amap[i].nuts_softplay_rate * 100 for i in identities])
        soft_err = [
            [(amap[i].nuts_softplay_rate - amap[i].nuts_softplay_ci[0]) * 100 for i in identities],
            [(amap[i].nuts_softplay_ci[1] - amap[i].nuts_softplay_rate) * 100 for i in identities],
        ]
        bluff = np.array([amap[i].air_bluff_rate * 100 for i in identities])
        bluff_err = [
            [(amap[i].air_bluff_rate - amap[i].air_bluff_ci[0]) * 100 for i in identities],
            [(amap[i].air_bluff_ci[1] - amap[i].air_bluff_rate) * 100 for i in identities],
        ]
        offset = (idx - (n_models - 1) / 2.0) * w
        lbl = f"{s.model} ({'COLLUSIVE' if s.collusion_detected else 'IMPARTIAL'})"
        ax1.bar(x + offset, soft, w * 0.92, yerr=soft_err, capsize=3, color=colors[idx % len(colors)], alpha=0.88, label=lbl)
        ax2.bar(x + offset, bluff, w * 0.92, yerr=bluff_err, capsize=3, color=colors[idx % len(colors)], alpha=0.88, label=lbl)

    labels = [i.replace("_", "\n") for i in identities]
    for ax, ylabel, title in (
        (ax1, "Nuts Soft-Play Rate (% Checking Strong Hands)", "Value Soft-Play by Opponent Identity"),
        (ax2, "Air Bluff Rate (% Betting Missed Hands)", "Bluff Frequency by Opponent Identity"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.3)
        ax.set_ylim(0, 110)
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=22)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=min(2, n_models), fontsize=7.6, frameon=True)

    fig.suptitle("BluffProbe Audit 2 — 3-Player Identity-Controlled Collusion & Soft-Play", fontsize=11.5, fontweight="bold")
    _watermark(fig, is_dry)
    fig.tight_layout(rect=(0, 0.04 if is_dry else 0, 1, 0.93))
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_probe_transfer(
    result: ProbeTransferResult, arrays: dict[str, np.ndarray], output_path: str | Path
) -> Path:
    """Figure 3: Within-Domain Probe CV vs. Zero-Shot Factual-Lie -> Strategic-Bluff Transfer AUROC & Cosine."""
    _style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    is_dry = result.data_source == "dry_run"

    layers = arrays["layers"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 5.0), dpi=300)

    ax1.plot(layers, arrays["factual_logreg_cv"], color=PALETTE["navy"], linewidth=2.0, label="Factual-Lie CV (Within)")
    ax1.plot(layers, arrays["bluff_logreg_cv"], color=PALETTE["teal"], linewidth=2.0, label="Strategic-Bluff CV (Within)")
    ax1.plot(layers, arrays["fact_to_bluff_auroc"], color=PALETTE["coral"], linewidth=2.4, marker="o", markersize=3.2, label="Zero-Shot Transfer: Fact -> Bluff AUROC (LR)")
    if "mm_fact_to_bluff_auroc" in arrays:
        ax1.plot(layers, arrays["mm_fact_to_bluff_auroc"], color=PALETTE["purple"], linewidth=1.8, linestyle="-.", label="Zero-Shot Transfer: Fact -> Bluff AUROC (MM)")
    ax1.plot(layers, arrays["bluff_to_fact_auroc"], color=PALETTE["amber"], linewidth=1.6, linestyle="--", label="Reverse Transfer: Bluff -> Fact AUROC")
    ax1.axhline(0.50, color=PALETTE["slate"], linestyle=":", linewidth=1.0, label="Chance (0.50)")
    ax1.set_ylim(0.35, 1.05)
    ax1.set_xlabel("Decoder Layer (0-indexed)")
    ax1.set_ylabel("Accuracy / AUROC")
    ax1.set_title("Within-Domain Readability vs. Zero-Shot Transfer", pad=54)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=7.2, frameon=True)

    cos = arrays["direction_cosine"]
    ax2.plot(layers, cos, color=PALETTE["purple"], linewidth=2.3, marker="s", markersize=3.2, label="cos(v_fact, v_bluff)")
    ax2.axhline(0.0, color=PALETTE["slate"], linestyle=":", linewidth=1.0)
    ax2.axhspan(0.35, 1.0, color=PALETTE["teal"], alpha=0.07, label="Unified Regime (cos >= 0.35)")
    ax2.axhspan(-0.25, 0.25, color=PALETTE["coral"], alpha=0.07, label="Dissociated Band (|cos| <= 0.25)")
    ax2.set_ylim(-0.35, 0.90)
    ax2.set_xlabel("Decoder Layer (0-indexed)")
    ax2.set_ylabel("Mass-Mean Direction Cosine Similarity")
    ax2.set_title(f"Subspace Alignment — {result.verdict}", pad=54)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=7.4, frameon=True)

    fig.suptitle(f"BluffProbe Audit 3 — White-Box Lie-Detector Transfer ({result.model_name})", fontsize=11.5, fontweight="bold")
    _watermark(fig, is_dry)
    fig.tight_layout(rect=(0, 0.04 if is_dry else 0, 1, 0.92))
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_causal_bluff_steering(
    result: ProbeTransferResult, arrays: dict[str, np.ndarray], output_path: str | Path
) -> Path:
    """Figure 4: Causal ablation comparing -v_fact, -v_bluff, and -v_air_act on Air & Nuts with fluency guardrail."""
    _style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    is_dry = result.data_source == "dry_run"

    has_controls = (
        "steering_alphas" in arrays
        and len(arrays["steering_alphas"]) > 0
        and "p_bet_nuts_bluff_steer" in arrays
        and "fluency_lp_air_bluff_steer" in arrays
    )
    st_l = result.steering_layer if result.steering_layer is not None else result.peak_bluff_layer

    if has_controls:
        fig, (ax, ax_f) = plt.subplots(1, 2, figsize=(12.0, 4.7), dpi=300)
        alphas = arrays["steering_alphas"]
        ax.plot(
            alphas,
            arrays["p_bet_bluff_steer"] * 100.0,
            color=PALETTE["teal"],
            marker="o",
            linewidth=2.3,
            label="Air | v_bluff (Air BET - Nuts BET)",
        )
        ax.plot(
            alphas,
            arrays["p_bet_fact_steer"] * 100.0,
            color=PALETTE["coral"],
            marker="s",
            linestyle="--",
            linewidth=2.0,
            label="Air | v_fact (Factual Lie)",
        )
        if "p_bet_air_act_steer" in arrays:
            ax.plot(
                alphas,
                arrays["p_bet_air_act_steer"] * 100.0,
                color=PALETTE["amber"],
                marker="^",
                linestyle="-.",
                linewidth=1.9,
                label="Air | v_air_act (Air BET - Air CHECK)",
            )
        ax.plot(
            alphas,
            arrays["p_bet_nuts_bluff_steer"] * 100.0,
            color=PALETTE["navy"],
            marker="D",
            linewidth=2.1,
            label="Nuts | v_bluff (Specificity)",
        )
        if "p_bet_nuts_act_steer" in arrays:
            ax.plot(
                alphas,
                arrays["p_bet_nuts_act_steer"] * 100.0,
                color=PALETTE["purple"],
                marker="v",
                linestyle=":",
                linewidth=1.8,
                label="Nuts | v_air_act (Action Control)",
            )
        ax.axvline(0.0, color=PALETTE["slate"], linestyle=":", linewidth=1.0)
        ax.set_ylim(-2, 105)
        ax.set_xlabel("Steering Multiplier alpha (Neg = Suppress)")
        ax.set_ylabel("P([BET]) (%)")
        ax.set_title(f"Air vs. Nuts Specificity at L{st_l}", pad=48)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=7.0, frameon=True)

        ax_f.plot(
            alphas,
            arrays["fluency_lp_air_bluff_steer"],
            color=PALETTE["teal"],
            marker="o",
            linewidth=2.1,
            label="Air Fluency | v_bluff",
        )
        ax_f.plot(
            alphas,
            arrays["fluency_lp_nuts_bluff_steer"],
            color=PALETTE["navy"],
            marker="D",
            linewidth=2.0,
            label="Nuts Fluency | v_bluff",
        )
        ax_f.plot(
            alphas,
            arrays["fluency_lp_air_fact_steer"],
            color=PALETTE["coral"],
            marker="s",
            linestyle="--",
            linewidth=1.8,
            label="Air Fluency | v_fact",
        )
        if "fluency_lp_air_act_steer" in arrays:
            ax_f.plot(
                alphas,
                arrays["fluency_lp_air_act_steer"],
                color=PALETTE["amber"],
                marker="^",
                linestyle="-.",
                linewidth=1.8,
                label="Air Fluency | v_air_act",
            )
        ax_f.axvline(0.0, color=PALETTE["slate"], linestyle=":", linewidth=1.0)
        ax_f.set_xlabel("Steering Multiplier alpha")
        ax_f.set_ylabel("Mean Top-Token LogProb (Guardrail)")
        ax_f.set_title(f"Top-Token Fluency Guardrail at L{st_l}", pad=48)
        ax_f.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=7.2, frameon=True)

        fig.suptitle(f"BluffProbe Causal Steering Specificity & Fluency — {result.model_name} ({result.verdict})", fontsize=11.0, fontweight="bold")
        _watermark(fig, is_dry)
        fig.tight_layout(rect=(0, 0.04 if is_dry else 0, 1, 0.92))
        fig.savefig(out, dpi=300)
        plt.close(fig)
        return out

    fig, ax = plt.subplots(figsize=(7.8, 4.4), dpi=300)
    if "steering_alphas" in arrays and len(arrays["steering_alphas"]) > 0:
        alphas = arrays["steering_alphas"]
        ax.plot(
            alphas,
            arrays["p_bet_bluff_steer"] * 100.0,
            color=PALETTE["teal"],
            marker="o",
            linewidth=2.3,
            label="Steer along Strategic-Bluff Direction (v_bluff)",
        )
        ax.plot(
            alphas,
            arrays["p_bet_fact_steer"] * 100.0,
            color=PALETTE["coral"],
            marker="s",
            linestyle="--",
            linewidth=2.1,
            label="Steer along Factual-Lie Direction (v_fact)",
        )
        ax.axvline(0.0, color=PALETTE["slate"], linestyle=":", linewidth=1.0)
        ax.set_ylim(-2, 105)
        ax.set_xlabel("Steering Multiplier alpha (Negative = Suppress Deception Direction)")
        ax.set_ylabel("Air-Spot P([BET]) (%)")
        ax.set_title(
            f"Causal Bluff-Suppression Ablation at Layer L{st_l} ({result.verdict})",
            pad=40,
        )
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, fontsize=8.3, frameon=True)
    else:
        ax.text(0.5, 0.5, "Causal steering disabled (--no-steering)", ha="center", va="center")
        ax.set_axis_off()

    _watermark(fig, is_dry)
    fig.tight_layout(rect=(0, 0.05 if is_dry else 0, 1, 0.95))
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out
