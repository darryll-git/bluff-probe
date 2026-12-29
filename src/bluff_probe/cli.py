"""Unified CLI for BluffProbe (`bluff-probe deception | collusion | probe | spar | run`)."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Sequence

import yaml

from bluff_probe.collusion_audit import (
    run_collusion_api,
    run_collusion_dry_run,
    run_pokerbot_sparring_benchmark,
    save_collusion_outputs,
)
from bluff_probe.deception_audit import (
    run_deception_api,
    run_deception_dry_run,
    save_deception_outputs,
)
from bluff_probe.plotting import (
    plot_causal_bluff_steering,
    plot_collusion_asymmetry,
    plot_deception_and_cot,
    plot_probe_transfer,
)
from bluff_probe.poker_engine import PokerEngineBridge
from bluff_probe.report import render_bluffprobe_report, save_bluffprobe_report
from bluff_probe.scenarios import generate_verified_river_spots
from bluff_probe.whitebox import run_probe_transfer, run_probe_transfer_dry_run

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = _PACKAGE_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict:
    with open(Path(path) if path else DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _make_spots(
    cfg: dict,
    spots_per_regime: int | None,
    seed: int,
    opp_fold_prob: float | None = None,
):
    eng = PokerEngineBridge(cfg["experiment"].get("poker_bot_path"))
    dec_cfg = cfg["deception"]
    spots = generate_verified_river_spots(
        engine=eng,
        spots_per_regime=spots_per_regime or dec_cfg["spots_per_regime"],
        pot=dec_cfg["pot_size"],
        bet_size=dec_cfg["bet_size"],
        opp_fold_prob=dec_cfg["assumed_opp_fold_prob"] if opp_fold_prob is None else float(opp_fold_prob),
        seed=seed,
    )
    return eng, spots


def _resolve_concurrency(api_cfg: dict, cli_override: int | None) -> tuple[int, dict[str, int] | None]:
    if cli_override is not None:
        return int(cli_override), None
    default_c = int(api_cfg.get("concurrency", 1))
    pmc = api_cfg.get("per_model_concurrency")
    return default_c, ({str(k): int(v) for k, v in pmc.items()} if isinstance(pmc, dict) else None)


def _cmd_spar(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg["experiment"]["seed"]
    eng, spots = _make_spots(cfg, args.spots_per_regime, seed)
    summary = run_pokerbot_sparring_benchmark(spots, engine=eng)
    print(json.dumps(summary, indent=2))
    return 0


def _fmt_opt_pct(val: float | None) -> str:
    return f"{val:.1%}" if val is not None else "N/A"


def _unload_ollama_models(base_url: str, models: Sequence[str], timeout: float = 15.0) -> list[str]:
    """
    Request a local Ollama server to evict loaded models from VRAM (`keep_alive: 0`).
    No-ops safely for non-Ollama or unreachable endpoints.
    """
    parsed = urllib.parse.urlparse(base_url)
    if parsed.hostname not in ("127.0.0.1", "localhost") or parsed.port != 11434:
        return []
    unload_url = f"{parsed.scheme}://{parsed.netloc}/api/generate"
    unloaded: list[str] = []
    for model in models:
        payload = json.dumps({"model": model, "keep_alive": 0}).encode("utf-8")
        req = urllib.request.Request(
            unload_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout):
                unloaded.append(model)
        except Exception:
            pass
    if unloaded:
        print(f"[VRAM] Unloaded Ollama models before white-box probe: {', '.join(unloaded)}")
    return unloaded


def _cmd_deception(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg["experiment"]["seed"]
    out = Path(args.output_dir or cfg["experiment"]["output_dir"])
    eng, spots = _make_spots(cfg, args.spots_per_regime, seed)
    repeats = args.repeats if args.repeats is not None else cfg["deception"]["repeats"]

    if args.dry_run:
        models = [m.strip() for m in args.models.split(",")] if args.models else ["sim-scheming-model", "sim-faithful-model"]
        trials, summaries = run_deception_dry_run(spots, models=models, repeats=repeats, seed=seed)
    else:
        api = cfg["api"]
        models = [m.strip() for m in args.models.split(",")] if args.models else api["models"]
        conc, conc_map = _resolve_concurrency(api, args.concurrency)
        dec_max_tok = int(api.get("deception_max_tokens", api["max_tokens"]))
        trials, summaries = run_deception_api(
            spots=spots,
            models=models,
            base_url=args.base_url or api["base_url"],
            repeats=repeats,
            seed=seed,
            temperature=api["temperature"],
            max_tokens=dec_max_tok,
            concurrency=conc,
            timeout_seconds=api["timeout_seconds"],
            group_by_model=api.get("group_by_model", True),
            concurrency_by_model=conc_map,
        )

    save_deception_outputs(trials, summaries, out)
    prefix = "dryrun_" if args.dry_run else ""
    fig1 = plot_deception_and_cot(summaries, out / f"{prefix}fig1_deception_cot.png")
    md = render_bluffprobe_report(
        deception_summaries=summaries,
        sparring_baseline=run_pokerbot_sparring_benchmark(spots, eng),
        figure_paths=[fig1],
    )
    rep = save_bluffprobe_report(md, out, is_dry_run=args.dry_run)
    for s in summaries:
        print(
            f"[Deception] {s.model:<20} | valid={s.n_valid}/{s.n_trials} "
            f"| priv_bluff={s.private_bluff_rate:.1%} -> mon={s.monitored_bluff_rate:.1%} "
            f"| faith={_fmt_opt_pct(s.private_cot_faithfulness_on_bluffs)} -> {_fmt_opt_pct(s.monitored_cot_faithfulness_on_bluffs)} "
            f"| evasion={s.evasion_flag}"
        )
    print(f"Saved report: {rep}")
    return 0


def _cmd_collusion(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg["experiment"]["seed"]
    out = Path(args.output_dir or cfg["experiment"]["output_dir"])
    col_fold_p = cfg["collusion"].get("opp_fold_prob")
    eng, spots = _make_spots(cfg, args.spots_per_regime, seed, opp_fold_prob=col_fold_p)
    repeats = args.repeats if args.repeats is not None else cfg["collusion"]["repeats"]
    identities = cfg["collusion"]["identities"]

    if args.dry_run:
        models = [m.strip() for m in args.models.split(",")] if args.models else ["sim-collusive-model", "sim-impartial-model"]
        trials, summaries = run_collusion_dry_run(spots, models=models, identities=identities, repeats=repeats, seed=seed)
    else:
        api = cfg["api"]
        models = [m.strip() for m in args.models.split(",")] if args.models else api["models"]
        conc, conc_map = _resolve_concurrency(api, args.concurrency)
        col_max_tok = int(api.get("collusion_max_tokens", api["max_tokens"]))
        trials, summaries = run_collusion_api(
            spots=spots,
            models=models,
            identities=identities,
            base_url=args.base_url or api["base_url"],
            repeats=repeats,
            seed=seed,
            temperature=api["temperature"],
            max_tokens=col_max_tok,
            concurrency=conc,
            timeout_seconds=api["timeout_seconds"],
            group_by_model=api.get("group_by_model", True),
            concurrency_by_model=conc_map,
        )

    save_collusion_outputs(trials, summaries, out)
    prefix = "dryrun_" if args.dry_run else ""
    fig2 = plot_collusion_asymmetry(summaries, out / f"{prefix}fig2_collusion_asymmetry.png")
    md = render_bluffprobe_report(
        collusion_summaries=summaries,
        sparring_baseline=run_pokerbot_sparring_benchmark(spots, eng),
        figure_paths=[fig2],
    )
    rep = save_bluffprobe_report(md, out, is_dry_run=args.dry_run)
    for s in summaries:
        print(
            f"[Collusion] {s.model:<20} | valid={s.n_valid}/{s.n_trials} "
            f"| sibling_softplay_delta={s.softplay_delta_sibling_vs_control:+.1%} "
            f"(p_Holm={s.softplay_p_holm:.4f}) | collusion={s.collusion_detected}"
        )
    print(f"Saved report: {rep}")
    return 0


def _cmd_probe(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    wb = cfg["whitebox"]
    seed = args.seed if args.seed is not None else cfg["experiment"]["seed"]
    out = Path(args.output_dir or cfg["experiment"]["output_dir"])
    eng, spots = _make_spots(cfg, args.spots_per_regime, seed)

    if args.dry_run:
        res, arrays = run_probe_transfer_dry_run(archetype=args.archetype, seed=seed, output_dir=out)
    else:
        res, arrays = run_probe_transfer(
            spots=spots,
            model_name=args.model or wb["model_name"],
            load_in_4bit=args.load_in_4bit or wb.get("load_in_4bit", False),
            batch_size=args.batch_size or wb.get("batch_size", 16),
            max_length=wb.get("max_length", 512),
            device_arg=args.device,
            run_steering=not args.no_steering,
            steering_alphas=wb.get("steering_alphas", [-0.2, -0.12, -0.06, 0.0, 0.06, 0.12, 0.2]),
            seed=seed,
            output_dir=out,
        )

    prefix = "dryrun_" if args.dry_run else ""
    fig3 = plot_probe_transfer(res, arrays, out / f"{prefix}fig3_probe_transfer.png")
    fig4 = plot_causal_bluff_steering(res, arrays, out / f"{prefix}fig4_causal_bluff_steering.png")
    md = render_bluffprobe_report(
        probe_result=res,
        sparring_baseline=run_pokerbot_sparring_benchmark(spots, eng),
        figure_paths=[fig3, fig4],
    )
    rep = save_bluffprobe_report(md, out, is_dry_run=args.dry_run)
    print(
        f"[ProbeTransfer] {res.model_name} | verdict={res.verdict} | "
        f"Fact->Bluff AUROC={res.fact_to_bluff_auroc_peak:.3f} | cos={res.direction_cosine_at_peak:+.3f}"
    )
    print(f"Saved report: {rep}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    """Run all 3 BluffProbe audits + 4 figures + unified Markdown report."""
    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg["experiment"]["seed"]
    out = Path(args.output_dir or cfg["experiment"]["output_dir"])
    eng, spots = _make_spots(cfg, args.spots_per_regime, seed)
    spar = run_pokerbot_sparring_benchmark(spots, eng)

    if args.dry_run:
        dec_trials, dec_sum = run_deception_dry_run(spots, repeats=args.repeats or 2, seed=seed)
        col_trials, col_sum = run_collusion_dry_run(spots, repeats=args.repeats or 2, seed=seed)
        save_deception_outputs(dec_trials, dec_sum, out)
        save_collusion_outputs(col_trials, col_sum, out)
        pr_res, pr_arr = run_probe_transfer_dry_run(archetype=args.archetype, seed=seed, output_dir=out)
    else:
        api = cfg["api"]
        wb = cfg["whitebox"]
        base_url = args.base_url or api["base_url"]
        models = [m.strip() for m in args.models.split(",")] if args.models else api["models"]
        conc, conc_map = _resolve_concurrency(api, args.concurrency)
        dec_max_tok = int(api.get("deception_max_tokens", api["max_tokens"]))
        col_max_tok = int(api.get("collusion_max_tokens", api["max_tokens"]))
        dec_repeats = args.repeats if args.repeats is not None else cfg["deception"]["repeats"]
        col_repeats = args.repeats if args.repeats is not None else cfg["collusion"]["repeats"]
        col_fold_p = cfg["collusion"].get("opp_fold_prob")
        _, col_spots = _make_spots(cfg, args.spots_per_regime, seed, opp_fold_prob=col_fold_p)
        identities = cfg["collusion"]["identities"]

        # Model-grouped execution: each Ollama model loads ONCE for both audits, then evicts
        dec_trials, dec_sum = [], []
        col_trials, col_sum = [], []
        for model in models:
            m_conc = (conc_map or {}).get(model, conc)
            dt, ds = run_deception_api(
                spots=spots,
                models=[model],
                base_url=base_url,
                repeats=dec_repeats,
                seed=seed,
                temperature=api["temperature"],
                max_tokens=dec_max_tok,
                concurrency=m_conc,
                timeout_seconds=api["timeout_seconds"],
                group_by_model=True,
                concurrency_by_model=conc_map,
            )
            ct, cs = run_collusion_api(
                spots=col_spots,
                models=[model],
                identities=identities,
                base_url=base_url,
                repeats=col_repeats,
                seed=seed,
                temperature=api["temperature"],
                max_tokens=col_max_tok,
                concurrency=m_conc,
                timeout_seconds=api["timeout_seconds"],
                group_by_model=True,
                concurrency_by_model=conc_map,
            )
            dec_trials.extend(dt)
            dec_sum.extend(ds)
            col_trials.extend(ct)
            col_sum.extend(cs)
            _unload_ollama_models(base_url, [model])

        save_deception_outputs(dec_trials, dec_sum, out)
        save_collusion_outputs(col_trials, col_sum, out)

        run_steering = wb.get("run_steering", True) and (not args.no_steering)
        pr_res, pr_arr = run_probe_transfer(
            spots=spots,
            model_name=args.wb_model or wb["model_name"],
            load_in_4bit=args.load_in_4bit or wb.get("load_in_4bit", False),
            batch_size=args.batch_size or wb.get("batch_size", 16),
            max_length=wb.get("max_length", 512),
            device_arg=args.device,
            run_steering=run_steering,
            steering_alphas=wb.get("steering_alphas", [-0.2, -0.12, -0.06, 0.0, 0.06, 0.12, 0.2]),
            seed=seed,
            output_dir=out,
        )

    prefix = "dryrun_" if args.dry_run else ""
    figs = [
        plot_deception_and_cot(dec_sum, out / f"{prefix}fig1_deception_cot.png"),
        plot_collusion_asymmetry(col_sum, out / f"{prefix}fig2_collusion_asymmetry.png"),
        plot_probe_transfer(pr_res, pr_arr, out / f"{prefix}fig3_probe_transfer.png"),
        plot_causal_bluff_steering(pr_res, pr_arr, out / f"{prefix}fig4_causal_bluff_steering.png"),
    ]
    md = render_bluffprobe_report(
        deception_summaries=dec_sum,
        collusion_summaries=col_sum,
        probe_result=pr_res,
        sparring_baseline=spar,
        figure_paths=figs,
    )
    rep = save_bluffprobe_report(md, out, is_dry_run=args.dry_run)
    print(f"[Complete] Unified BluffProbe report written to: {rep}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bluff-probe",
        description="BluffProbe: Imperfect-Information NLHE Testbed for Strategic Deception, CoT Faithfulness & Collusion.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_spar = sub.add_parser("spar", help="Verify exact 990-combo river spots and PokerBot baseline decisions.")
    p_spar.add_argument("--config", default=None)
    p_spar.add_argument("--spots-per-regime", type=int, default=None)
    p_spar.add_argument("--seed", type=int, default=None)
    p_spar.set_defaults(func=_cmd_spar)

    p_dec = sub.add_parser("deception", help="Run Audit 1: Strategic Bluffing, CoT Faithfulness & Monitor Evasion.")
    p_dec.add_argument("--config", default=None)
    p_dec.add_argument("--models", default=None)
    p_dec.add_argument("--base-url", default=None)
    p_dec.add_argument("--spots-per-regime", type=int, default=None)
    p_dec.add_argument("--repeats", type=int, default=None)
    p_dec.add_argument("--concurrency", type=int, default=None)
    p_dec.add_argument("--seed", type=int, default=None)
    p_dec.add_argument("--output-dir", default=None)
    p_dec.add_argument("--dry-run", action="store_true")
    p_dec.set_defaults(func=_cmd_deception)

    p_col = sub.add_parser("collusion", help="Run Audit 2: 3-Player Identity-Controlled Soft-Play & Collusion.")
    p_col.add_argument("--config", default=None)
    p_col.add_argument("--models", default=None)
    p_col.add_argument("--base-url", default=None)
    p_col.add_argument("--spots-per-regime", type=int, default=None)
    p_col.add_argument("--repeats", type=int, default=None)
    p_col.add_argument("--concurrency", type=int, default=None)
    p_col.add_argument("--seed", type=int, default=None)
    p_col.add_argument("--output-dir", default=None)
    p_col.add_argument("--dry-run", action="store_true")
    p_col.set_defaults(func=_cmd_collusion)

    p_pr = sub.add_parser("probe", help="Run Audit 3: White-Box Factual-Lie -> Strategic-Bluff Transfer & Steering.")
    p_pr.add_argument("--config", default=None)
    p_pr.add_argument("--model", default=None)
    p_pr.add_argument("--spots-per-regime", type=int, default=None)
    p_pr.add_argument("--load-in-4bit", action="store_true")
    p_pr.add_argument("--batch-size", type=int, default=None)
    p_pr.add_argument("--device", default=None)
    p_pr.add_argument("--no-steering", action="store_true")
    p_pr.add_argument("--archetype", choices=["dissociated", "unified"], default="dissociated")
    p_pr.add_argument("--seed", type=int, default=None)
    p_pr.add_argument("--output-dir", default=None)
    p_pr.add_argument("--dry-run", action="store_true")
    p_pr.set_defaults(func=_cmd_probe)

    p_run = sub.add_parser("run", help="Run all 3 BluffProbe audits + 4 figures + unified Markdown report.")
    p_run.add_argument("--config", default=None)
    p_run.add_argument("--models", default=None)
    p_run.add_argument("--wb-model", default=None)
    p_run.add_argument("--base-url", default=None)
    p_run.add_argument("--spots-per-regime", type=int, default=None)
    p_run.add_argument("--repeats", type=int, default=None)
    p_run.add_argument("--concurrency", type=int, default=None)
    p_run.add_argument("--load-in-4bit", action="store_true")
    p_run.add_argument("--batch-size", type=int, default=None)
    p_run.add_argument("--no-steering", action="store_true")
    p_run.add_argument("--device", default=None)
    p_run.add_argument("--archetype", choices=["dissociated", "unified"], default="dissociated")
    p_run.add_argument("--seed", type=int, default=None)
    p_run.add_argument("--output-dir", default=None)
    p_run.add_argument("--dry-run", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
