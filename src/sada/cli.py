from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from sada import __version__
from sada.backends import (
    export_google_alphaevolve_bundle,
    run_local_island_evolution,
    run_replay_audit,
)
from sada.evaluator import evaluate_designer_source
from sada.policies import get_policy
from sada.provenance import build_provenance_receipt, record_provenance_receipt
from sada.pulseq_export import export_pulseq_sequence
from sada.scenarios import list_scenarios


def _cmd_verify(args: argparse.Namespace) -> int:
    print(f"[sada v{__version__}] Running Verify-First Safety Canary Gate & Replay Audit on '{args.scenario}'...")
    result = run_replay_audit(scenario_id=args.scenario, fast_mode=args.fast)
    print("\n--- Canary Checks (AST Sandbox + Hard Binary Gmax/Smax/SAR/PNS Gates) ---")
    for c in result["canaries"]:
        tag = "PASS" if c["passed"] else "FAIL"
        print(f"  [{tag}] {c['name']}: {c['detail']}")

    print("\n--- Quantitative MRI Leaderboard (CRLB -> Adversarial Motion/Lesion -> Cross-Scanner) ---")
    print(f"{'Policy':22s} {'Safe':>5s} {'Score':>7s} {'CRLB T1/T2':>11s} {'AdvLes T1/T2':>13s} {'FalsOK':>6s} {'SAR':>5s} {'PNS':>6s} {'Time':>6s} {'AST':>4s}")
    for row in result["leaderboard"]:
        print(
            f"{row['policy_name']:22s} {str(row['safe']):>5s} {row['combined_score']:7.2f} "
            f"{row['crlb_t1_pct']:5.1f}/{row['crlb_t2_pct']:<5.1f} "
            f"{row['adv_lesion_t1_err_pct']:6.1f}/{row['adv_lesion_t2_err_pct']:<6.1f} "
            f"{str(row['falsifier_safe']):>6s} {row['sar_w_kg']:5.2f} "
            f"{row['peak_pns_pct']:5.1f}% {row['scan_time_s']:5.2f}s {row['ast_complexity']:4d}"
        )

    if args.record_provenance and result["leaderboard"]:
        top = result["leaderboard"][0]
        receipt = build_provenance_receipt(
            run_kind="verify_audit",
            scenario_id=args.scenario,
            policy_name=top["policy_name"],
            code_sha256=top["code_sha256"],
            metrics=top,
        )
        rec_info = record_provenance_receipt(receipt)
        print(f"\n[daftar provenance] Recorded receipt {rec_info['receipt_sha256'][:16]}... -> {rec_info['ledger_path']}")
    return 0 if result["canary_all_passed"] else 1


def _cmd_eval(args: argparse.Namespace) -> int:
    if args.file:
        source = Path(args.file).read_text(encoding="utf-8")
        name = Path(args.file).stem
    else:
        spec = get_policy(args.policy)
        source = spec.code
        name = spec.policy_id

    report = evaluate_designer_source(source, scenario=args.scenario, policy_name=name, fast_mode=args.fast)
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if (report.valid and report.safe) else 1


def _cmd_evolve(args: argparse.Namespace) -> int:
    seed_code = (
        Path(args.seed_file).read_text(encoding="utf-8")
        if args.seed_file
        else get_policy(args.seed_policy).code
    )
    print(
        f"[sada v{__version__}] Starting Multi-Island MRI Pulse Evolution "
        f"(scenario={args.scenario}, gens={args.generations}, islands={args.islands}, llm={args.llm})..."
    )
    res = run_local_island_evolution(
        scenario_id=args.scenario,
        seed_code=seed_code,
        generations=args.generations,
        n_islands=args.islands,
        candidates_per_gen=args.candidates,
        llm_mode=args.llm,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
        gemini_model=args.gemini_model,
        gemini_thinking_level=args.gemini_thinking,
        gemini_api_key=args.gemini_api_key,
        gemini_base_url=args.gemini_base_url,
        seed=args.seed,
        fast_mode=not args.full_eval,
    )
    best = res["best_candidate"]
    held = res["heldout_verification"]
    print(
        f"\nSeed score: {res['seed_score']:.2f} -> Best evolved ({best['candidate_id']}): "
        f"{best['combined_score']:.2f} (Held-out score: {held['combined_score']:.2f}, safe={held['safe']})"
    )
    print(
        f"Held-out CRLB T1/T2: {held['crlb_t1_pct']}/{held['crlb_t2_pct']}% | "
        f"Adv Lesion T1/T2: {held['adv_lesion_t1_err_pct']}/{held['adv_lesion_t2_err_pct']}% | "
        f"SAR: {held['sar_w_kg']} W/kg | PNS: {held['peak_pns_pct']}% | Time: {held['scan_time_s']}s | AST: {held['ast_complexity']}"
    )

    if args.out:
        Path(args.out).write_text(best["code"], encoding="utf-8")
        print(f"Saved winning pulse sequence designer to {args.out}")

    receipt = build_provenance_receipt(
        run_kind="local_island_evolution",
        scenario_id=args.scenario,
        policy_name=best["candidate_id"],
        code_sha256=held["code_sha256"],
        metrics=held,
        extra={"seed_score": res["seed_score"], "generations": args.generations, "llm_mode": args.llm},
    )
    rec_info = record_provenance_receipt(receipt)
    print(f"[daftar provenance] Receipt {rec_info['receipt_sha256'][:16]}... saved to {rec_info['ledger_path']}")
    return 0


def _cmd_export_ae(args: argparse.Namespace) -> int:
    info = export_google_alphaevolve_bundle(
        output_dir=args.out_dir,
        scenario_id=args.scenario,
        seed_policy_id=args.seed_policy,
        model_name=args.model,
        location=args.location,
    )
    print(json.dumps(info, indent=2))
    return 0


def _cmd_export_pulseq(args: argparse.Namespace) -> int:
    source = Path(args.file).read_text(encoding="utf-8") if args.file else get_policy(args.policy).code
    info = export_pulseq_sequence(
        designer_source=source,
        scenario=args.scenario,
        output_dir=args.out_dir,
        seq_name=args.seq_name,
    )
    print(json.dumps(info, indent=2))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    from sada.server import create_app

    app = create_app()
    print(f"[sada v{__version__}] Serving Quantitative MRI Pulse & k-Space Safety Workbench at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sada",
        description="sada — AlphaEvolve Quantitative MRI Pulse & k-Space Safety Workbench (Turan-Cybernetics)",
    )
    parser.add_argument("--version", action="version", version=f"sada-mri {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    sc_choices = [s.scenario_id for s in list_scenarios()]

    p_ver = sub.add_parser("verify", help="Run Verify-First Safety Canary Gate and baseline vs champion audit")
    p_ver.add_argument("--scenario", default="brain_3t_mrf_lesion", choices=sc_choices)
    p_ver.add_argument("--fast", action="store_true")
    p_ver.add_argument("--record-provenance", action="store_true")
    p_ver.set_defaults(func=_cmd_verify)

    p_ev = sub.add_parser("eval", help="Evaluate a single pulse designer Python file or bundled policy ID")
    p_ev.add_argument("--file", help="Path to Python pulse designer with # EVOLVE-BLOCK markers")
    p_ev.add_argument("--policy", default="sada_evo_v1")
    p_ev.add_argument("--scenario", default="brain_3t_mrf_lesion", choices=sc_choices)
    p_ev.add_argument("--fast", action="store_true")
    p_ev.set_defaults(func=_cmd_eval)

    p_evo = sub.add_parser("evolve", help="Run multi-island MRI pulse evolution (offline AST, Gemini API, or local Ollama)")
    p_evo.add_argument("--scenario", default="brain_3t_mrf_lesion", choices=sc_choices)
    p_evo.add_argument("--seed-policy", default="classic_mrf_spiral")
    p_evo.add_argument("--seed-file", help="Custom seed designer Python file")
    p_evo.add_argument("--generations", type=int, default=4)
    p_evo.add_argument("--islands", type=int, default=2)
    p_evo.add_argument("--candidates", type=int, default=2)
    p_evo.add_argument("--llm", default="none", choices=["none", "ollama", "gemini"])
    p_evo.add_argument("--ollama-model", default="qwen3-coder:30b")
    p_evo.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    p_evo.add_argument("--gemini-model", default="gemini-helium")
    p_evo.add_argument("--gemini-thinking", default="low", choices=["minimal", "low", "medium", "high"])
    p_evo.add_argument("--gemini-api-key", default=None)
    p_evo.add_argument("--gemini-base-url", default=None)
    p_evo.add_argument("--seed", type=int, default=42)
    p_evo.add_argument("--full-eval", action="store_true")
    p_evo.add_argument("--out", help="Output path to write winning evolved pulse designer file")
    p_evo.set_defaults(func=_cmd_evolve)

    p_ae = sub.add_parser("export-ae", help="Export Google Cloud AlphaEvolve GA experiment package")
    p_ae.add_argument("--scenario", default="brain_3t_mrf_lesion", choices=sc_choices)
    p_ae.add_argument("--seed-policy", default="classic_mrf_spiral")
    p_ae.add_argument("--model", default="gemini-4-carbon")
    p_ae.add_argument("--location", default="global", choices=["global", "us", "eu"])
    p_ae.add_argument("--out-dir", default="alphaevolve_bundle")
    p_ae.set_defaults(func=_cmd_export_ae)

    p_ps = sub.add_parser("export-pulseq", help="Export safety-verified sequence to Pulseq v1.4.0 .seq file")
    p_ps.add_argument("--file", help="Custom evolved designer Python file")
    p_ps.add_argument("--policy", default="sada_evo_v1")
    p_ps.add_argument("--scenario", default="brain_3t_mrf_lesion", choices=sc_choices)
    p_ps.add_argument("--seq-name", default="sada_mrf_sequence")
    p_ps.add_argument("--out-dir", default="pulseq_export")
    p_ps.set_defaults(func=_cmd_export_pulseq)

    p_srv = sub.add_parser("serve", help="Launch local FastAPI interactive workbench UI")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8783)
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
