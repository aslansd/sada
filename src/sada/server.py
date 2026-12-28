from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from sada import __version__
from sada.backends import (
    export_google_alphaevolve_bundle,
    run_local_island_evolution,
    run_replay_audit,
)
from sada.bloch_sim import run_mri_simulation
from sada.evaluator import evaluate_designer_source, run_canary_verification
from sada.policies import BUNDLED_POLICIES, list_policies
from sada.provenance import build_provenance_receipt, record_provenance_receipt
from sada.pulseq_export import export_pulseq_sequence
from sada.sandbox import SandboxError, compile_designer_source
from sada.scenarios import get_scenario, list_scenarios


STATIC_DIR = Path(__file__).parent / "static"


class EvaluateRequest(BaseModel):
    scenario_id: str = "brain_3t_mrf_lesion"
    policy_name: str = "custom_sequence"
    code: str
    fast_mode: bool = True
    record_provenance: bool = True


class SimulateRequest(BaseModel):
    scenario_id: str = "brain_3t_mrf_lesion"
    policy_name: str = "sada_evo_v1"
    code: Optional[str] = None
    adversarial: bool = True
    grid_size: int = 20
    seed: int = 42


class EvolveRequest(BaseModel):
    scenario_id: str = "brain_3t_mrf_lesion"
    seed_code: Optional[str] = None
    generations: int = Field(default=4, ge=1, le=20)
    n_islands: int = Field(default=2, ge=1, le=4)
    candidates_per_gen: int = Field(default=2, ge=1, le=4)
    llm_mode: str = "none"
    ollama_model: str = "qwen3-coder:30b"
    ollama_url: str = "http://127.0.0.1:11434"
    gemini_model: str = "gemini-helium"
    gemini_thinking_level: str = "low"
    gemini_api_key: Optional[str] = None
    gemini_base_url: Optional[str] = None
    seed: int = 42


class ExportAERequest(BaseModel):
    scenario_id: str = "brain_3t_mrf_lesion"
    seed_policy_id: str = "classic_mrf_spiral"
    model_name: str = "gemini-4-carbon"
    location: str = "global"
    output_dir: str = "alphaevolve_bundle"


class ExportPulseqRequest(BaseModel):
    scenario_id: str = "brain_3t_mrf_lesion"
    code: str
    seq_name: str = "sada_mrf_sequence"
    output_dir: str = "pulseq_export"


def create_app() -> FastAPI:
    app = FastAPI(
        title="sada — AlphaEvolve Quantitative MRI Pulse & k-Space Safety Workbench",
        version=__version__,
        description="Local-first MRI pulse sequence & k-space trajectory co-design with hard binary Gmax/Smax/SAR/PNS safety gates, Bloch CRLB, adversarial motion/lesion falsification, Pulseq .seq export, and daftar provenance.",
    )

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "tool": "sada-mri", "version": __version__}

    @app.get("/api/scenarios")
    def api_scenarios() -> Dict[str, Any]:
        return {"scenarios": [s.to_dict() for s in list_scenarios()]}

    @app.get("/api/policies")
    def api_policies(include_canaries: bool = False) -> Dict[str, Any]:
        return {
            "policies": [
                {
                    "policy_id": p.policy_id,
                    "name": p.name,
                    "category": p.category,
                    "description": p.description,
                    "code": p.code,
                }
                for p in list_policies(include_canaries=include_canaries)
            ]
        }

    @app.get("/api/verify-canary")
    def api_verify_canary(scenario_id: str = "brain_3t_mrf_lesion") -> Dict[str, Any]:
        try:
            checks = run_canary_verification(scenario_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "scenario_id": scenario_id,
            "all_passed": all(c.passed for c in checks),
            "checks": [c.to_dict() for c in checks],
        }

    @app.get("/api/replay-audit")
    def api_replay_audit(scenario_id: str = "brain_3t_mrf_lesion", fast_mode: bool = True) -> Dict[str, Any]:
        try:
            return run_replay_audit(scenario_id=scenario_id, fast_mode=fast_mode)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/evaluate")
    def api_evaluate(req: EvaluateRequest) -> Dict[str, Any]:
        try:
            rep = evaluate_designer_source(
                source=req.code,
                scenario=req.scenario_id,
                policy_name=req.policy_name,
                fast_mode=req.fast_mode,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        receipt_info = None
        receipt = None
        if req.record_provenance and rep.valid and rep.safe:
            receipt = build_provenance_receipt(
                run_kind="workbench_evaluate",
                scenario_id=req.scenario_id,
                policy_name=req.policy_name,
                code_sha256=rep.code_sha256,
                metrics=rep.to_alphaevolve_metrics(),
            )
            receipt_info = record_provenance_receipt(receipt)

        return {
            "report": rep.to_dict(),
            "alphaevolve_metrics": rep.to_alphaevolve_metrics(),
            "provenance": receipt_info,
            "receipt": receipt,
        }

    @app.post("/api/simulate")
    def api_simulate(req: SimulateRequest) -> Dict[str, Any]:
        try:
            spec = get_scenario(req.scenario_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        code = req.code
        if not code:
            if req.policy_name not in BUNDLED_POLICIES:
                raise HTTPException(status_code=404, detail=f"Unknown policy '{req.policy_name}'")
            code = BUNDLED_POLICIES[req.policy_name].code

        try:
            compiled = compile_designer_source(code)
            sim = run_mri_simulation(
                scenario=spec,
                designer_fn=compiled.designer_fn,
                policy_name=req.policy_name,
                adversarial=req.adversarial,
                grid_size=req.grid_size,
                seed=req.seed,
            )
        except SandboxError as exc:
            raise HTTPException(status_code=400, detail=f"Designer sandbox error: {exc}") from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Simulation error: {exc}") from exc

        return {
            "scenario": spec.to_dict(),
            "simulation": sim.to_dict(),
            "ast_complexity": compiled.ast_complexity,
            "evolve_loc": compiled.evolve_loc,
        }

    @app.post("/api/evolve")
    def api_evolve(req: EvolveRequest) -> Dict[str, Any]:
        try:
            res = run_local_island_evolution(
                scenario_id=req.scenario_id,
                seed_code=req.seed_code,
                generations=req.generations,
                n_islands=req.n_islands,
                candidates_per_gen=req.candidates_per_gen,
                llm_mode=req.llm_mode,
                ollama_model=req.ollama_model,
                ollama_url=req.ollama_url,
                gemini_model=req.gemini_model,
                gemini_thinking_level=req.gemini_thinking_level,
                gemini_api_key=req.gemini_api_key,
                gemini_base_url=req.gemini_base_url,
                seed=req.seed,
                fast_mode=True,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        best = res["best_candidate"]
        held = res["heldout_verification"]
        receipt = build_provenance_receipt(
            run_kind="workbench_evolve",
            scenario_id=req.scenario_id,
            policy_name=best["candidate_id"],
            code_sha256=held["code_sha256"],
            metrics=held,
            extra={"seed_score": res["seed_score"], "llm_mode": req.llm_mode},
        )
        rec_info = record_provenance_receipt(receipt)
        res["provenance"] = rec_info
        res["receipt"] = receipt
        return res

    @app.post("/api/export-ae")
    def api_export_ae(req: ExportAERequest) -> Dict[str, Any]:
        return export_google_alphaevolve_bundle(
            output_dir=req.output_dir,
            scenario_id=req.scenario_id,
            seed_policy_id=req.seed_policy_id,
            model_name=req.model_name,
            location=req.location,
        )

    @app.post("/api/export-pulseq")
    def api_export_pulseq(req: ExportPulseqRequest) -> Dict[str, Any]:
        try:
            return export_pulseq_sequence(
                designer_source=req.code,
                scenario=req.scenario_id,
                output_dir=req.output_dir,
                seq_name=req.seq_name,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app
