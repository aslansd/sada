from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from sada.evaluator import evaluate_designer_source, run_canary_verification
from sada.policies import BUNDLED_POLICIES, CLASSIC_MRF_SPIRAL_CODE, wrap_skeleton
from sada.sandbox import EVOLVE_END, EVOLVE_START, extract_evolve_block, replace_evolve_block
from sada.scenarios import get_scenario
from sada.types import EvaluationReport, EvolutionRecord


SEARCH_REPLACE_RE = re.compile(
    r"<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE",
    re.DOTALL,
)


def apply_search_replace_diff(source: str, llm_response: str) -> Optional[str]:
    """Apply AlphaEvolve-style SEARCH/REPLACE diff blocks to an evolve-block pulse designer."""
    matches = list(SEARCH_REPLACE_RE.finditer(llm_response))
    if not matches:
        code_block = re.search(r"```(?:python)?\n(.*?)```", llm_response, re.DOTALL)
        candidate = code_block.group(1).strip() if code_block else llm_response.strip()
        if "def design_sequence" in candidate:
            if EVOLVE_START in source and EVOLVE_END in source:
                return replace_evolve_block(source, extract_evolve_block(candidate))
            return wrap_skeleton(candidate)
        return None

    updated = source
    applied = False
    for m in matches:
        search_txt = m.group(1)
        replace_txt = m.group(2)
        if search_txt in updated:
            updated = updated.replace(search_txt, replace_txt, 1)
            applied = True
    return updated if applied else None


_STRUCTURAL_MOTIFS = [
    (
        "motif_golden_vd_spiral_dual_lobe",
        '''def design_sequence(spec):
    """SAR-adaptive dual-lobe MRF train + golden-angle variable-density spiral."""
    n_tr, n_s = spec.n_tr, spec.n_samples
    idx = np.arange(n_tr, dtype=np.float64)
    u = np.linspace(0.0, 1.0, n_s)
    b0_sq = max((spec.b0_tesla / 3.0) ** 2, 0.08)
    sar_headroom = min(1.0, math.sqrt((spec.sar_max_w_kg / 3.2) / b0_sq))
    peak_fa = min(74.0, 62.0 * sar_headroom + 12.0)
    fa = np.zeros(n_tr, dtype=np.float64)
    s1, s2 = int(round(0.39 * n_tr)), int(round(0.55 * n_tr))
    fa[:s1] = 11.0 + (peak_fa - 11.0) * (np.sin(np.pi * np.linspace(0.0, 1.0, s1)) ** 1.15)
    fa[s1:s2] = 7.5
    fa[s2:] = 13.0 + (peak_fa - 13.0) * (np.sin(np.pi * np.linspace(0.0, 1.0, n_tr - s2)) ** 1.08)
    min_tr = max(11.8, spec.te_ms + spec.n_samples * spec.dt_readout_s * 1000.0 + 1.4)
    tr = min_tr + 3.6 * (0.5 - 0.5 * np.cos(2.0 * np.pi * idx / 24.0))
    turns = 1.85 if spec.s_max_t_m_s >= 110.0 else 1.45
    r = 0.98 * (0.34 * (u ** 1.12) + 0.66 * (u ** 1.62))
    theta = 2.0 * np.pi * turns * (u ** 1.06)
    phi = np.deg2rad(137.507764) * idx
    kx = r[None, :] * np.cos(theta[None, :] + phi[:, None])
    ky = r[None, :] * np.sin(theta[None, :] + phi[:, None])
    return fa, tr, kx, ky''',
    ),
    (
        "motif_golden_rosette_t2_burst",
        '''def design_sequence(spec):
    """Golden-angle dual-density spiral with crisp initial T2 burst + asymmetric TR modulation."""
    n_tr, n_s = spec.n_tr, spec.n_samples
    idx = np.arange(n_tr, dtype=np.float64)
    u = np.linspace(0.0, 1.0, n_s)
    b0_sq = max((spec.b0_tesla / 3.0) ** 2, 0.08)
    sar_scale = min(1.0, math.sqrt((spec.sar_max_w_kg / 3.2) / b0_sq))
    peak_fa = min(76.0, 64.0 * sar_scale + 11.0)
    fa = 9.0 + (peak_fa - 9.0) * (0.60 * (np.sin(np.pi * idx / (n_tr * 0.44)) ** 2) + 0.40 * (np.sin(np.pi * idx / (n_tr - 1.0)) ** 2))
    fa[int(0.42 * n_tr) : int(0.56 * n_tr)] *= 0.28
    min_tr = max(11.8, spec.te_ms + spec.n_samples * spec.dt_readout_s * 1000.0 + 1.3)
    tr = min_tr + 4.2 * (np.sin(np.pi * idx / 18.0) ** 2)
    turns = 1.90 if spec.s_max_t_m_s >= 110.0 else 1.40
    r = 0.99 * (0.28 * (u ** 1.08) + 0.72 * (u ** 1.55))
    theta = 2.0 * np.pi * turns * (u ** 1.02)
    phi = np.deg2rad(137.507764) * idx
    kx = r[None, :] * np.cos(theta[None, :] + phi[:, None])
    ky = r[None, :] * np.sin(theta[None, :] + phi[:, None])
    return fa, tr, kx, ky''',
    ),
]


def _mutate_numeric_constants(code: str, rng: np.random.Generator) -> Tuple[str, str]:
    block = extract_evolve_block(code)
    matches = list(re.finditer(r"(?<![A-Za-z_0-9.])(\d+\.\d+)(?![A-Za-z_0-9.])", block))
    if not matches:
        return code, "noop (no floats)"

    n_mut = min(len(matches), int(rng.integers(1, 3)))
    chosen = sorted(rng.choice(len(matches), size=n_mut, replace=False).tolist(), reverse=True)
    notes: List[str] = []
    mutated_block = block
    for idx in chosen:
        m = matches[idx]
        old_val = float(m.group(1))
        if old_val in (0.0, 1.0, 2.0, 3.0, 1000.0, 137.507764):
            continue
        factor = float(np.exp(rng.normal(0.0, 0.14)))
        new_val = round(float(np.clip(old_val * factor, 0.02, 160.0)), 4)
        mutated_block = mutated_block[: m.start()] + f"{new_val}" + mutated_block[m.end() :]
        notes.append(f"{old_val}->{new_val}")

    if not notes:
        return code, "noop (protected constants)"
    return replace_evolve_block(code, mutated_block), "param-mutate(" + ", ".join(notes) + ")"


def _build_mutation_prompt(parent_code: str, parent_insights: List[str], scenario_name: str) -> str:
    return (
        f"You are an MRI pulse-sequence physicist optimizing a quantitative MRF pulse train and 2D k-space trajectory "
        f"for scanner '{scenario_name}'.\n"
        f"Evaluator insights on the current parent sequence:\n"
        + "\n".join(f"- {ins}" for ins in parent_insights)
        + "\n\nCurrent pulse designer:\n```python\n"
        + parent_code
        + "\n```\n\n"
        "Hard physics rules (binary safety gate rejects violations with -100.0):\n"
        "- `design_sequence(spec)` must return `(fa_deg, tr_ms, kx_norm, ky_norm)` with shapes `(spec.n_tr,)`, `(spec.n_tr,)`, `(spec.n_tr, spec.n_samples)`, `(spec.n_tr, spec.n_samples)`.\n"
        "- Must stay strictly within `spec.g_max_mt_m`, `spec.s_max_t_m_s`, `spec.sar_max_w_kg`, `spec.pns_max_pct`, and hardware `min_tr = spec.te_ms + spec.n_samples * spec.dt_readout_s * 1000.0 + 1.2` across BOTH the primary scanner and the cross-scanner falsifier (e.g., 3T <-> 0.55T).\n"
        "- Keep `|kx_norm|, |ky_norm| <= 1.0` while covering outer k-space (`|k| >= 0.45`) with golden-angle incoherence to preserve small focal lesions under head motion.\n"
        "Propose ONE targeted improvement inside `# EVOLVE-BLOCK-START ... # EVOLVE-BLOCK-END` to improve focal lesion T1/T2 accuracy, Fisher CRLB, and scan speed with compact AST (<30).\n"
        "Return ONLY a SEARCH/REPLACE block:\n"
        "<<<<<<< SEARCH\n...exact lines...\n=======\n...replacement lines...\n>>>>>>> REPLACE"
    )


def _propose_ollama_mutation(
    parent_code: str,
    parent_insights: List[str],
    scenario_name: str,
    model: str = "qwen3-coder:30b",
    base_url: str = "http://127.0.0.1:11434",
    timeout: int = 45,
) -> Optional[Tuple[str, str]]:
    prompt = _build_mutation_prompt(parent_code, parent_insights, scenario_name)
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.65},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = str(data.get("response", ""))
            mutated = apply_search_replace_diff(parent_code, text)
            if mutated and mutated != parent_code:
                return mutated, f"ollama({model}) diff"
    except Exception as exc:
        print(f"[sada] Ollama mutation fallback ({exc})", file=sys.stderr)
        return None
    return None


def _propose_gemini_mutation(
    parent_code: str,
    parent_insights: List[str],
    scenario_name: str,
    model: str = "gemini-helium",
    api_key: Optional[str] = None,
    thinking_level: str = "low",
    base_url: Optional[str] = None,
    timeout: int = 45,
) -> Optional[Tuple[str, str]]:
    """Hardened Gemini API SEARCH/REPLACE mutation client (AI Studio + Vertex AI Express fallback)."""
    key = (api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not key:
        raise ValueError("Missing GEMINI_API_KEY. Export GEMINI_API_KEY or pass --gemini-api-key.")

    prompt = _build_mutation_prompt(parent_code, parent_insights, scenario_name)
    payload = json.dumps(
        {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "thinkingConfig": {"thinkingLevel": thinking_level},
            },
        }
    ).encode("utf-8")

    explicit_base = (base_url or os.environ.get("GEMINI_BASE_URL") or "").strip().rstrip("/")
    if explicit_base:
        candidate_urls = [f"{explicit_base}/models/{model}:generateContent"]
    else:
        candidate_urls = [
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            f"https://aiplatform.googleapis.com/v1/publishers/google/models/{model}:generateContent",
        ]

    last_err = ""
    for url in candidate_urls:
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                # Hardened parsing: cleanly handle empty/capped candidates without KeyError('parts')
                candidates = data.get("candidates") or []
                parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
                text = "\n".join(
                    str(p.get("text", ""))
                    for p in parts
                    if isinstance(p, dict) and p.get("text") and not p.get("thought", False)
                )
                if not text.strip():
                    return None
                mutated = apply_search_replace_diff(parent_code, text)
                if mutated and mutated != parent_code:
                    surface = "vertex" if "aiplatform.googleapis.com" in url else "gemini"
                    return mutated, f"{surface}({model}/{thinking_level}) diff"
                return None
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:260]
            last_err = f"HTTP {exc.code} at {url}: {body}"
            if exc.code in (400, 401, 403) and len(candidate_urls) > 1:
                continue
            break
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            break

    if last_err:
        print(f"[sada] Gemini mutation fallback ({last_err})", file=sys.stderr)
    return None


def run_replay_audit(
    scenario_id: str = "brain_3t_mrf_lesion",
    fast_mode: bool = False,
) -> Dict[str, Any]:
    canaries = run_canary_verification(scenario_id)
    reports: List[EvaluationReport] = []
    for pid, spec in BUNDLED_POLICIES.items():
        rep = evaluate_designer_source(
            spec.code,
            scenario=scenario_id,
            policy_name=pid,
            fast_mode=fast_mode,
        )
        reports.append(rep)
    reports.sort(key=lambda r: r.combined_score, reverse=True)
    return {
        "backend": "replay_audit",
        "scenario_id": scenario_id,
        "canary_all_passed": all(c.passed for c in canaries),
        "canaries": [c.to_dict() for c in canaries],
        "leaderboard": [r.to_dict() for r in reports],
        "best_policy": reports[0].policy_name if reports else None,
        "best_score": reports[0].combined_score if reports else -100.0,
    }


def run_local_island_evolution(
    scenario_id: str = "brain_3t_mrf_lesion",
    seed_code: Optional[str] = None,
    generations: int = 4,
    n_islands: int = 2,
    candidates_per_gen: int = 2,
    llm_mode: str = "none",
    ollama_model: str = "qwen3-coder:30b",
    ollama_url: str = "http://127.0.0.1:11434",
    gemini_model: str = "gemini-helium",
    gemini_thinking_level: str = "low",
    gemini_api_key: Optional[str] = None,
    gemini_base_url: Optional[str] = None,
    seed: int = 42,
    fast_mode: bool = True,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    spec = get_scenario(scenario_id)
    initial_code = seed_code or CLASSIC_MRF_SPIRAL_CODE

    if llm_mode == "gemini":
        resolved_key = (gemini_api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        if not resolved_key:
            raise RuntimeError("GEMINI_API_KEY is not set. Run `export GEMINI_API_KEY=...` before using --llm gemini.")

    canaries = run_canary_verification(scenario_id)
    if not all(c.passed for c in canaries):
        raise RuntimeError("Canary verification gate failed; aborting evolution to prevent safety bypass.")

    lineage: List[EvolutionRecord] = []
    islands: List[List[EvolutionRecord]] = [[] for _ in range(n_islands)]

    seed_rep = evaluate_designer_source(
        initial_code, scenario=spec, policy_name="gen0_seed", seed=seed + 10, fast_mode=fast_mode
    )
    seed_rec = EvolutionRecord(
        generation=0,
        island=0,
        candidate_id="gen0_i0_seed",
        parent_id=None,
        mutation_note="initial_seed",
        combined_score=seed_rep.combined_score,
        safe=seed_rep.safe,
        crlb_mean_pct=round(0.5 * (seed_rep.crlb_t1_pct + seed_rep.crlb_t2_pct), 2),
        adv_lesion_err_pct=round(0.5 * (seed_rep.adv_lesion_t1_err_pct + seed_rep.adv_lesion_t2_err_pct), 2),
        scan_time_s=seed_rep.scan_time_s,
        sar_w_kg=seed_rep.sar_w_kg,
        peak_pns_pct=seed_rep.peak_pns_pct,
        ast_complexity=seed_rep.ast_complexity,
        valid=seed_rep.valid,
        code=initial_code,
        insights=seed_rep.insights,
    )
    lineage.append(seed_rec)
    for isl in islands:
        isl.append(seed_rec)

    motif_cursor = 0
    for gen in range(1, generations + 1):
        for isl_idx in range(n_islands):
            pool = sorted(islands[isl_idx], key=lambda r: r.combined_score, reverse=True)[:3]
            parent = pool[int(rng.integers(0, len(pool)))]

            for c_idx in range(candidates_per_gen):
                cand_id = f"gen{gen}_i{isl_idx}_c{c_idx}"
                cand_code: Optional[str] = None
                note = ""

                if llm_mode == "ollama":
                    llm_out = _propose_ollama_mutation(
                        parent.code, parent.insights, scenario_name=spec.name,
                        model=ollama_model, base_url=ollama_url,
                    )
                    if llm_out is not None:
                        cand_code, note = llm_out
                elif llm_mode == "gemini":
                    llm_out = _propose_gemini_mutation(
                        parent.code, parent.insights, scenario_name=spec.name,
                        model=gemini_model, api_key=gemini_api_key,
                        thinking_level=gemini_thinking_level, base_url=gemini_base_url,
                    )
                    if llm_out is not None:
                        cand_code, note = llm_out

                if cand_code is None:
                    if gen <= len(_STRUCTURAL_MOTIFS) and c_idx == 0 and motif_cursor < len(_STRUCTURAL_MOTIFS):
                        motif_name, motif_body = _STRUCTURAL_MOTIFS[motif_cursor]
                        motif_cursor += 1
                        cand_code = wrap_skeleton(motif_body)
                        note = f"structural_jump({motif_name})"
                    else:
                        cand_code, note = _mutate_numeric_constants(parent.code, rng)

                rep = evaluate_designer_source(
                    cand_code, scenario=spec, policy_name=cand_id, seed=seed + 10, fast_mode=fast_mode
                )
                rec = EvolutionRecord(
                    generation=gen,
                    island=isl_idx,
                    candidate_id=cand_id,
                    parent_id=parent.candidate_id,
                    mutation_note=note,
                    combined_score=rep.combined_score,
                    safe=rep.safe,
                    crlb_mean_pct=round(0.5 * (rep.crlb_t1_pct + rep.crlb_t2_pct), 2),
                    adv_lesion_err_pct=round(0.5 * (rep.adv_lesion_t1_err_pct + rep.adv_lesion_t2_err_pct), 2),
                    scan_time_s=rep.scan_time_s,
                    sar_w_kg=rep.sar_w_kg,
                    peak_pns_pct=rep.peak_pns_pct,
                    ast_complexity=rep.ast_complexity,
                    valid=rep.valid,
                    code=cand_code,
                    insights=rep.insights,
                )
                lineage.append(rec)
                if rec.valid and rec.safe:
                    islands[isl_idx].append(rec)
                    islands[isl_idx].sort(key=lambda r: r.combined_score, reverse=True)
                    islands[isl_idx] = islands[isl_idx][:6]

        if n_islands > 1 and gen % 2 == 0:
            elites = [isl[0] for isl in islands if isl]
            for isl_idx in range(n_islands):
                donor = elites[(isl_idx + 1) % len(elites)]
                if donor not in islands[isl_idx]:
                    islands[isl_idx].append(donor)

    safe_records = [r for r in lineage if r.valid and r.safe]
    best = max(safe_records, key=lambda r: r.combined_score) if safe_records else seed_rec

    # Full-resolution held-out verification (20x20 grid, unseen motion/noise seed!)
    heldout_rep = evaluate_designer_source(
        best.code,
        scenario=spec,
        policy_name=f"{best.candidate_id}_heldout",
        seed=seed + 7777,
        fast_mode=False,
    )

    return {
        "backend": f"local_island_{llm_mode}",
        "scenario_id": scenario_id,
        "generations": generations,
        "n_islands": n_islands,
        "canary_all_passed": True,
        "seed_score": seed_rec.combined_score,
        "best_candidate": best.to_dict(),
        "heldout_verification": heldout_rep.to_dict(),
        "lineage": [r.to_dict() for r in lineage],
    }


def export_google_alphaevolve_bundle(
    output_dir: Path | str = Path("alphaevolve_bundle"),
    scenario_id: str = "brain_3t_mrf_lesion",
    seed_policy_id: str = "classic_mrf_spiral",
    model_name: str = "gemini-4-carbon",
    location: str = "global",
) -> Dict[str, Any]:
    """Export a Google Cloud AlphaEvolve GA-ready experiment package (client-side evaluator loop)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed_spec = BUNDLED_POLICIES.get(seed_policy_id, BUNDLED_POLICIES["classic_mrf_spiral"])

    (out / "program.py").write_text(seed_spec.code, encoding="utf-8")

    evaluator_py = f'''"""Google Cloud AlphaEvolve Client-Side Evaluator for sada ({scenario_id})."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from sada.evaluator import evaluate_designer_source, run_canary_verification


def evaluate(program_path: str) -> dict:
    """Score a mutated MRI pulse sequence designer and return AlphaEvolve metrics + insights."""
    source = Path(program_path).read_text(encoding="utf-8")
    report = evaluate_designer_source(
        source=source,
        scenario="{scenario_id}",
        policy_name=Path(program_path).stem,
        seed=2026,
        fast_mode=False,
    )
    return report.to_alphaevolve_metrics()


if __name__ == "__main__":
    canaries = run_canary_verification("{scenario_id}")
    if not all(c.passed for c in canaries):
        raise SystemExit("Canary verification failed! Fix harness before launching AlphaEvolve.")
    target = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).parent / "program.py")
    print(json.dumps(evaluate(target), indent=2))
'''
    (out / "evaluator.py").write_text(evaluator_py, encoding="utf-8")

    config = {
        "displayName": f"sada-mri-codesign-{scenario_id}",
        "location": location,
        "scenarioId": scenario_id,
        "seedProgramFile": "program.py",
        "evaluatorFile": "evaluator.py",
        "primaryMetric": "combined_score",
        "generationSettings": {
            "models": [model_name],
            "diffFormat": "SEARCH_REPLACE",
            "maxPrograms": 200,
            "concurrency": 2,
        },
        "evaluatorContract": {
            "maximizeMetrics": [
                "combined_score",
                "safe",
                "neg_crlb_mean_pct",
                "neg_lesion_err_pct",
                "neg_adv_lesion_err_pct",
                "neg_scan_time_s",
                "high_k_coverage",
                "neg_sar_w_kg",
                "neg_pns_pct",
                "neg_ast_complexity",
            ],
            "insightsField": "insights",
            "binarySafetyGateMandatory": True,
            "canaryGateMandatory": True,
            "submitIndividually": True,
        },
    }
    (out / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    worker_py = f'''"""Client-Side Worker Skeleton for Google Cloud AlphaEvolve API (Gemini Enterprise).

Prerequisites:
  1. pip install 'sada-mri[cloud]'
  2. gcloud auth application-default login
  3. export PROJECT_ID=your-gcp-project
     export GE_APP_ID=your-gemini-enterprise-engine-id
     export AE_EXPERIMENT_NAME=projects/$PROJECT_ID/locations/{location}/experiments/your-exp-id
  4. python run_alphaevolve_worker.py
"""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

from evaluator import evaluate


def main() -> None:
    project_id = os.environ.get("PROJECT_ID")
    app_id = os.environ.get("GE_APP_ID")
    exp_name = os.environ.get("AE_EXPERIMENT_NAME")

    if not (project_id and app_id and exp_name):
        print("PROJECT_ID / GE_APP_ID / AE_EXPERIMENT_NAME not set — running local dry-run on program.py:")
        print(evaluate(str(Path(__file__).parent / "program.py")))
        return

    try:
        import google.auth
        from google.auth.transport.requests import Request
        import requests
    except ImportError as exc:
        raise SystemExit("Install cloud extras first: pip install 'sada-mri[cloud]'") from exc

    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    creds.refresh(Request())
    headers = {{"Authorization": f"Bearer {{creds.token}}", "Content-Type": "application/json"}}
    base_url = f"https://discoveryengine.googleapis.com/v1alpha/{{exp_name}}"

    print(f"Polling AlphaEvolve experiment {{exp_name}} (engine={{app_id}})...")
    while True:
        if creds.expired:
            creds.refresh(Request())
            headers["Authorization"] = f"Bearer {{creds.token}}"

        resp = requests.post(f"{{base_url}}/alphaEvolvePrograms:acquire", headers=headers, json={{}}, timeout=30)
        if resp.status_code == 204 or not resp.content:
            time.sleep(5)
            continue
        resp.raise_for_status()
        payload = resp.json()
        program_name = payload["program"]["name"]
        lock_token = payload["lockToken"]
        code_str = payload["program"]["sourceCode"]

        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(code_str)
            tmp_path = tf.name

        try:
            metrics = evaluate(tmp_path)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        report_body = {{
            "lockToken": lock_token,
            "metrics": {{k: v for k, v in metrics.items() if isinstance(v, (int, float))}},
            "insights": [metrics.get("insights", "")],
        }}
        r_submit = requests.post(
            f"https://discoveryengine.googleapis.com/v1alpha/{{program_name}}:reportEvaluation",
            headers=headers,
            json=report_body,
            timeout=30,
        )
        r_submit.raise_for_status()
        print(f"Reported {{program_name}} -> combined_score={{metrics['combined_score']}}")


if __name__ == "__main__":
    main()
'''
    (out / "run_alphaevolve_worker.py").write_text(worker_py, encoding="utf-8")

    return {
        "output_dir": str(out.resolve()),
        "files": [
            str(out / "program.py"),
            str(out / "evaluator.py"),
            str(out / "experiment_config.json"),
            str(out / "run_alphaevolve_worker.py"),
        ],
        "scenario_id": scenario_id,
        "model": model_name,
        "location": location,
    }
