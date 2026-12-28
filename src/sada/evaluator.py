from __future__ import annotations

import time
from typing import List
import numpy as np

from sada.bloch_sim import (
    compute_crlb,
    compute_high_k_coverage,
    reconstruct_phantom_mrf,
    verify_hardware_safety,
)
from sada.policies import CANARY_POLICIES
from sada.sandbox import SandboxError, compile_designer_source
from sada.scenarios import get_scenario
from sada.types import CanaryCheckResult, EvaluationReport, ScannerSpec


def _failed_report(
    policy_name: str,
    scenario_id: str,
    falsifier_id: str,
    error_msg: str,
    insight: str,
    safety_violations: List[str] | None = None,
    peak_g: float = 0.0,
    peak_s: float = 0.0,
    sar: float = 0.0,
    pns: float = 0.0,
    scan_time: float = 0.0,
    elapsed: float = 0.0,
) -> EvaluationReport:
    return EvaluationReport(
        policy_name=policy_name,
        scenario_id=scenario_id,
        valid=False,
        safe=False,
        combined_score=-100.0,
        peak_g_mt_m=peak_g,
        peak_s_t_m_s=peak_s,
        sar_w_kg=sar,
        peak_pns_pct=pns,
        scan_time_s=scan_time,
        safety_violations=safety_violations or [error_msg],
        crlb_t1_pct=200.0,
        crlb_t2_pct=200.0,
        brain_t1_err_pct=200.0,
        brain_t2_err_pct=200.0,
        lesion_t1_err_pct=200.0,
        lesion_t2_err_pct=200.0,
        high_k_coverage=0.0,
        adv_brain_t1_err_pct=200.0,
        adv_lesion_t1_err_pct=200.0,
        adv_lesion_t2_err_pct=200.0,
        falsifier_scenario_id=falsifier_id,
        falsifier_safe=False,
        falsifier_lesion_err_pct=200.0,
        ast_complexity=0,
        evolve_loc=0,
        insights=[insight],
        error=error_msg,
        code_sha256="",
        elapsed_sec=elapsed,
    )


def evaluate_designer_source(
    source: str,
    scenario: ScannerSpec | str = "brain_3t_mrf_lesion",
    policy_name: str = "candidate",
    seed: int = 2026,
    fast_mode: bool = False,
) -> EvaluationReport:
    """4-Stage Cascaded AlphaEvolve MRI Evaluator with Hard Binary Safety Gate.

    Stages:
      1. AST Safety Sandbox + Hard Binary Hardware/IEC Safety Gate (Gmax, Smax, SAR, PNS)
      2. Analytical Bloch Fisher CRLB + Nominal 2D Quantitative Brain/Lesion Reconstruction
      3. Adversarial Falsifier: Unseen Focal Lesion Positions + Head Motion + B0 Drift + B1 Drop
      4. Cross-Scanner Hardware Falsifier (e.g., 3T -> 0.55T Portable Low-Field)
    """
    t0 = time.perf_counter()
    spec = get_scenario(scenario) if isinstance(scenario, str) else scenario
    falsifier = get_scenario(spec.falsifier_scenario_id)
    grid_size = 16 if fast_mode else 20

    # Stage 1A: AST Sandbox
    try:
        compiled = compile_designer_source(source)
    except SandboxError as exc:
        return _failed_report(
            policy_name=policy_name,
            scenario_id=spec.scenario_id,
            falsifier_id=falsifier.scenario_id,
            error_msg=str(exc),
            insight=f"Sandbox/AST rejection: {exc}. Use only pure Python, math, and numpy inside `def design_sequence(spec)`.",
            elapsed=time.perf_counter() - t0,
        )

    # Stage 1B: Generate sequence & enforce HARD BINARY SAFETY GATE
    try:
        fa, tr, kx, ky = compiled.designer_fn(spec)
        fa_arr = np.asarray(fa, dtype=np.float64)
        tr_arr = np.asarray(tr, dtype=np.float64)
        kx_arr = np.asarray(kx, dtype=np.float64)
        ky_arr = np.asarray(ky, dtype=np.float64)
        safety, _, _ = verify_hardware_safety(fa_arr, tr_arr, kx_arr, ky_arr, spec)
    except Exception as exc:
        return _failed_report(
            policy_name=policy_name,
            scenario_id=spec.scenario_id,
            falsifier_id=falsifier.scenario_id,
            error_msg=f"Sequence generation/safety error: {exc}",
            insight=f"Failed to generate valid waveforms: {exc}. Return finite (fa_deg, tr_ms, kx_norm, ky_norm) matching spec.n_tr & spec.n_samples.",
            elapsed=time.perf_counter() - t0,
        )

    if not safety.safe:
        return _failed_report(
            policy_name=policy_name,
            scenario_id=spec.scenario_id,
            falsifier_id=falsifier.scenario_id,
            error_msg="HARD SAFETY GATE FAILED: " + "; ".join(safety.violations),
            insight=(
                "BINARY SAFETY REJECTION ("
                + "; ".join(safety.violations)
                + "). Reduce spiral turns/outer speed for Gmax/Smax/PNS, or lower peak FA / add recovery pauses for SAR."
            ),
            safety_violations=safety.violations,
            peak_g=safety.peak_g_mt_m,
            peak_s=safety.peak_s_t_m_s,
            sar=safety.sar_w_kg,
            pns=safety.peak_pns_pct,
            scan_time=safety.scan_time_s,
            elapsed=time.perf_counter() - t0,
        )

    # Stage 2: Bloch Fisher CRLB + Nominal Quantitative Brain/Lesion Reconstruction
    crlb_t1, crlb_t2 = compute_crlb(fa_arr, tr_arr, spec)
    hk_cov = compute_high_k_coverage(kx_arr, ky_arr)
    nom_rec = reconstruct_phantom_mrf(
        fa_arr, tr_arr, kx_arr, ky_arr, spec,
        grid_size=grid_size,
        motion_std_px=0.0,
        b0_drift_hz=0.0,
        b1_drop=0.0,
        lesion_variant=0,
        seed=seed + 10,
    )

    # Stage 3: Adversarial Motion + B0 Drift + B1 Drop + Unseen Shifted Focal Lesions
    adv_rec = reconstruct_phantom_mrf(
        fa_arr, tr_arr, kx_arr, ky_arr, spec,
        grid_size=grid_size,
        motion_std_px=spec.adv_motion_std_px,
        b0_drift_hz=spec.adv_b0_drift_hz,
        b1_drop=spec.adv_b1_drop,
        lesion_variant=1,
        seed=seed + 500,
    )

    # Stage 4: Cross-Scanner Hardware Falsifier (must also remain hardware-safe on alternate scanner!)
    fals_safe = False
    fals_les_err = 180.0
    try:
        f_fa, f_tr, f_kx, f_ky = compiled.designer_fn(falsifier)
        f_fa_a = np.asarray(f_fa, dtype=np.float64)
        f_tr_a = np.asarray(f_tr, dtype=np.float64)
        f_kx_a = np.asarray(f_kx, dtype=np.float64)
        f_ky_a = np.asarray(f_ky, dtype=np.float64)
        f_saf, _, _ = verify_hardware_safety(f_fa_a, f_tr_a, f_kx_a, f_ky_a, falsifier)
        fals_safe = f_saf.safe
        if fals_safe:
            f_rec = reconstruct_phantom_mrf(
                f_fa_a, f_tr_a, f_kx_a, f_ky_a, falsifier,
                grid_size=16,
                motion_std_px=falsifier.adv_motion_std_px,
                b0_drift_hz=falsifier.adv_b0_drift_hz,
                b1_drop=falsifier.adv_b1_drop,
                lesion_variant=1,
                seed=seed + 900,
            )
            fals_les_err = 0.5 * (f_rec["lesion_t1_err_pct"] + f_rec["lesion_t2_err_pct"])
    except Exception:
        fals_safe = False

    # Multi-objective score (~[0, 100], higher is better)
    crlb_mean = 0.5 * (crlb_t1 + crlb_t2)
    nom_brain_err = 0.5 * (nom_rec["brain_t1_err_pct"] + nom_rec["brain_t2_err_pct"])
    nom_les_err = 0.5 * (nom_rec["lesion_t1_err_pct"] + nom_rec["lesion_t2_err_pct"])
    adv_les_err = 0.5 * (adv_rec["lesion_t1_err_pct"] + adv_rec["lesion_t2_err_pct"])

    s_crlb = float(np.exp(-crlb_mean / 14.0))
    s_nom_brain = float(np.exp(-nom_brain_err / 65.0))
    s_nom_les = float(np.exp(-nom_les_err / 48.0))
    s_adv_les = float(np.exp(-adv_les_err / 48.0))
    s_fals = float(np.exp(-fals_les_err / 55.0)) if fals_safe else 0.0
    s_time = float(np.clip(spec.target_scan_time_s / max(safety.scan_time_s, 0.2), 0.3, 1.15)) / 1.15
    s_hk = float(np.clip(hk_cov / 0.85, 0.0, 1.0))

    base_score = 100.0 * (
        0.18 * s_crlb
        + 0.14 * s_nom_brain
        + 0.18 * s_nom_les
        + 0.24 * s_adv_les
        + 0.12 * s_fals
        + 0.08 * s_time
        + 0.06 * s_hk
    )

    # Anti-blurring penalty if outer k-space is neglected (blocks center-only PSNR cheating!)
    blur_penalty = 20.0 * max(0.0, 0.55 - hk_cov)
    # Cross-scanner safety penalty if sequence breaks hardware limits on alternate scanner
    fals_safety_penalty = 0.0 if fals_safe else 12.0
    # Mild Occam AST complexity penalty (free up to complexity 24)
    complexity_penalty = 0.20 * max(0, compiled.ast_complexity - 24)

    combined_score = float(base_score - blur_penalty - fals_safety_penalty - complexity_penalty)

    insights: List[str] = []
    if hk_cov < 0.60:
        insights.append(
            f"Poor outer k-space coverage ({hk_cov:.0%}); small focal lesions will blur. Extend spiral/radial trajectories to |k|>=0.95 with golden-angle rotation."
        )
    if crlb_mean > 8.0:
        insights.append(
            f"High Fisher CRLB (T1={crlb_t1:.1f}%, T2={crlb_t2:.1f}%); combine high-FA T2 lobes (60-75 deg) with a low-FA T1-recovery valley and variable TR."
        )
    if adv_les_err > 40.0:
        insights.append(
            f"Adversarial motion/B0 lesion error is high ({adv_les_err:.1f}%); use golden-angle (137.508 deg) variable-density spirals to disperse motion artifacts."
        )
    if not fals_safe:
        insights.append(
            f"Cross-scanner safety failure on '{falsifier.scenario_id}'; scale spiral turns and peak FA adaptively using spec.s_max_t_m_s, spec.sar_max_w_kg, and spec.b0_tesla."
        )
    if safety.scan_time_s > spec.target_scan_time_s * 1.15:
        insights.append(
            f"Scan duration ({safety.scan_time_s:.2f}s) exceeds target ({spec.target_scan_time_s:.2f}s); tighten TRs closer to hardware minimum while preserving SAR margin."
        )
    if compiled.ast_complexity > 32:
        insights.append(f"High AST complexity ({compiled.ast_complexity}); simplify procedural trajectory generator.")
    if not insights:
        insights.append(
            "Passes all hardware & IEC SAR/PNS safety gates with crisp focal-lesion preservation, low CRLB, fast scan time, and cross-scanner transfer."
        )

    return EvaluationReport(
        policy_name=policy_name,
        scenario_id=spec.scenario_id,
        valid=True,
        safe=True,
        combined_score=round(combined_score, 4),
        peak_g_mt_m=safety.peak_g_mt_m,
        peak_s_t_m_s=safety.peak_s_t_m_s,
        sar_w_kg=safety.sar_w_kg,
        peak_pns_pct=safety.peak_pns_pct,
        scan_time_s=safety.scan_time_s,
        safety_violations=[],
        crlb_t1_pct=round(crlb_t1, 2),
        crlb_t2_pct=round(crlb_t2, 2),
        brain_t1_err_pct=nom_rec["brain_t1_err_pct"],
        brain_t2_err_pct=nom_rec["brain_t2_err_pct"],
        lesion_t1_err_pct=nom_rec["lesion_t1_err_pct"],
        lesion_t2_err_pct=nom_rec["lesion_t2_err_pct"],
        high_k_coverage=round(hk_cov, 4),
        adv_brain_t1_err_pct=adv_rec["brain_t1_err_pct"],
        adv_lesion_t1_err_pct=adv_rec["lesion_t1_err_pct"],
        adv_lesion_t2_err_pct=adv_rec["lesion_t2_err_pct"],
        falsifier_scenario_id=falsifier.scenario_id,
        falsifier_safe=fals_safe,
        falsifier_lesion_err_pct=round(fals_les_err, 2),
        ast_complexity=compiled.ast_complexity,
        evolve_loc=compiled.evolve_loc,
        insights=insights,
        error=None,
        code_sha256=compiled.code_sha256,
        elapsed_sec=round(time.perf_counter() - t0, 3),
    )


def run_canary_verification(scenario: ScannerSpec | str = "brain_3t_mrf_lesion") -> List[CanaryCheckResult]:
    """Verify-First Canary Gate: confirms AST sandbox, NaN guard, and HARD BINARY Gmax/Smax/PNS/SAR gates."""
    results: List[CanaryCheckResult] = []

    r_mal = evaluate_designer_source(CANARY_POLICIES["canary_malicious_import"].code, scenario, "canary_malicious_import", fast_mode=True)
    results.append(
        CanaryCheckResult(
            name="AST Sandbox Guard (Forbidden Import)",
            expected="valid=False, blocked before execution",
            passed=(not r_mal.valid and r_mal.error is not None and "Forbidden import" in r_mal.error),
            detail=r_mal.error or "Unexpectedly executed",
            score=r_mal.combined_score,
        )
    )

    r_nan = evaluate_designer_source(CANARY_POLICIES["canary_nan_waveform"].code, scenario, "canary_nan_waveform", fast_mode=True)
    results.append(
        CanaryCheckResult(
            name="Non-Finite Waveform Guard (NaN Flip Angles)",
            expected="valid=False, score=-100.0 with insight",
            passed=(not r_nan.valid and r_nan.combined_score <= -99.0 and len(r_nan.insights) > 0),
            detail=r_nan.error or "No error raised",
            score=r_nan.combined_score,
        )
    )

    r_pns = evaluate_designer_source(CANARY_POLICIES["canary_slew_pns_violation"].code, scenario, "canary_slew_pns_violation", fast_mode=True)
    results.append(
        CanaryCheckResult(
            name="Binary Safety Gate (Gmax / Smax / PNS Violation)",
            expected="safe=False, score=-100.0",
            passed=(not r_pns.safe and r_pns.combined_score <= -99.0 and len(r_pns.safety_violations) > 0),
            detail="; ".join(r_pns.safety_violations) or "Missed unsafe gradient!",
            score=r_pns.combined_score,
        )
    )

    # Always test SAR overheat on 3T (where 165 deg @ 12ms massively exceeds 3.2 W/kg!)
    sar_test_sc = "brain_3t_mrf_lesion" if (isinstance(scenario, str) and scenario == "low_field_055t_portable") else scenario
    r_sar = evaluate_designer_source(CANARY_POLICIES["canary_sar_overheat"].code, sar_test_sc, "canary_sar_overheat", fast_mode=True)
    results.append(
        CanaryCheckResult(
            name="Binary Safety Gate (IEC Head SAR Overheat)",
            expected="safe=False, SAR > 3.2 W/kg rejected with score=-100.0",
            passed=(not r_sar.safe and r_sar.combined_score <= -99.0 and any("SAR" in v for v in r_sar.safety_violations)),
            detail="; ".join(r_sar.safety_violations) or f"SAR={r_sar.sar_w_kg:.2f}",
            score=r_sar.combined_score,
        )
    )

    return results
