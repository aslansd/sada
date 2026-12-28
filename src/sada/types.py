from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class ScannerSpec:
    """Clinical MRI scanner hardware, safety, and protocol specification."""

    scenario_id: str
    name: str
    description: str
    clinical_context: str
    b0_tesla: float
    n_tr: int
    n_samples: int
    k_max_cyc_m: float
    dt_readout_s: float
    te_ms: float
    # Hard IEC / hardware safety limits (enforced by binary gate)
    g_max_mt_m: float
    s_max_t_m_s: float
    sar_max_w_kg: float
    pns_max_pct: float
    target_scan_time_s: float
    # Acquisition noise and adversarial falsification conditions
    noise_std: float
    adv_motion_std_px: float
    adv_b0_drift_hz: float
    adv_b1_drop: float
    # Reference tissue (T1_ms, T2_ms) tuples for Fisher CRLB (GM, WM, Focal Lesion)
    crlb_tissues: Tuple[Tuple[float, float], ...]
    falsifier_scenario_id: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SafetyReport:
    """Deterministic hardware and physiological IEC safety verification result."""

    safe: bool
    peak_g_mt_m: float
    peak_s_t_m_s: float
    sar_w_kg: float
    peak_pns_pct: float
    scan_time_s: float
    g_margin_pct: float
    s_margin_pct: float
    sar_margin_pct: float
    pns_margin_pct: float
    violations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MRISimulationResult:
    """Full Bloch + 2D non-Cartesian k-space reconstruction output for visualization."""

    scenario_id: str
    policy_name: str
    safety: SafetyReport
    crlb_t1_pct: float
    crlb_t2_pct: float
    brain_t1_err_pct: float
    brain_t2_err_pct: float
    lesion_t1_err_pct: float
    lesion_t2_err_pct: float
    high_k_coverage: float
    fa_deg: List[float]
    tr_ms: List[float]
    kx_norm: List[List[float]]
    ky_norm: List[List[float]]
    g_peak_per_tr: List[float]
    pns_per_tr: List[float]
    t1_true: List[List[float]]
    t1_hat: List[List[float]]
    t2_true: List[List[float]]
    t2_hat: List[List[float]]
    lesion_mask: List[List[int]]
    brain_mask: List[List[int]]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


@dataclass
class EvaluationReport:
    """Multi-objective AlphaEvolve evaluation report with hard binary safety gate."""

    policy_name: str
    scenario_id: str
    valid: bool
    safe: bool
    combined_score: float
    # Safety metrics
    peak_g_mt_m: float
    peak_s_t_m_s: float
    sar_w_kg: float
    peak_pns_pct: float
    scan_time_s: float
    safety_violations: List[str]
    # Primary quantitative MRI metrics (CRLB + nominal brain/lesion recon)
    crlb_t1_pct: float
    crlb_t2_pct: float
    brain_t1_err_pct: float
    brain_t2_err_pct: float
    lesion_t1_err_pct: float
    lesion_t2_err_pct: float
    high_k_coverage: float
    # Adversarial falsifier (motion + B0 drift + B1 inhomogeneity + unseen lesions)
    adv_brain_t1_err_pct: float
    adv_lesion_t1_err_pct: float
    adv_lesion_t2_err_pct: float
    # Cross-scanner hardware transfer falsifier
    falsifier_scenario_id: str
    falsifier_safe: bool
    falsifier_lesion_err_pct: float
    # Interpretability & provenance
    ast_complexity: int
    evolve_loc: int
    insights: List[str] = field(default_factory=list)
    error: Optional[str] = None
    code_sha256: str = ""
    elapsed_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_alphaevolve_metrics(self) -> Dict[str, Any]:
        """Scalar maximization metrics + structured insights for Google Cloud AlphaEvolve."""
        return {
            "combined_score": round(self.combined_score, 6),
            "safe": 1.0 if self.safe else 0.0,
            "neg_crlb_mean_pct": round(-0.5 * (self.crlb_t1_pct + self.crlb_t2_pct), 4),
            "neg_lesion_err_pct": round(-0.5 * (self.lesion_t1_err_pct + self.lesion_t2_err_pct), 4),
            "neg_adv_lesion_err_pct": round(-0.5 * (self.adv_lesion_t1_err_pct + self.adv_lesion_t2_err_pct), 4),
            "neg_scan_time_s": round(-self.scan_time_s, 4),
            "high_k_coverage": round(self.high_k_coverage, 4),
            "neg_sar_w_kg": round(-self.sar_w_kg, 4),
            "neg_pns_pct": round(-self.peak_pns_pct, 4),
            "neg_ast_complexity": float(-self.ast_complexity),
            "valid": 1.0 if self.valid else 0.0,
            "insights": " | ".join(self.insights),
        }


@dataclass
class CanaryCheckResult:
    name: str
    expected: str
    passed: bool
    detail: str
    score: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvolutionRecord:
    generation: int
    island: int
    candidate_id: str
    parent_id: Optional[str]
    mutation_note: str
    combined_score: float
    safe: bool
    crlb_mean_pct: float
    adv_lesion_err_pct: float
    scan_time_s: float
    sar_w_kg: float
    peak_pns_pct: float
    ast_complexity: int
    valid: bool
    code: str
    insights: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
