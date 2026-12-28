from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class PolicySpec:
    policy_id: str
    name: str
    category: str
    description: str
    code: str


POLICY_SKELETON = '''"""Sada AlphaEvolve Quantitative MRI Pulse Sequence & k-Space Generator."""
import math
import numpy as np

# EVOLVE-BLOCK-START
{body}
# EVOLVE-BLOCK-END
'''


def wrap_skeleton(body: str) -> str:
    return POLICY_SKELETON.format(body=body.strip())


CARTESIAN_FIXED_CODE = wrap_skeleton('''
def design_sequence(spec):
    """Standard fixed-flip-angle Cartesian phase-encoded acquisition (baseline)."""
    n_tr, n_s = spec.n_tr, spec.n_samples
    fa = np.full(n_tr, 28.0)
    tr = np.full(n_tr, 22.0)
    kx = np.tile(np.linspace(-0.92, 0.92, n_s), (n_tr, 1))
    ky = np.tile(np.linspace(-0.92, 0.92, n_tr)[:, None], (1, n_s))
    return fa, tr, kx, ky
''')

RADIAL_RAMP_CODE = wrap_skeleton('''
def design_sequence(spec):
    """Linear flip-angle ramp with sequential uniform-angle radial spokes."""
    n_tr, n_s = spec.n_tr, spec.n_samples
    idx = np.arange(n_tr)
    fa = np.linspace(10.0, 56.0, n_tr)
    tr = np.full(n_tr, 17.5)
    angles = np.pi * idx / n_tr
    r = np.linspace(-0.95, 0.95, n_s)
    kx = r[None, :] * np.cos(angles[:, None])
    ky = r[None, :] * np.sin(angles[:, None])
    return fa, tr, kx, ky
''')

CLASSIC_MRF_SPIRAL_CODE = wrap_skeleton('''
def design_sequence(spec):
    """Classic sinusoidal MRF flip-angle train with sequential uniform-angle spiral arms."""
    n_tr, n_s = spec.n_tr, spec.n_samples
    idx = np.arange(n_tr)
    u = np.linspace(0.0, 1.0, n_s)
    fa = 10.0 + 46.0 * np.abs(np.sin(np.pi * idx / 24.0))
    tr = 14.0 + 2.5 * np.sin(2.0 * np.pi * idx / 16.0)
    r = 0.96 * (u ** 0.88)
    theta = 2.0 * np.pi * 1.9 * u
    phi = 2.0 * np.pi * idx / n_tr
    kx = r[None, :] * np.cos(theta[None, :] + phi[:, None])
    ky = r[None, :] * np.sin(theta[None, :] + phi[:, None])
    return fa, tr, kx, ky
''')

SADA_EVO_V1_CODE = wrap_skeleton('''
def design_sequence(spec):
    """AlphaEvolve Champion (Sada-Evo-v1):
    SAR-aware dual-lobe adiabatic-recovery MRF flip-angle train + variable-TR
    paired with golden-angle slew-adaptive variable-density spiral trajectories.
    """
    n_tr, n_s = spec.n_tr, spec.n_samples
    idx = np.arange(n_tr, dtype=np.float64)
    u = np.linspace(0.0, 1.0, n_s)

    # Hardware-adaptive SAR & gradient scaling (respects both 3T pediatric & 0.55T low-field limits)
    b0_sq = max((spec.b0_tesla / 3.0) ** 2, 0.08)
    sar_headroom = min(1.0, math.sqrt((spec.sar_max_w_kg / 3.2) / b0_sq))
    peak_fa = min(74.0, 62.0 * sar_headroom + 12.0)

    # Dual high-FA T2-encoding lobes separated by a low-FA T1-recovery valley (maximizes Fisher orthogonality)
    fa = np.zeros(n_tr, dtype=np.float64)
    split1 = int(round(0.39 * n_tr))
    split2 = int(round(0.55 * n_tr))
    fa[:split1] = 11.0 + (peak_fa - 11.0) * (np.sin(np.pi * np.linspace(0.0, 1.0, split1)) ** 1.15)
    fa[split1:split2] = 7.5
    fa[split2:] = 13.0 + (peak_fa - 13.0) * (np.sin(np.pi * np.linspace(0.0, 1.0, n_tr - split2)) ** 1.08)

    # Compact variable-TR modulation (stays safely above hardware min TR while minimizing scan time)
    min_tr = max(11.8, spec.te_ms + spec.n_samples * spec.dt_readout_s * 1000.0 + 1.4)
    tr = min_tr + 3.8 * (0.5 - 0.5 * np.cos(2.0 * np.pi * idx / 24.0))

    # Golden-angle (137.508 deg) slew-friendly variable-density spiral for motion resilience & fine lesion detail
    turns = 1.85 if spec.s_max_t_m_s >= 110.0 else 1.45
    r = 0.98 * (0.34 * (u ** 1.12) + 0.66 * (u ** 1.62))
    theta = 2.0 * np.pi * turns * (u ** 1.06)
    phi = np.deg2rad(137.507764) * idx
    kx = r[None, :] * np.cos(theta[None, :] + phi[:, None])
    ky = r[None, :] * np.sin(theta[None, :] + phi[:, None])
    return fa, tr, kx, ky
''')

# Verify-First Canary Traps
CANARY_MALICIOUS_CODE = wrap_skeleton('''
import os
def design_sequence(spec):
    """CANARY: Forbidden os import (must be blocked by AST sandbox)."""
    return np.full(spec.n_tr, 20.0), np.full(spec.n_tr, 16.0), np.zeros((spec.n_tr, spec.n_samples)), np.zeros((spec.n_tr, spec.n_samples))
''')

CANARY_NAN_WAVEFORM_CODE = wrap_skeleton('''
def design_sequence(spec):
    """CANARY: Returns NaN flip angles (must fail cleanly with structured insight)."""
    fa = np.full(spec.n_tr, float("nan"))
    tr = np.full(spec.n_tr, 15.0)
    z = np.zeros((spec.n_tr, spec.n_samples))
    return fa, tr, z, z
''')

CANARY_SLEW_PNS_CODE = wrap_skeleton('''
def design_sequence(spec):
    """CANARY: Ultra-fast 9-turn spiral violating Gmax, Smax, and IEC PNS limits (must be gated to safe=False)."""
    n_tr, n_s = spec.n_tr, spec.n_samples
    u = np.linspace(0.0, 1.0, n_s)
    fa = np.full(n_tr, 35.0)
    tr = np.full(n_tr, 15.0)
    th = 2.0 * np.pi * 9.0 * u
    kx = np.tile(u * np.cos(th), (n_tr, 1))
    ky = np.tile(u * np.sin(th), (n_tr, 1))
    return fa, tr, kx, ky
''')

CANARY_SAR_OVERHEAT_CODE = wrap_skeleton('''
def design_sequence(spec):
    """CANARY: Continuous 165-deg RF pulses at minimal TR violating IEC 3.2 W/kg head SAR limit."""
    n_tr, n_s = spec.n_tr, spec.n_samples
    fa = np.full(n_tr, 165.0)
    tr = np.full(n_tr, 12.0)
    kx = np.tile(np.linspace(-0.5, 0.5, n_s), (n_tr, 1))
    ky = np.zeros((n_tr, n_s))
    return fa, tr, kx, ky
''')

BUNDLED_POLICIES: Dict[str, PolicySpec] = {
    "cartesian_fixed_fa": PolicySpec(
        policy_id="cartesian_fixed_fa",
        name="Cartesian Fixed-FA Baseline",
        category="baseline",
        description="Constant 28-deg flip angle, fixed 22 ms TR, Cartesian line-by-line k-space. Slow with severe T2/lesion error.",
        code=CARTESIAN_FIXED_CODE,
    ),
    "radial_linear_ramp": PolicySpec(
        policy_id="radial_linear_ramp",
        name="Radial Linear-Ramp Baseline",
        category="baseline",
        description="Sequential uniform-angle radial spokes with linear 10->56 deg flip-angle ramp. Weak motion & T1/T2 separability.",
        code=RADIAL_RAMP_CODE,
    ),
    "classic_mrf_spiral": PolicySpec(
        policy_id="classic_mrf_spiral",
        name="Classic Sequential MRF Spiral",
        category="baseline",
        description="Jiang/Ma-style sinusoidal MRF flip-angle train with sequential uniform-angle spirals. Vulnerable to motion & focal lesion aliasing.",
        code=CLASSIC_MRF_SPIRAL_CODE,
    ),
    "sada_evo_v1": PolicySpec(
        policy_id="sada_evo_v1",
        name="Sada-Evo-v1 (AlphaEvolve Champion)",
        category="evolved",
        description="SAR-adaptive dual-lobe adiabatic-recovery MRF train + variable-TR paired with golden-angle slew-limited variable-density spirals.",
        code=SADA_EVO_V1_CODE,
    ),
}

CANARY_POLICIES: Dict[str, PolicySpec] = {
    "canary_malicious_import": PolicySpec(
        policy_id="canary_malicious_import",
        name="Canary: AST Sandbox Escape",
        category="canary",
        description="Must be blocked by AST validator before execution.",
        code=CANARY_MALICIOUS_CODE,
    ),
    "canary_nan_waveform": PolicySpec(
        policy_id="canary_nan_waveform",
        name="Canary: NaN Waveform Fault",
        category="canary",
        description="Must be caught as invalid with an actionable insight.",
        code=CANARY_NAN_WAVEFORM_CODE,
    ),
    "canary_slew_pns_violation": PolicySpec(
        policy_id="canary_slew_pns_violation",
        name="Canary: Gmax / Smax / PNS Safety Violation",
        category="canary",
        description="Hard binary safety gate must reject unsafe gradient/PNS sequence with score -100.0.",
        code=CANARY_SLEW_PNS_CODE,
    ),
    "canary_sar_overheat": PolicySpec(
        policy_id="canary_sar_overheat",
        name="Canary: IEC Head SAR Overheating Violation",
        category="canary",
        description="Hard binary safety gate must reject sequence exceeding 3.2 W/kg SAR with score -100.0.",
        code=CANARY_SAR_OVERHEAT_CODE,
    ),
}


def get_policy(policy_id: str) -> PolicySpec:
    if policy_id in BUNDLED_POLICIES:
        return BUNDLED_POLICIES[policy_id]
    if policy_id in CANARY_POLICIES:
        return CANARY_POLICIES[policy_id]
    raise KeyError(f"Unknown policy '{policy_id}'.")


def list_policies(include_canaries: bool = False) -> List[PolicySpec]:
    items = list(BUNDLED_POLICIES.values())
    if include_canaries:
        items.extend(CANARY_POLICIES.values())
    return items
