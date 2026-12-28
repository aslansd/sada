from __future__ import annotations

from typing import Dict, List

from sada.types import ScannerSpec


SCENARIOS: Dict[str, ScannerSpec] = {
    "brain_3t_mrf_lesion": ScannerSpec(
        scenario_id="brain_3t_mrf_lesion",
        name="3T Clinical Brain MRF + Focal White-Matter Lesions",
        description=(
            "Standard 3T neuroimaging scanner (Gmax=45 mT/m, Smax=150 T/m/s, SAR<=3.2 W/kg, PNS<=100%) "
            "mapping quantitative T1/T2 across GM, WM, CSF, and small focal MS lesions & microbleeds "
            "under adversarial head motion and B0 off-resonance."
        ),
        clinical_context="Multiple sclerosis focal white-matter plaque & cerebral microbleed quantitative T1/T2 mapping at 3T",
        b0_tesla=3.0,
        n_tr=48,
        n_samples=64,
        k_max_cyc_m=320.0,
        dt_readout_s=9.0e-5,
        te_ms=4.5,
        g_max_mt_m=45.0,
        s_max_t_m_s=150.0,
        sar_max_w_kg=3.2,
        pns_max_pct=100.0,
        target_scan_time_s=0.72,
        noise_std=0.014,
        adv_motion_std_px=0.38,
        adv_b0_drift_hz=28.0,
        adv_b1_drop=0.14,
        crlb_tissues=((1330.0, 85.0), (830.0, 68.0), (1680.0, 155.0)),
        falsifier_scenario_id="low_field_055t_portable",
    ),
    "low_field_055t_portable": ScannerSpec(
        scenario_id="low_field_055t_portable",
        name="0.55T Portable Low-Field Neuro Scanner",
        description=(
            "Constrained portable low-field MRI (Gmax=26 mT/m, Smax=85 T/m/s, PNS<=85%, lower SNR, "
            "higher B0 drift, shorter brain T1). Tests hardware-adaptive gradient scaling and noise resilience."
        ),
        clinical_context="Point-of-care ICU stroke & white-matter lesion screening on 0.55T portable MRI",
        b0_tesla=0.55,
        n_tr=48,
        n_samples=64,
        k_max_cyc_m=260.0,
        dt_readout_s=9.5e-5,
        te_ms=4.5,
        g_max_mt_m=26.0,
        s_max_t_m_s=85.0,
        sar_max_w_kg=3.2,
        pns_max_pct=85.0,
        target_scan_time_s=0.75,
        noise_std=0.022,
        adv_motion_std_px=0.30,
        adv_b0_drift_hz=42.0,
        adv_b1_drop=0.10,
        crlb_tissues=((720.0, 92.0), (490.0, 74.0), (1050.0, 160.0)),
        falsifier_scenario_id="brain_3t_mrf_lesion",
    ),
    "motion_prone_pediatric_3t": ScannerSpec(
        scenario_id="motion_prone_pediatric_3t",
        name="3T Motion-Prone Pediatric Brain (Strict PNS 80%)",
        description=(
            "Rapid pediatric neuroimaging protocol with stricter PNS comfort ceiling (80%), tighter SAR "
            "(2.6 W/kg), shorter scan target (0.65s), and heavy intermittent head motion (0.55 px) plus B1 drop."
        ),
        clinical_context="Unsedated pediatric neuro-oncology & myelin-water quantitative T1/T2 imaging",
        b0_tesla=3.0,
        n_tr=48,
        n_samples=64,
        k_max_cyc_m=300.0,
        dt_readout_s=9.0e-5,
        te_ms=4.5,
        g_max_mt_m=40.0,
        s_max_t_m_s=130.0,
        sar_max_w_kg=2.6,
        pns_max_pct=80.0,
        target_scan_time_s=0.65,
        noise_std=0.016,
        adv_motion_std_px=0.55,
        adv_b0_drift_hz=32.0,
        adv_b1_drop=0.18,
        crlb_tissues=((1380.0, 95.0), (920.0, 78.0), (1750.0, 165.0)),
        falsifier_scenario_id="low_field_055t_portable",
    ),
}


def get_scenario(scenario_id: str) -> ScannerSpec:
    if scenario_id not in SCENARIOS:
        avail = ", ".join(sorted(SCENARIOS.keys()))
        raise KeyError(f"Unknown scenario '{scenario_id}'. Available: {avail}")
    return SCENARIOS[scenario_id]


def list_scenarios() -> List[ScannerSpec]:
    return [SCENARIOS[k] for k in SCENARIOS]
