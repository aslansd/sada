import numpy as np
from sada.bloch_sim import compute_crlb, compute_high_k_coverage, run_mri_simulation, verify_hardware_safety
from sada.policies import BUNDLED_POLICIES, CANARY_POLICIES
from sada.sandbox import compile_designer_source
from sada.scenarios import get_scenario


def test_champion_passes_all_hardware_safety_gates_across_scanners():
    designer = compile_designer_source(BUNDLED_POLICIES["sada_evo_v1"].code)
    for sc_id in ["brain_3t_mrf_lesion", "low_field_055t_portable", "motion_prone_pediatric_3t"]:
        spec = get_scenario(sc_id)
        fa, tr, kx, ky = designer.designer_fn(spec)
        safety, g_tr, pns_tr = verify_hardware_safety(fa, tr, kx, ky, spec)
        assert safety.safe is True, safety.violations
        assert safety.peak_g_mt_m <= spec.g_max_mt_m
        assert safety.peak_s_t_m_s <= spec.s_max_t_m_s
        assert safety.sar_w_kg <= spec.sar_max_w_kg
        assert safety.peak_pns_pct <= spec.pns_max_pct
        assert len(g_tr) == spec.n_tr and len(pns_tr) == spec.n_tr
        assert compute_high_k_coverage(np.asarray(kx), np.asarray(ky)) > 0.70


def test_binary_safety_gate_catches_pns_and_sar_violations():
    spec = get_scenario("brain_3t_mrf_lesion")
    pns_des = compile_designer_source(CANARY_POLICIES["canary_slew_pns_violation"].code)
    sar_des = compile_designer_source(CANARY_POLICIES["canary_sar_overheat"].code)

    s_pns, _, _ = verify_hardware_safety(*pns_des.designer_fn(spec), spec)
    s_sar, _, _ = verify_hardware_safety(*sar_des.designer_fn(spec), spec)

    assert s_pns.safe is False and any("PNS" in v for v in s_pns.violations)
    assert s_sar.safe is False and any("SAR" in v for v in s_sar.violations)


def test_bloch_crlb_and_full_simulation():
    spec = get_scenario("brain_3t_mrf_lesion")
    des = compile_designer_source(BUNDLED_POLICIES["sada_evo_v1"].code)
    fa, tr, _, _ = des.designer_fn(spec)
    c1, c2 = compute_crlb(np.asarray(fa), np.asarray(tr), spec)
    assert 0.5 < c1 < 15.0 and 0.5 < c2 < 15.0

    sim = run_mri_simulation(spec, des.designer_fn, "sada_evo_v1", adversarial=True, grid_size=16, seed=42)
    assert sim.safety.safe is True
    assert len(sim.t1_true) == 16 and len(sim.t1_hat) == 16
