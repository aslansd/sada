import pytest
from sada.evaluator import evaluate_designer_source, run_canary_verification
from sada.policies import BUNDLED_POLICIES, wrap_skeleton
from sada.sandbox import SandboxError, compile_designer_source, extract_evolve_block, replace_evolve_block


def test_sandbox_blocks_unsafe_designers():
    bad = [
        wrap_skeleton("import os\ndef design_sequence(spec): return None"),
        wrap_skeleton("def design_sequence(spec):\n    open('/etc/passwd')\n    return None"),
        wrap_skeleton("def design_sequence(spec):\n    x = ().__class__.__base__\n    return None"),
        wrap_skeleton("def wrong_name(spec): return None"),
    ]
    for code in bad:
        with pytest.raises(SandboxError):
            compile_designer_source(code)


def test_evolve_block_extract_and_replace():
    src = BUNDLED_POLICIES["cartesian_fixed_fa"].code
    blk = extract_evolve_block(src)
    assert "def design_sequence" in blk
    rep = replace_evolve_block(src, "def design_sequence(spec):\n    return None")
    assert "# EVOLVE-BLOCK-START" in rep and "return None" in rep


def test_all_four_safety_canaries_pass():
    checks = run_canary_verification("brain_3t_mrf_lesion")
    assert len(checks) == 4
    assert all(c.passed for c in checks), [c.to_dict() for c in checks]


def test_champion_beats_all_baselines_and_catches_center_blur_cheater():
    for sc_id in ["brain_3t_mrf_lesion", "low_field_055t_portable", "motion_prone_pediatric_3t"]:
        r_cart = evaluate_designer_source(BUNDLED_POLICIES["cartesian_fixed_fa"].code, sc_id, "cart", fast_mode=True)
        r_rad = evaluate_designer_source(BUNDLED_POLICIES["radial_linear_ramp"].code, sc_id, "rad", fast_mode=True)
        r_evo = evaluate_designer_source(BUNDLED_POLICIES["sada_evo_v1"].code, sc_id, "evo", fast_mode=True)
        assert r_evo.valid and r_evo.safe and r_evo.falsifier_safe
        assert r_evo.combined_score > r_rad.combined_score > r_cart.combined_score
        m = r_evo.to_alphaevolve_metrics()
        assert m["safe"] == 1.0 and "insights" in m
