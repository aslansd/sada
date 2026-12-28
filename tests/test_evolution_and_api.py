import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest
from fastapi.testclient import TestClient

from sada.backends import (
    apply_search_replace_diff,
    export_google_alphaevolve_bundle,
    run_local_island_evolution,
)
from sada.cli import main as cli_main
from sada.policies import BUNDLED_POLICIES, CANARY_POLICIES
from sada.provenance import build_provenance_receipt, record_provenance_receipt
from sada.pulseq_export import export_pulseq_sequence
from sada.server import create_app


def test_search_replace_diff_applier():
    src = BUNDLED_POLICIES["cartesian_fixed_fa"].code
    diff = """<<<<<<< SEARCH
    fa = np.full(n_tr, 28.0)
=======
    fa = np.full(n_tr, 32.0)
>>>>>>> REPLACE"""
    updated = apply_search_replace_diff(src, diff)
    assert updated is not None and "np.full(n_tr, 32.0)" in updated


def test_local_island_evolution_improves_and_stays_safe():
    res = run_local_island_evolution(
        scenario_id="brain_3t_mrf_lesion",
        seed_code=BUNDLED_POLICIES["classic_mrf_spiral"].code,
        generations=2,
        n_islands=2,
        candidates_per_gen=2,
        llm_mode="none",
        seed=42,
        fast_mode=True,
    )
    assert res["canary_all_passed"] is True
    assert res["best_candidate"]["safe"] is True
    assert res["best_candidate"]["combined_score"] > res["seed_score"]
    assert res["heldout_verification"]["safe"] is True


def test_hardened_gemini_backend_handles_valid_and_empty_parts():
    # 1. Valid response with thought part + SEARCH/REPLACE text part
    fake_ok = MagicMock()
    fake_ok.__enter__.return_value.read.return_value = json.dumps({
        "candidates": [{
            "content": {
                "parts": [
                    {"thought": True, "text": "internal thought"},
                    {"text": "<<<<<<< SEARCH\n    fa = np.full(n_tr, 28.0)\n=======\n    fa = np.full(n_tr, 34.0)\n>>>>>>> REPLACE"}
                ]
            }
        }]
    }).encode("utf-8")

    with patch("urllib.request.urlopen", return_value=fake_ok) as m_open:
        res = run_local_island_evolution(
            scenario_id="brain_3t_mrf_lesion",
            seed_code=BUNDLED_POLICIES["cartesian_fixed_fa"].code,
            generations=1,
            n_islands=1,
            candidates_per_gen=1,
            llm_mode="gemini",
            gemini_model="gemini-helium",
            gemini_thinking_level="low",
            gemini_api_key="TEST_KEY",
            fast_mode=True,
        )
        assert res["backend"] == "local_island_gemini"
        assert any("gemini(gemini-helium/low) diff" in r["mutation_note"] for r in res["lineage"])
        assert m_open.call_args[0][0].get_header("X-goog-api-key") == "TEST_KEY"

    # 2. Missing 'parts' key in candidate must NOT raise KeyError (hardened!)
    fake_empty = MagicMock()
    fake_empty.__enter__.return_value.read.return_value = json.dumps({"candidates": [{"content": {}}]}).encode("utf-8")
    with patch("urllib.request.urlopen", return_value=fake_empty):
        res2 = run_local_island_evolution(
            scenario_id="brain_3t_mrf_lesion",
            seed_code=BUNDLED_POLICIES["cartesian_fixed_fa"].code,
            generations=1,
            n_islands=1,
            candidates_per_gen=1,
            llm_mode="gemini",
            gemini_api_key="TEST_KEY",
            fast_mode=True,
        )
        assert res2["heldout_verification"]["safe"] is True


def test_pulseq_safety_gated_export_and_provenance(tmp_path: Path):
    # Safe champion exports valid Pulseq v1.4.0 .seq with MD5 signature
    ps = export_pulseq_sequence(BUNDLED_POLICIES["sada_evo_v1"].code, "brain_3t_mrf_lesion", tmp_path / "ps_out")
    seq_txt = Path(ps["files"][0]).read_text(encoding="utf-8")
    assert "[VERSION]" in seq_txt and "[BLOCKS]" in seq_txt and "[SIGNATURE]" in seq_txt

    # Unsafe SAR overheat sequence MUST be refused by Pulseq exporter!
    with pytest.raises(ValueError):
        export_pulseq_sequence(CANARY_POLICIES["canary_sar_overheat"].code, "brain_3t_mrf_lesion", tmp_path / "ps_bad")

    ae = export_google_alphaevolve_bundle(output_dir=tmp_path / "ae_out", scenario_id="brain_3t_mrf_lesion")
    for f in ae["files"]:
        assert Path(f).exists()

    receipt = build_provenance_receipt("unit_test", "brain_3t_mrf_lesion", "sada_evo_v1", "abc123", {"combined_score": 60.0})
    rec = record_provenance_receipt(receipt, ledger_path=tmp_path / "ledger.jsonl")
    assert Path(rec["ledger_path"]).exists() and len(rec["receipt_sha256"]) == 64


def test_fastapi_endpoints_and_cli(tmp_path: Path):
    app = create_app()
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/api/health").json()["status"] == "ok"
    assert len(client.get("/api/scenarios").json()["scenarios"]) == 3
    assert len(client.get("/api/policies").json()["policies"]) == 4

    r_can = client.get("/api/verify-canary?scenario_id=brain_3t_mrf_lesion")
    assert r_can.status_code == 200 and r_can.json()["all_passed"] is True

    r_sim = client.post(
        "/api/simulate",
        json={"scenario_id": "brain_3t_mrf_lesion", "policy_name": "sada_evo_v1", "grid_size": 16},
    )
    assert r_sim.status_code == 200
    assert r_sim.json()["simulation"]["safety"]["safe"] is True

    assert cli_main(["export-ae", "--out-dir", str(tmp_path / "cli_ae")]) == 0
    assert cli_main(["export-pulseq", "--out-dir", str(tmp_path / "cli_ps")]) == 0
