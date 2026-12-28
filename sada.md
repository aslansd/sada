# sada (`sada-mri`) v0.1.0 — AlphaEvolve Quantitative MRI Pulse & $k$-Space Safety Workbench

**Turan-Cybernetics AlphaEvolve Workstation #3**  
*Name origin:* **صدا** (Persian) / **səda** (Azerbaijani) / **seda** (Turkish) — *echo, resonance, spin echo*  
*Package:* `sada-mri` · *CLI:* `sada` · *Port:* `8783` · *Repository:* `https://github.com/aslansd/sada` · *License:* MIT

---

## 1. Overview & Scientific Motivation

Quantitative MRI techniques such as **MR Fingerprinting (MRF)** simultaneously map tissue $T_1$ and $T_2$ relaxation times in a fraction of conventional scan durations, but designing optimal flip-angle/TR trains alongside non-Cartesian 2D $k$-space trajectories is a tightly constrained, non-convex inverse problem governed by scanner physics: peak gradient amplitude ($G_{\max}$), slew rate ($S_{\max}$), IEC head Specific Absorption Rate (SAR $\le 3.2\text{ W/kg}$), and IEC 60601-2-33 Peripheral Nerve Stimulation (PNS $\le 100\%$).

`sada` evolves compact, human-readable procedural pulse-sequence & $k$-space trajectory generators (`def design_sequence(spec) -> (fa_deg, tr_ms, kx_norm, ky_norm)`) inside `# EVOLVE-BLOCK-START ... # EVOLVE-BLOCK-END` against an immutable **hard binary safety gate** and an **adversarial motion, $B_0$ drift, $B_1^+$ drop, and focal white-matter lesion falsifier**.

---

## 2. Package Architecture (`sada.zip` / `install_sada.py`)

| File | Responsibility |
| :--- | :--- |
| `pyproject.toml` | PEP 639 + Hatchling (`>=1.26.0`) package config (`sada-mri`), optional extras (`dev`, `provenance`, `cloud`), `sada` console script |
| `src/sada/types.py` | `ScannerSpec`, `SafetyReport`, `MRISimulationResult`, `EvaluationReport` (`to_alphaevolve_metrics()`), `CanaryCheckResult`, `EvolutionRecord` |
| `src/sada/scenarios.py` | 3 clinical scanner scenarios: `brain_3t_mrf_lesion` (3T clinical head), `low_field_055t_portable` (0.55T portable ICU), and `motion_prone_pediatric_3t` (3T strict 80% PNS & heavy motion) |
| `src/sada/bloch_sim.py` | Immutable hardware/IEC safety verifier ($G_{\max}, S_{\max}, \text{SAR}$, chronaxie PNS), 5-isochromat vectorized Bloch IR-FISP simulator, analytical Fisher CRLB, outer $k$-space coverage metric, and batched non-Cartesian subspace CG reconstruction + dictionary matching |
| `src/sada/sandbox.py` | AST safety sandbox & complexity/LOC counter blocking forbidden imports, dunders, and I/O |
| `src/sada/policies.py` | 3 baselines (`cartesian_fixed_fa`, `radial_linear_ramp`, `classic_mrf_spiral`), 4 Verify-First Safety Canaries, and bundled AlphaEvolve champion (`sada_evo_v1`) |
| `src/sada/evaluator.py` | 4-stage cascaded evaluator: AST & Hard Binary Safety Gate $\to$ Bloch CRLB & Nominal Recon $\to$ Adversarial Motion/$B_0$/$B_1$/Unseen-Lesion Falsifier $\to$ Cross-Scanner Hardware Falsifier |
| `src/sada/backends.py` | Pluggable 4-mode backend: Replay Audit, Offline AST Islands (`--llm none`), **Hardened Gemini API Diff** (`--llm gemini`, safe `candidates/parts` parsing + AI Studio/Vertex Express auto-fallback), Local Ollama Diff (`--llm ollama`), and Google Cloud AlphaEvolve GA bundle exporter (`gemini-4-carbon`) |
| `src/sada/pulseq_export.py` | Safety-gated **Pulseq v1.4.0 `.seq`** ASCII exporter (with MD5 signature + PyPulseq inspection helper); refuses to export unsafe sequences |
| `src/sada/provenance.py` | SHA-256 `daftar`-compatible provenance ledger (`runs/sada_provenance.jsonl`) |
| `src/sada/cli.py` | CLI commands: `sada verify`, `sada eval`, `sada evolve`, `sada export-ae`, `sada export-pulseq`, `sada serve` |
| `src/sada/server.py` + `static/index.html` | Zero-CDN offline FastAPI workbench (port `8783`) with 2D $k$-space canvas, FA/TR/PNS pulse plot, ground-truth vs. adversarial reconstructed $T_1$/$T_2$ brain phantom canvases with focal-lesion outlines, live hardware safety gauges, Pareto frontier, and Gemini/Ollama/AST evolution controls |
| `tests/*.py` | 12 automated tests covering Bloch physics, binary safety gates, AST sandbox, 4/4 Canaries, cross-scanner falsification, hardened Gemini backend (including missing `parts` resilience), safety-gated Pulseq export, CLI, and FastAPI routes |

---

## 3. Verified Safety Canary Gate & Cross-Scanner Benchmarks

* **Tests:** 12/12 passed (`test_bloch_and_safety.py`, `test_sandbox_evaluator.py`, `test_evolution_and_api.py`).
* **Canary Gate (4/4 Passed):**
  1. **AST Sandbox Guard:** Blocks `import os` before execution (`score = -100.0`).
  2. **Non-Finite Waveform Guard:** Rejects `NaN` flip angles cleanly (`score = -100.0`).
  3. **Binary Safety Gate ($G_{\max}/S_{\max}/\text{PNS}$):** Rejects 9-turn ultra-fast spiral (`G=71.9>45.0 mT/m`, `S=688.0>150.0 T/m/s`, `PNS=954.4%>100%`, `safe=False`, `score=-100.0`).
  4. **Binary Safety Gate (IEC Head SAR):** Rejects continuous $165^\circ$ RF overheat (`SAR=30.87>3.20 W/kg`, `safe=False`, `score=-100.0`).

### Verified Cross-Scanner Leaderboards (`sada verify --fast`)

| Scanner Scenario | Policy | Safe | Combined Score | CRLB T1/T2 | Adv. Lesion T1/T2 | Cross-Scanner Safe | SAR (W/kg) | PNS (%) | Scan Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`brain_3t_mrf_lesion`** | **`sada_evo_v1`** | **PASS** | **59.30** | **5.2 / 5.0%** | **46.8 / 40.2%** | **PASS** | **2.55** | **46.7%** | **0.66s** |
| | `radial_linear_ramp` | PASS | 38.68 | 3.5 / 9.0% | 67.1 / 40.2% | PASS | 1.15 | 26.4% | 0.84s |
| | `classic_mrf_spiral` | PASS | 29.19 | 5.2 / 6.0% | 75.6 / 126.1% | FAIL | 1.89 | 44.5% | 0.67s |
| | `cartesian_fixed_fa` | PASS | 25.84 | 3.0 / 5.7% | 65.8 / 288.5% | PASS | 0.61 | 30.8% | 1.06s |
| **`low_field_055t_portable`** | **`sada_evo_v1`** | **PASS** | **54.78** | **4.7 / 8.0%** | **78.4 / 60.2%** | **PASS** | **0.09** | **21.4%** | **0.67s** |
| | `radial_linear_ramp` | PASS | 32.72 | 3.1 / 13.1% | 105.1 / 61.0% | PASS | 0.04 | 20.9% | 0.84s |
| | `cartesian_fixed_fa` | PASS | 26.11 | 3.5 / 8.8% | 56.2 / 653.4% | PASS | 0.02 | 24.5% | 1.06s |
| | `classic_mrf_spiral` | FAIL | -100.00 | — | — | FAIL | 0.06 | 32.5% | 0.67s |
| **`motion_prone_pediatric_3t`** | **`sada_evo_v1`** | **PASS** | **55.27** | **5.6 / 5.6%** | **70.5 / 44.4%** | **PASS** | **2.20** | **43.8%** | **0.66s** |
| | `radial_linear_ramp` | PASS | 38.46 | 4.0 / 9.9% | 71.6 / 24.8% | PASS | 1.15 | 24.8% | 0.84s |
| | `classic_mrf_spiral` | PASS | 24.96 | 6.1 / 6.8% | 113.5 / 361.8% | FAIL | 1.89 | 41.7% | 0.67s |
| | `cartesian_fixed_fa` | PASS | 24.71 | 3.5 / 6.1% | 61.8 / 346.2% | PASS | 0.61 | 28.9% | 1.06s |

---

## 4. Installation & Local Usage on macOS (Apple Silicon)

```bash
# 1. Generate sada/ directory and sada.zip with SHA-256 verification
python3 install_sada.py
cd sada

# 2. Create virtual environment & install
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v

# 3. Verify-First Safety Canary Gate & Cross-Scanner Audit
sada verify --scenario brain_3t_mrf_lesion --record-provenance

# 4. Run Hardened Gemini API Evolution (fast default: gemini-helium @ low thinking)
export GEMINI_API_KEY="your-api-key"
sada evolve \
  --scenario brain_3t_mrf_lesion \
  --llm gemini \
  --gemini-model gemini-helium \
  --gemini-thinking low \
  --generations 4 \
  --out evolved_mri.py

# Or run air-gapped offline AST islands / local Ollama
sada evolve --scenario motion_prone_pediatric_3t --llm none --generations 4 --out evolved_ast.py
sada evolve --scenario low_field_055t_portable --llm ollama --ollama-model qwen3-coder:30b

# 5. Export safety-verified Pulseq v1.4.0 .seq file & Google Cloud AlphaEvolve GA bundle
sada export-pulseq --file evolved_mri.py --scenario brain_3t_mrf_lesion --out-dir pulseq_export
sada export-ae --scenario brain_3t_mrf_lesion --model gemini-4-carbon --location global --out-dir alphaevolve_bundle

# 6. Launch Interactive FastAPI Workbench (http://127.0.0.1:8783)
sada serve --port 8783
```

---

## 5. Publishing to GitHub (`aslansd/sada`) & PyPI (`sada-mri`)

1. Create an empty GitHub repository named `sada` under `aslansd` (no README, `.gitignore`, or license).
2. Clean local run artifacts and push over HTTPS:

```bash
rm -f evolved_*.py
rm -rf runs alphaevolve_bundle pulseq_export
pytest -v

git init -b main
git add .
git status   # verify no API keys, .venv, or temp files are staged
git commit -m "feat: initial release of sada v0.1.0 AlphaEvolve Quantitative MRI Safety Workbench"
git remote add origin https://github.com/aslansd/sada.git
git push -u origin main

git tag -a v0.1.0 -m "sada-mri v0.1.0"
git push origin v0.1.0
```

3. Build, check, and publish to PyPI:

```bash
rm -rf dist build *.egg-info
python -m build
twine check dist/*
twine upload dist/*

# Verify live release
pip install --upgrade sada-mri && sada --version
```

---

## 6. Research & Clinical Safety Disclaimer

`sada` is an in silico MRI physics and evolutionary pulse-sequence research workbench. Exported Pulseq `.seq` files must undergo phantom testing, vendor gradient/eddy-current verification, and institutional regulatory approval prior to any human scanning.
