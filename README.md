# sada (`sada-mri`) — صدا

**AlphaEvolve Quantitative MRI Pulse Sequence & $k$-Space Safety Workbench** by [Turan-Cybernetics](https://turan-cybernetics.com).

*sada* (Persian **صدا**, Azerbaijani **səda**, Turkish **seda** — *echo, resonance, spin echo*) is a local-first evolutionary physics workbench for co-designing **hardware-constrained MR Fingerprinting (MRF) flip-angle/TR trains and 2D non-Cartesian $k$-space trajectories** inside `# EVOLVE-BLOCK-START ... # EVOLVE-BLOCK-END` against an immutable **hard binary safety gate** ($G_{\max}$, $S_{\max}$, IEC head SAR, and IEC 60601-2-33 chronaxie PNS).

## Pluggable 4-Mode Evolution Backend

1. **Replay & Audit Mode** (`sada verify`): Deterministic benchmark comparing Cartesian Fixed-FA, Radial Linear Ramp, Classic Sequential MRF Spiral, and the bundled champion (`sada_evo_v1`) across 3 clinical scanner scenarios (`brain_3t_mrf_lesion`, `low_field_055t_portable`, `motion_prone_pediatric_3t`).
2. **Offline AST-Guided Multi-Island Evolution** (`--llm none`): Zero-API evolutionary search on Apple Silicon / CPU.
3. **Hardened Gemini API & Local Ollama Evolution** (`--llm gemini` / `--llm ollama`): Fast `SEARCH`/`REPLACE` code mutations via Gemini (`gemini-helium`, `gemini-3.5-flash-lite`, `gemini-4-neon`, `gemini-4-carbon`) with safe candidate parsing and automatic AI Studio $\to$ Vertex AI Express fallback, or local Ollama coding models (`qwen3-coder:30b`).
4. **Google Cloud AlphaEvolve GA Export** (`sada export-ae`) + **Safety-Gated Pulseq v1.4.0 `.seq` Export** (`sada export-pulseq`).

## 4-Stage Anti-Reward-Hacking Pipeline

- **Stage 1 — AST Safety Sandbox & Hard Binary Safety Gate:** Blocks unsafe imports/NaNs and immediately assigns `safe=False, score=-100.0` to any sequence violating $G_{\max}$, $S_{\max}$, SAR, or PNS. Validated at startup by 4 mandatory Canary traps.
- **Stage 2 — Vectorized 5-Isochromat Bloch Fisher CRLB + Nominal Reconstruction:** Evaluates quantitative $(T_1, T_2)$ precision and outer $k$-space coverage ($0.45 \le |k| \le 1.0$).
- **Stage 3 — Adversarial Motion / $B_0$ Drift / $B_1^+$ Drop / Unseen Focal Lesion Falsifier:** Injects head motion, field drift, and shifted small white-matter lesions & microbleeds so center-only blurring sequences cannot cheat global PSNR.
- **Stage 4 — Cross-Scanner Hardware Falsifier:** Sequences evolved on 3T must also pass hardware safety and lesion accuracy on the constrained 0.55T portable low-field scanner (and vice versa).

## Quickstart

```bash
pip install sada-mri
# Or from source:
pip install -e ".[dev]"

# Verify-First Safety Canary Gate & Cross-Scanner Audit
sada verify --scenario brain_3t_mrf_lesion --record-provenance

# Launch Interactive Offline FastAPI Workbench (port 8783)
sada serve --port 8783

# Evolve with Gemini API (fast default: gemini-helium @ low thinking)
export GEMINI_API_KEY="your-api-key"
sada evolve --scenario brain_3t_mrf_lesion --llm gemini --gemini-model gemini-helium --generations 4 --out evolved_mri.py

# Export safety-verified Pulseq v1.4.0 .seq file & Google Cloud AlphaEvolve bundle
sada export-pulseq --policy sada_evo_v1 --scenario brain_3t_mrf_lesion --out-dir pulseq_export
sada export-ae --scenario brain_3t_mrf_lesion --model gemini-4-carbon --out-dir alphaevolve_bundle
```

## Research Disclaimer

`sada` is an in silico MRI pulse-sequence research and algorithm-discovery workbench. Exported Pulseq `.seq` files must undergo phantom testing, vendor gradient/eddy-current verification, and institutional regulatory approval prior to any human scanning.

## License

MIT License — Copyright (c) 2026 Aslan Satary Dizaji / Turan-Cybernetics.
