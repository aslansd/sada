from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple
import numpy as np

from sada.scenarios import get_scenario
from sada.types import MRISimulationResult, SafetyReport, ScannerSpec


GAMMA_HZ_PER_MT = 42577.478518  # Gyromagnetic ratio for 1H (Hz / mT)
SequenceDesignerFn = Callable[[ScannerSpec], Tuple[Any, Any, Any, Any]]


def verify_hardware_safety(
    fa_deg: np.ndarray,
    tr_ms: np.ndarray,
    kx_norm: np.ndarray,
    ky_norm: np.ndarray,
    spec: ScannerSpec,
) -> Tuple[SafetyReport, np.ndarray, np.ndarray]:
    """Immutable hard binary hardware & IEC 60601-2-33 physiological safety verifier.

    Checks:
      1. Waveform finiteness, shapes, TR in [8, 60] ms, FA in [1, 180] deg, |k_norm| <= 1.05.
      2. Peak gradient amplitude G(t) <= Gmax (mT/m).
      3. Peak slew rate S(t) = |dG/dt| <= Smax (T/m/s).
      4. Head SAR proxy <= SARmax (W/kg) scaled by (B0 / 3T)^2.
      5. IEC SAFE-style PNS chronaxie convolution envelope <= PNSmax (%).
    """
    fa = np.asarray(fa_deg, dtype=np.float64)
    tr = np.asarray(tr_ms, dtype=np.float64)
    kxn = np.asarray(kx_norm, dtype=np.float64)
    kyn = np.asarray(ky_norm, dtype=np.float64)

    if fa.ndim != 1 or tr.ndim != 1 or kxn.ndim != 2 or kyn.ndim != 2:
        raise ValueError("Sequence arrays must have shapes FA:(n_tr,), TR:(n_tr,), kx/ky:(n_tr, n_samples).")
    if len(fa) != spec.n_tr or len(tr) != spec.n_tr or kxn.shape != (spec.n_tr, spec.n_samples) or kyn.shape != (spec.n_tr, spec.n_samples):
        raise ValueError(
            f"Expected shapes ({spec.n_tr},) and ({spec.n_tr}, {spec.n_samples}); "
            f"got FA:{fa.shape}, TR:{tr.shape}, kx:{kxn.shape}, ky:{kyn.shape}."
        )
    if not (np.all(np.isfinite(fa)) and np.all(np.isfinite(tr)) and np.all(np.isfinite(kxn)) and np.all(np.isfinite(kyn))):
        raise ValueError("Non-finite (NaN or Inf) values detected in pulse sequence waveforms.")

    kx = kxn * spec.k_max_cyc_m
    ky = kyn * spec.k_max_cyc_m
    dt_s = spec.dt_readout_s

    # Prewinder gradient (0 -> k[0] over 2.2 ms) + readout gradients
    prewind_s = 0.0022
    g0_x = (kx[:, 0:1] / prewind_s) / GAMMA_HZ_PER_MT
    g0_y = (ky[:, 0:1] / prewind_s) / GAMMA_HZ_PER_MT
    gx = np.diff(kx, axis=1) / (dt_s * GAMMA_HZ_PER_MT)
    gy = np.diff(ky, axis=1) / (dt_s * GAMMA_HZ_PER_MT)
    gx_full = np.concatenate([g0_x, gx], axis=1)
    gy_full = np.concatenate([g0_y, gy], axis=1)
    g_mag = np.sqrt(gx_full * gx_full + gy_full * gy_full)
    g_peak_per_tr = np.max(g_mag, axis=1)
    peak_g = float(np.max(g_peak_per_tr))

    # Slew rate S(t) in T/m/s (1 mT/m / ms == 1 T/m/s)
    ramp_s = 0.0005
    s0 = np.sqrt(g0_x * g0_x + g0_y * g0_y) / (ramp_s * 1000.0)
    sx = np.diff(gx_full, axis=1) / (dt_s * 1000.0)
    sy = np.diff(gy_full, axis=1) / (dt_s * 1000.0)
    s_mag = np.sqrt(sx * sx + sy * sy)
    peak_s = float(max(float(np.max(s0)), float(np.max(s_mag)) if s_mag.size else 0.0))

    # IEC 60601-2-33 SAFE-style PNS chronaxie filter (tau_c = 0.36 ms, threshold 68 T/m/s sustained)
    tau_c = 0.00036
    alpha_pns = float(np.exp(-dt_s / tau_c))
    pns_state = (1.0 - float(np.exp(-ramp_s / tau_c))) * s0[:, 0]
    pns_peak_tr = pns_state.copy()
    for t_i in range(s_mag.shape[1]):
        pns_state = alpha_pns * pns_state + (1.0 - alpha_pns) * s_mag[:, t_i]
        pns_peak_tr = np.maximum(pns_peak_tr, pns_state)
    pns_pct_per_tr = 100.0 * pns_peak_tr / 68.0
    peak_pns_pct = float(np.max(pns_pct_per_tr))

    # Head SAR proxy scaled by B0^2
    total_time_s = float(np.sum(tr)) / 1000.0
    b0_scale = (spec.b0_tesla / 3.0) ** 2
    rf_energy = (0.14 + float(np.sum(fa * fa)) * 1.35e-5) * b0_scale
    sar_w_kg = float(rf_energy / max(total_time_s, 1e-4))

    violations: List[str] = []
    min_tr_hw = max(8.5, spec.te_ms + spec.n_samples * dt_s * 1000.0 + 1.0)
    if float(np.min(tr)) < min_tr_hw or float(np.max(tr)) > 60.0:
        violations.append(
            f"TR out of hardware window [{min_tr_hw:.1f}, 60.0] ms (got [{float(np.min(tr)):.1f}, {float(np.max(tr)):.1f}])"
        )
    if float(np.min(fa)) < 1.0 or float(np.max(fa)) > 180.0:
        violations.append(
            f"Flip angle out of [1, 180] deg (got [{float(np.min(fa)):.1f}, {float(np.max(fa)):.1f}])"
        )
    if float(np.max(np.abs(kxn))) > 1.05 or float(np.max(np.abs(kyn))) > 1.05:
        violations.append("Normalized k-space trajectory exceeds Nyquist envelope [-1.05, +1.05].")
    if peak_g > spec.g_max_mt_m:
        violations.append(f"Gmax exceeded: {peak_g:.2f} > {spec.g_max_mt_m:.2f} mT/m")
    if peak_s > spec.s_max_t_m_s:
        violations.append(f"Smax exceeded: {peak_s:.2f} > {spec.s_max_t_m_s:.2f} T/m/s")
    if sar_w_kg > spec.sar_max_w_kg:
        violations.append(f"SAR exceeded: {sar_w_kg:.2f} > {spec.sar_max_w_kg:.2f} W/kg")
    if peak_pns_pct > spec.pns_max_pct:
        violations.append(f"PNS exceeded: {peak_pns_pct:.1f}% > {spec.pns_max_pct:.1f}%")

    report = SafetyReport(
        safe=len(violations) == 0,
        peak_g_mt_m=round(peak_g, 3),
        peak_s_t_m_s=round(peak_s, 3),
        sar_w_kg=round(sar_w_kg, 3),
        peak_pns_pct=round(peak_pns_pct, 2),
        scan_time_s=round(total_time_s, 4),
        g_margin_pct=round(100.0 * (1.0 - peak_g / max(spec.g_max_mt_m, 1e-6)), 1),
        s_margin_pct=round(100.0 * (1.0 - peak_s / max(spec.s_max_t_m_s, 1e-6)), 1),
        sar_margin_pct=round(100.0 * (1.0 - sar_w_kg / max(spec.sar_max_w_kg, 1e-6)), 1),
        pns_margin_pct=round(100.0 * (1.0 - peak_pns_pct / max(spec.pns_max_pct, 1e-6)), 1),
        violations=violations,
    )
    return report, g_peak_per_tr, pns_pct_per_tr


def simulate_bloch_mrf(
    fa_deg: np.ndarray,
    tr_ms: np.ndarray,
    t1_ms: np.ndarray,
    t2_ms: np.ndarray,
    b1_scale: float = 1.0,
    df_hz: float | np.ndarray = 0.0,
    te_ms: float = 4.5,
) -> np.ndarray:
    """Vectorized 5-isochromat Bloch IR-FISP / MRF signal simulator -> complex array (n_tr, n_voxels)."""
    fa_rad = np.deg2rad(np.asarray(fa_deg, dtype=np.float64) * b1_scale)
    tr = np.asarray(tr_ms, dtype=np.float64)
    t1 = np.asarray(t1_ms, dtype=np.float64)
    t2 = np.asarray(t2_ms, dtype=np.float64)
    df = np.asarray(df_hz, dtype=np.float64)
    n_tr = len(fa_rad)
    n_vox = len(t1)

    n_iso = 5
    iso_phi = np.linspace(-0.85 * np.pi, 0.85 * np.pi, n_iso)[:, None]
    mx = np.zeros((n_iso, n_vox), dtype=np.float64)
    my = np.zeros((n_iso, n_vox), dtype=np.float64)
    mz = np.full((n_iso, n_vox), -0.98, dtype=np.float64)

    phi_te = 2.0 * np.pi * df * (te_ms / 1000.0)
    cos_te, sin_te = np.cos(phi_te), np.sin(phi_te)
    e1_te = np.exp(-te_ms / np.maximum(t1, 1.0))
    e2_te = np.exp(-te_ms / np.maximum(t2, 1.0))

    signals = np.zeros((n_tr, n_vox), dtype=np.complex128)
    for n in range(n_tr):
        ca = float(np.cos(fa_rad[n]))
        sa = float(np.sin(fa_rad[n]))
        sign_rf = 1.0 if (n % 2 == 0) else -1.0
        sa_eff = sign_rf * sa

        my_1 = my * ca + mz * sa_eff
        mz_1 = -my * sa_eff + mz * ca
        mx_1 = mx

        mx_te = (mx_1 * cos_te - my_1 * sin_te) * e2_te
        my_te = (mx_1 * sin_te + my_1 * cos_te) * e2_te
        mz_te = mz_1 * e1_te + (1.0 - e1_te)
        signals[n] = np.mean(mx_te + 1j * (sign_rf * my_te), axis=0)

        rem = max(float(tr[n]) - te_ms, 1.0)
        e1_r = np.exp(-rem / np.maximum(t1, 1.0))
        e2_r = np.exp(-rem / np.maximum(t2, 1.0))
        phi_r = iso_phi + 2.0 * np.pi * df * (rem / 1000.0)
        cr, sr = np.cos(phi_r), np.sin(phi_r)
        mx = (mx_te * cr - my_te * sr) * e2_r
        my = (mx_te * sr + my_te * cr) * e2_r
        mz = mz_te * e1_r + (1.0 - e1_r)

    return signals


def compute_crlb(
    fa_deg: np.ndarray,
    tr_ms: np.ndarray,
    spec: ScannerSpec,
) -> Tuple[float, float]:
    """Compute mean Cramér-Rao Lower Bound relative std (%) for T1 and T2 across reference tissues."""
    t1s = np.array([t[0] for t in spec.crlb_tissues], dtype=np.float64)
    t2s = np.array([t[1] for t in spec.crlb_tissues], dtype=np.float64)
    eps = 1e-2

    s0 = simulate_bloch_mrf(fa_deg, tr_ms, t1s, t2s, te_ms=spec.te_ms)
    s_t1 = simulate_bloch_mrf(fa_deg, tr_ms, t1s * (1.0 + eps), t2s, te_ms=spec.te_ms)
    s_t2 = simulate_bloch_mrf(fa_deg, tr_ms, t1s, t2s * (1.0 + eps), te_ms=spec.te_ms)

    d_m0 = s0
    d_t1 = (s_t1 - s0) / (t1s[None, :] * eps)
    d_t2 = (s_t2 - s0) / (t2s[None, :] * eps)

    inv_v = 1.0 / max(spec.noise_std ** 2, 1e-10)
    r1: List[float] = []
    r2: List[float] = []
    for k in range(len(t1s)):
        J = np.stack(
            [
                np.concatenate([d_m0[:, k].real, d_m0[:, k].imag]),
                np.concatenate([d_t1[:, k].real, d_t1[:, k].imag]),
                np.concatenate([d_t2[:, k].real, d_t2[:, k].imag]),
            ],
            axis=1,
        )
        F = inv_v * (J.T @ J) + 1e-11 * np.eye(3)
        cov = np.linalg.inv(F)
        r1.append(min(200.0, 100.0 * float(np.sqrt(max(cov[1, 1], 0.0))) / t1s[k]))
        r2.append(min(200.0, 100.0 * float(np.sqrt(max(cov[2, 2], 0.0))) / t2s[k]))
    return float(np.mean(r1)), float(np.mean(r2))


def build_brain_phantom(
    grid_size: int = 20,
    b0_tesla: float = 3.0,
    lesion_variant: int = 0,
) -> Dict[str, np.ndarray]:
    """Quantitative 2D axial brain phantom with GM, WM, CSF, and small focal white-matter lesions."""
    N = grid_size
    coords = np.linspace(-1.0, 1.0, N)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    r_ell = np.sqrt((xx / 0.80) ** 2 + (yy / 0.90) ** 2)
    r_wm = np.sqrt((xx / 0.56) ** 2 + (yy / 0.64) ** 2)
    vent_l = ((xx + 0.16) / 0.11) ** 2 + ((yy + 0.04) / 0.22) ** 2 <= 1.0
    vent_r = ((xx - 0.16) / 0.11) ** 2 + ((yy + 0.04) / 0.22) ** 2 <= 1.0

    # Field-strength-dependent brain relaxation constants
    t1_scale = 0.56 if b0_tesla < 1.0 else 1.0
    t2_scale = 1.08 if b0_tesla < 1.0 else 1.0

    labels = np.zeros((N, N), dtype=np.int32)
    t1 = np.zeros((N, N), dtype=np.float64)
    t2 = np.zeros((N, N), dtype=np.float64)
    m0 = np.zeros((N, N), dtype=np.float64)

    brain_mask = r_ell <= 1.0
    labels[brain_mask] = 1
    t1[brain_mask], t2[brain_mask], m0[brain_mask] = 3200.0 * (0.85 if b0_tesla < 1.0 else 1.0), 1100.0, 1.00

    gm_mask = r_ell <= 0.90
    labels[gm_mask] = 2
    t1[gm_mask], t2[gm_mask], m0[gm_mask] = 1330.0 * t1_scale, 85.0 * t2_scale, 0.85

    wm_mask = r_wm <= 1.0
    labels[wm_mask] = 3
    t1[wm_mask], t2[wm_mask], m0[wm_mask] = 830.0 * t1_scale, 68.0 * t2_scale, 0.72

    vent = vent_l | vent_r
    labels[vent] = 1
    t1[vent], t2[vent], m0[vent] = 3200.0 * (0.85 if b0_tesla < 1.0 else 1.0), 1100.0, 1.00

    # Place small focal white-matter lesions & microbleed (shifted in adversarial variant!)
    if lesion_variant == 0:
        l1 = ((xx + 0.34) ** 2 + (yy - 0.24) ** 2) <= 0.14 ** 2
        l2 = ((xx - 0.36) ** 2 + (yy + 0.28) ** 2) <= 0.13 ** 2
        l3 = ((xx - 0.30) ** 2 + (yy - 0.30) ** 2) <= 0.12 ** 2
    else:
        l1 = ((xx - 0.34) ** 2 + (yy - 0.20) ** 2) <= 0.14 ** 2
        l2 = ((xx + 0.33) ** 2 + (yy + 0.28) ** 2) <= 0.13 ** 2
        l3 = ((xx + 0.28) ** 2 + (yy - 0.32) ** 2) <= 0.12 ** 2

    ms = (l1 | l2) & wm_mask
    mb = l3 & wm_mask
    labels[ms] = 4
    t1[ms], t2[ms], m0[ms] = 1680.0 * t1_scale, 155.0 * t2_scale, 0.90
    labels[mb] = 5
    t1[mb], t2[mb], m0[mb] = 740.0 * t1_scale, 28.0 * t2_scale, 0.68
    lesion_mask = ms | mb

    return {
        "labels": labels,
        "t1": t1,
        "t2": t2,
        "m0": m0,
        "brain_mask": brain_mask,
        "lesion_mask": lesion_mask,
    }


def compute_high_k_coverage(kx_norm: np.ndarray, ky_norm: np.ndarray) -> float:
    """Measure angular & radial coverage of outer k-space (0.45 <= |k| <= 1.0) needed to resolve fine lesions."""
    r = np.sqrt(kx_norm * kx_norm + ky_norm * ky_norm)
    ang = np.arctan2(ky_norm, kx_norm)
    outer = (r >= 0.45) & (r <= 1.05)
    if not np.any(outer):
        return 0.0
    # 12 angular wedges x 3 outer radial shells = 36 outer k-space cells
    r_bin = np.clip(((r[outer] - 0.45) / 0.55 * 3.0).astype(np.int32), 0, 2)
    a_bin = np.clip(((ang[outer] + np.pi) / (2.0 * np.pi) * 12.0).astype(np.int32), 0, 11)
    unique_cells = len(set((int(rb), int(ab)) for rb, ab in zip(r_bin, a_bin)))
    return float(unique_cells / 36.0)


def reconstruct_phantom_mrf(
    fa_deg: np.ndarray,
    tr_ms: np.ndarray,
    kx_norm: np.ndarray,
    ky_norm: np.ndarray,
    spec: ScannerSpec,
    grid_size: int = 18,
    motion_std_px: float = 0.0,
    b0_drift_hz: float = 0.0,
    b1_drop: float = 0.0,
    lesion_variant: int = 0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fast batched non-Cartesian 2D MRF subspace CG reconstruction + Bloch dictionary matching."""
    rng = np.random.default_rng(seed)
    phantom = build_brain_phantom(grid_size=grid_size, b0_tesla=spec.b0_tesla, lesion_variant=lesion_variant)
    N = grid_size
    n_pix = N * N
    n_tr, n_samp = kx_norm.shape
    mask = phantom["brain_mask"]
    lesion_mask = phantom["lesion_mask"]

    t1_scale = 0.56 if spec.b0_tesla < 1.0 else 1.0
    dict_t1 = np.array([500, 650, 740, 830, 960, 1120, 1330, 1500, 1680, 2100, 2700, 3200], dtype=np.float64) * t1_scale
    if spec.b0_tesla < 1.0:
        dict_t1[-1] = 2720.0
    dict_t2 = np.array([28, 45, 68, 85, 115, 155, 300, 700, 1100], dtype=np.float64)
    D_t1, D_t2 = np.meshgrid(dict_t1, dict_t2, indexing="ij")
    D_t1_flat = D_t1.ravel()
    D_t2_flat = D_t2.ravel()
    dict_sig = simulate_bloch_mrf(fa_deg, tr_ms, D_t1_flat, D_t2_flat, te_ms=spec.te_ms)

    U_svd, _, _ = np.linalg.svd(dict_sig, full_matrices=False)
    R = min(5, U_svd.shape[1])
    Phi = U_svd[:, :R]  # (n_tr, R)

    coords_1d = np.linspace(-0.5, 0.5, N, endpoint=False)
    yy, xx = np.meshgrid(coords_1d, coords_1d, indexing="ij")
    b0_map = b0_drift_hz * (0.7 * xx + 0.5 * yy)
    b1_eff = 1.0 - 0.5 * b1_drop

    X_true = np.zeros((n_tr, n_pix), dtype=np.complex128)
    b_idx = np.nonzero(mask.ravel())[0]
    sig_vox = simulate_bloch_mrf(
        fa_deg,
        tr_ms,
        phantom["t1"].ravel()[b_idx],
        phantom["t2"].ravel()[b_idx],
        b1_scale=b1_eff,
        df_hz=b0_map.ravel()[b_idx],
        te_ms=spec.te_ms,
    )
    X_true[:, b_idx] = sig_vox * phantom["m0"].ravel()[b_idx][None, :]

    # Batched non-Cartesian 2D Fourier operator A: (n_tr, n_samp, n_pix)
    xy_grid = np.stack([xx.ravel() * N, yy.ravel() * N], axis=1)  # (n_pix, 2)
    kn = np.stack([kx_norm * 0.5, ky_norm * 0.5], axis=-1)  # (n_tr, n_samp, 2)
    phases = -2.0 * np.pi * np.einsum("nsd,pd->nsp", kn, xy_grid)
    A = np.exp(1j * phases) / np.sqrt(n_pix)  # (n_tr, n_samp, n_pix)

    motion_dx = np.zeros(n_tr)
    motion_dy = np.zeros(n_tr)
    if motion_std_px > 0.0:
        drift_start = n_tr // 3
        motion_dx[drift_start:] = rng.normal(0.0, motion_std_px, size=n_tr - drift_start)
        motion_dy[drift_start:] = rng.normal(0.0, motion_std_px, size=n_tr - drift_start)
    m_phase = np.exp(-2j * np.pi * (kn[:, :, 0] * motion_dx[:, None] + kn[:, :, 1] * motion_dy[:, None]))

    noise = spec.noise_std * (rng.normal(size=(n_tr, n_samp)) + 1j * rng.normal(size=(n_tr, n_samp))) / np.sqrt(2.0)
    y = np.einsum("nsp,np->ns", A, X_true) * m_phase + noise  # (n_tr, n_samp)

    # Batched adjoint b = E^H y in subspace (R, n_pix)
    adj_y = np.einsum("nsp,ns->np", A.conj(), y)  # (n_tr, n_pix)
    b_rhs = Phi.conj().T @ adj_y  # (R, n_pix)

    def apply_EHE(U_sub: np.ndarray, lam: float = 0.06) -> np.ndarray:
        X_est = Phi @ U_sub  # (n_tr, n_pix)
        yn = np.einsum("nsp,np->ns", A, X_est)
        adj = np.einsum("nsp,ns->np", A.conj(), yn)
        return (Phi.conj().T @ adj) + lam * U_sub

    # 8-step Conjugate Gradient normal-equation solver
    u_sol = np.zeros_like(b_rhs)
    r_cg = b_rhs.copy()
    p_cg = r_cg.copy()
    rs_old = float(np.vdot(r_cg, r_cg).real)
    for _ in range(8):
        Ap = apply_EHE(p_cg)
        denom = float(np.vdot(p_cg, Ap).real)
        if denom < 1e-12:
            break
        alpha = rs_old / denom
        u_sol += alpha * p_cg
        r_cg -= alpha * Ap
        rs_new = float(np.vdot(r_cg, r_cg).real)
        if rs_new < 1e-10:
            break
        p_cg = r_cg + (rs_new / max(rs_old, 1e-18)) * p_cg
        rs_old = rs_new

    dict_sub = Phi.conj().T @ dict_sig
    dict_unit = dict_sub / (np.linalg.norm(dict_sub, axis=0, keepdims=True) + 1e-12)
    u_unit = u_sol / (np.linalg.norm(u_sol, axis=0, keepdims=True) + 1e-12)
    best_atom = np.argmax(np.abs(dict_unit.conj().T @ u_unit), axis=0)

    t1_hat = D_t1_flat[best_atom].reshape((N, N)) * mask
    t2_hat = D_t2_flat[best_atom].reshape((N, N)) * mask

    t1_true = phantom["t1"]
    t2_true = phantom["t2"]
    brain_t1_err = float(100.0 * np.mean(np.abs(t1_hat[mask] - t1_true[mask]) / np.maximum(t1_true[mask], 1.0)))
    brain_t2_err = float(100.0 * np.mean(np.abs(t2_hat[mask] - t2_true[mask]) / np.maximum(t2_true[mask], 1.0)))
    les_t1_err = float(100.0 * np.mean(np.abs(t1_hat[lesion_mask] - t1_true[lesion_mask]) / np.maximum(t1_true[lesion_mask], 1.0)))
    les_t2_err = float(100.0 * np.mean(np.abs(t2_hat[lesion_mask] - t2_true[lesion_mask]) / np.maximum(t2_true[lesion_mask], 1.0)))

    return {
        "brain_t1_err_pct": round(brain_t1_err, 2),
        "brain_t2_err_pct": round(brain_t2_err, 2),
        "lesion_t1_err_pct": round(les_t1_err, 2),
        "lesion_t2_err_pct": round(les_t2_err, 2),
        "t1_true": t1_true,
        "t1_hat": t1_hat,
        "t2_true": t2_true,
        "t2_hat": t2_hat,
        "lesion_mask": lesion_mask,
        "brain_mask": mask,
    }


def run_mri_simulation(
    scenario: ScannerSpec | str,
    designer_fn: SequenceDesignerFn,
    policy_name: str = "candidate",
    adversarial: bool = True,
    grid_size: int = 20,
    seed: int = 42,
) -> MRISimulationResult:
    """Run full safety check + Bloch CRLB + 2D phantom reconstruction for interactive inspection."""
    spec = get_scenario(scenario) if isinstance(scenario, str) else scenario
    fa, tr, kx, ky = designer_fn(spec)
    fa_arr = np.asarray(fa, dtype=np.float64)
    tr_arr = np.asarray(tr, dtype=np.float64)
    kx_arr = np.asarray(kx, dtype=np.float64)
    ky_arr = np.asarray(ky, dtype=np.float64)

    safety, g_per_tr, pns_per_tr = verify_hardware_safety(fa_arr, tr_arr, kx_arr, ky_arr, spec)
    crlb_t1, crlb_t2 = compute_crlb(fa_arr, tr_arr, spec)
    hk_cov = compute_high_k_coverage(kx_arr, ky_arr)

    rec = reconstruct_phantom_mrf(
        fa_arr,
        tr_arr,
        kx_arr,
        ky_arr,
        spec,
        grid_size=grid_size,
        motion_std_px=spec.adv_motion_std_px if adversarial else 0.0,
        b0_drift_hz=spec.adv_b0_drift_hz if adversarial else 0.0,
        b1_drop=spec.adv_b1_drop if adversarial else 0.0,
        lesion_variant=1 if adversarial else 0,
        seed=seed,
    )
    return MRISimulationResult(
        scenario_id=spec.scenario_id,
        policy_name=policy_name,
        safety=safety,
        crlb_t1_pct=round(crlb_t1, 2),
        crlb_t2_pct=round(crlb_t2, 2),
        brain_t1_err_pct=rec["brain_t1_err_pct"],
        brain_t2_err_pct=rec["brain_t2_err_pct"],
        lesion_t1_err_pct=rec["lesion_t1_err_pct"],
        lesion_t2_err_pct=rec["lesion_t2_err_pct"],
        high_k_coverage=round(hk_cov, 4),
        fa_deg=np.round(fa_arr, 2).tolist(),
        tr_ms=np.round(tr_arr, 2).tolist(),
        kx_norm=np.round(kx_arr, 4).tolist(),
        ky_norm=np.round(ky_arr, 4).tolist(),
        g_peak_per_tr=np.round(g_per_tr, 2).tolist(),
        pns_per_tr=np.round(pns_per_tr, 1).tolist(),
        t1_true=np.round(rec["t1_true"], 1).tolist(),
        t1_hat=np.round(rec["t1_hat"], 1).tolist(),
        t2_true=np.round(rec["t2_true"], 1).tolist(),
        t2_hat=np.round(rec["t2_hat"], 1).tolist(),
        lesion_mask=rec["lesion_mask"].astype(int).tolist(),
        brain_mask=rec["brain_mask"].astype(int).tolist(),
    )
