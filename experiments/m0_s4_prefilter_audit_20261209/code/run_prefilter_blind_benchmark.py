"""100% Outcome-Blind Benchmark: Pre-FFT <=5 cpm Low-Pass Filtering on M0 + S4.

STRICT COMPLIANCE WITH PROTOCOL:
  - ZERO reads of clinical_pregnancy, clinical Excel, or AUC.
  - ZERO modifications to frozen repository, caches, or sealed 239-case ER-MSD results.
  - Pre-locked S4 threshold (-9.4590 dB), ALWAYS computed on the RAW unfiltered 20s window.
  - Compares:
      1. M0         : Frozen 20s 2D-FFT on raw A(t,s)
      2. M0+S4      : Frozen M0 with blind S4 >= -9.4590 dB QC
      3. M0+S4+PF_seg : Zero-phase 4th-order Butterworth <=5 cpm low-pass on contiguous valid segment
                        (Huang 2022 pipeline order: filter RSR -> 20s 2D-FFT) + S4 QC
      4. M0+S4+PF_win : Same zero-phase Butterworth <=5 cpm applied strictly INSIDE each isolated 20s window
                        (boundary-effect control vs PF_seg) + S4 QC
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt
from scipy.stats import spearmanr

REPO = Path(r'C:\Users\LH\.gemini\antigravity\brain\0243a8bf-928a-4cf6-99d6-1a975f7cc7e5\scratch\uterine-repo')
FROZEN_CODE = REPO / '01_feature_extraction' / 'frozen_runtime_20261126' / 'analysis' / 'mse_pregnancy_association' / 'code'
sys.path.insert(0, str(FROZEN_CODE))
from measurement.spectrum import direction as frozen_direction

RUN_DIR = Path(r'C:\Users\LH\Desktop\uterine_dynamic_full_pipeline_20261126_v2 (1)\outputs\engineering20_formal_repo_20261126\01_feature_extraction\outputs\ge60s_273_run_20261130')
MANIFEST_CSV = RUN_DIR / 'manifest_ge60s_273.csv'
ID_LIST_FILE = Path(r'C:\Users\LH\.gemini\antigravity\scratch\uterine_v3_multimodal_exp\_private_cohort_ids\primary_239_case_ids.txt')

OUT_DIR = Path(r'C:\Users\LH\.gemini\antigravity\scratch\uterine_v3_multimodal_exp\stage7_prefilter_blind')
OUT_DIR.mkdir(parents=True, exist_ok=True)

S4_THR_DB = -9.4590
LP_CUTOFF_CPM = 5.0
LP_ORDER = 4


def lowpass_butter_zero_phase(y: np.ndarray, dt: float, cutoff_cpm: float = LP_CUTOFF_CPM, order: int = LP_ORDER) -> np.ndarray:
    """Zero-phase 4th-order Butterworth low-pass filter <= 5.0 cpm along axis=0 (time).
    Passband at 3.0 cpm is flat (~98.3% amplitude); >6 cpm is sharply attenuated.
    """
    fs = 1.0 / dt
    fc_hz = cutoff_cpm / 60.0
    sos = butter(order, fc_hz, btype='low', fs=fs, output='sos')
    x = y - y.mean(axis=0, keepdims=True)
    padlen = min(x.shape[0] - 1, max(3 * (2 * len(sos) + 1), int(round(4.0 * fs))))
    return sosfiltfilt(sos, x, axis=0, padtype='odd', padlen=padlen)


def calc_s4_raw(y_raw: np.ndarray, t: np.ndarray) -> float:
    """Exact pre-locked blind S4 metric computed strictly on RAW unfiltered 20s window."""
    dt = float(np.median(np.diff(t)))
    nt = y_raw.shape[0]
    x = y_raw - y_raw.mean(axis=0, keepdims=True)
    ft = np.fft.rfftfreq(nt, d=dt)
    pw_t = np.abs(np.fft.rfft(x, axis=0)) ** 2
    e_hf = float(pw_t[ft > 5.0 / 60.0].sum())
    x_nc = x - x.mean(axis=1, keepdims=True)
    pw_nc = np.abs(np.fft.rfft(x_nc, axis=0)) ** 2
    m_phys = (ft >= 0.5 / 60.0) & (ft <= 5.0 / 60.0)
    e_nc_phys = float(pw_nc[m_phys].sum())
    return float(10.0 * np.log10(max(e_nc_phys, 1e-25) / max(e_hf, 1e-25)))


def est_m3_ref(y: np.ndarray, t: np.ndarray, s: np.ndarray):
    dt = float(np.median(np.diff(t)))
    x = y - y.mean(axis=0, keepdims=True)
    sigma_frames = (0.132505 / (5.0 / 60.0)) / dt
    xs = gaussian_filter1d(x, sigma=sigma_frames, axis=0, mode='reflect')
    crop = min(int(round(1.0 * sigma_frames)), len(x) // 6)
    if len(x) - 2 * crop >= 10:
        xs = xs[crop:-crop]
    d_dt = np.gradient(xs, dt, axis=0)
    d_ds = np.gradient(xs, s, axis=1)
    if d_dt.shape[0] > 4 and d_dt.shape[1] > 4:
        d_dt = d_dt[1:-1, 1:-1]
        d_ds = d_ds[1:-1, 1:-1]
    denom = float(np.sqrt(np.sum(d_dt * d_dt) * np.sum(d_ds * d_ds)))
    if denom <= 1e-25:
        return None
    return float(np.clip(float(np.sum(-d_dt * d_ds)) / denom, -1.0, 1.0))


def make_hf_clutter(rng, nt: int, ns: int, dt: float):
    """High-frequency (>5 cpm) clutter: broadband speckle jitter + non-integer breathing/cardiac/bowel tones."""
    t = np.arange(nt) * dt
    # Broadband >5 cpm noise (spatiotemporally slightly correlated to mimic speckle jitter)
    raw = rng.standard_normal((nt, ns))
    raw = gaussian_filter1d(raw, sigma=0.7, axis=1, mode='nearest')
    # High-pass > 5.5 cpm
    fs = 1.0 / dt
    sos_hp = butter(4, 5.5 / 60.0, btype='high', fs=fs, output='sos')
    hf = sosfiltfilt(sos_hp, raw, axis=0)
    # Add realistic non-integer near-band HF oscillations (e.g. 6.8 cpm bowel/artifact + 13.7 cpm breathing)
    # with spatially varying phase/amplitude so they DO project onto nonzero fx!
    s_lin = np.linspace(0.0, 1.0, ns)[None, :]
    f1 = rng.uniform(6.2, 8.8) / 60.0
    f2 = rng.uniform(11.5, 17.5) / 60.0
    sgn1 = 1.0 if rng.random() < 0.5 else -1.0
    tone1 = np.cos(2 * np.pi * f1 * (t[:, None] - sgn1 * s_lin / rng.uniform(0.03, 0.12)) + rng.uniform(0, 2 * np.pi))
    tone2 = (0.5 + 0.5 * s_lin) * np.cos(2 * np.pi * f2 * t[:, None] + rng.uniform(0, 2 * np.pi))
    out = hf / (np.std(hf) + 1e-12) + 0.8 * tone1 + 0.6 * tone2
    out /= (np.std(out) + 1e-12)
    return out


def make_realistic_mixed_clutter(rng, nt: int, ns: int, dt: float, hf_frac: float = 0.60):
    """Realistic 60% >5 cpm + 40% AR(1) low-freq clutter matching real spacetime_2s.npz."""
    raw_lf = rng.standard_normal((nt, ns))
    a = np.exp(-dt / 1.5)
    lf = np.zeros_like(raw_lf)
    lf[0] = raw_lf[0]
    for i in range(1, nt):
        lf[i] = a * lf[i - 1] + np.sqrt(1 - a * a) * raw_lf[i]
    lf = gaussian_filter1d(lf, sigma=0.8, axis=1, mode='nearest')
    t = np.arange(nt) * dt
    cm_lf = 0.5 * np.sin(2 * np.pi * (rng.uniform(0.5, 2.5) / 60.0) * t + rng.uniform(0, 2 * np.pi))
    lf = lf + cm_lf[:, None]
    lf /= (np.std(lf) + 1e-12)
    hf = make_hf_clutter(rng, nt, ns, dt)
    out = np.sqrt(1.0 - hf_frac) * lf + np.sqrt(hf_frac) * hf
    out /= (np.std(out) + 1e-12)
    return out


# ==============================================================================
# STAGE A: Synthetic Ground-Truth & Spectral Leakage Benchmark
# ==============================================================================
def run_stage_a_synthetic() -> dict:
    rng = np.random.default_rng(20261209)
    fps = 31.0
    dt = 1.0 / fps
    n60 = int(round(60.0 * fps))
    n20 = int(round(20.0 * fps))
    t60 = np.arange(n60) * dt
    i0 = int(round(20.0 * fps))  # middle 20s window [20s, 40s] of a 60s clip
    i1 = i0 + n20
    t20 = t60[i0:i1]
    s12 = np.linspace(0.2, 0.8, 12)

    def eval_three(y60):
        y20_raw = y60[i0:i1]
        er_m0 = frozen_direction(y20_raw, t20, s12)['ER']
        y60_pf = lowpass_butter_zero_phase(y60, dt)
        er_pf_seg = frozen_direction(y60_pf[i0:i1], t20, s12)['ER']
        y20_pf = lowpass_butter_zero_phase(y20_raw, dt)
        er_pf_win = frozen_direction(y20_pf, t20, s12)['ER']
        return er_m0, er_pf_seg, er_pf_win

    # A1: Clean physiological waves (check zero distortion by <=5 cpm Butterworth)
    a1_clean = {}
    for cpm in [1.0, 1.5, 2.0, 3.0, 4.0]:
        y60 = np.cos(2 * np.pi * (cpm / 60.0) * (t60[:, None] - (s12[None, :] - s12[0]) / 0.04))
        e0, es, ew = eval_three(y60)
        a1_clean[f'clean_C2F_{cpm}cpm'] = dict(M0_raw=round(e0, 4), M0_PF_seg=round(es, 4), M0_PF_win=round(ew, 4))
    y_stand = np.cos(2 * np.pi * (3.0 / 60.0) * t60[:, None]) * np.cos(2 * np.pi * (s12[None, :] - s12[0]) / 0.6)
    e0, es, ew = eval_three(y_stand)
    a1_clean['clean_Standing_target0'] = dict(M0_raw=round(e0, 4), M0_PF_seg=round(es, 4), M0_PF_win=round(ew, 4))

    # A2: Direct High-Frequency (>5 cpm) Spectral Leakage Stress Test!
    # Clean physiological wave (1.5 or 3.0 cpm) + STRONG >5 cpm HF clutter (+6 dB and +10 dB HF power, i.e., 80%-91% HF!)
    a2_hf_leak = {}
    for cpm in [1.5, 3.0]:
        for hf_db in [6.0, 10.0]:
            n_tr = 200
            acc = dict(M0_raw=0, M0_PF_seg=0, M0_PF_win=0)
            err = dict(M0_raw=[], M0_PF_seg=[], M0_PF_win=[])
            de_ratio = dict(M0_PF_seg=[], M0_PF_win=[])
            for _ in range(n_tr):
                sgn = 1.0 if rng.random() < 0.5 else -1.0
                v = rng.uniform(0.03, 0.08)
                phi = rng.uniform(0, 2 * np.pi)
                sig = np.cos(2 * np.pi * (cpm / 60.0) * (t60[:, None] - sgn * (s12[None, :] - s12[0]) / v) + phi)
                sig /= np.std(sig)
                hf = make_hf_clutter(rng, n60, len(s12), dt)
                y60 = sig + (10.0 ** (hf_db / 20.0)) * hf
                e_clean = frozen_direction(sig[i0:i1], t20, s12)['ER']
                e0, es, ew = eval_three(y60)
                for k, ev in [('M0_raw', e0), ('M0_PF_seg', es), ('M0_PF_win', ew)]:
                    if ev is not None:
                        if np.sign(ev) == sgn:
                            acc[k] += 1
                        err[k].append(abs(ev - e_clean))
            a2_hf_leak[f'{cpm}cpm_plus_HF_{int(hf_db)}dB'] = {
                k: dict(sign_acc=round(acc[k] / n_tr, 4), mae_vs_clean_M0=round(float(np.mean(err[k])), 4))
                for k in ['M0_raw', 'M0_PF_seg', 'M0_PF_win']
            }

    # A3: Realistic Mixed Clutter (60% >5 cpm + 40% AR(1) LF): Active Waves & Null + Matched-FPR!
    null_vals = dict(M0_raw=[], M0_PF_seg=[], M0_PF_win=[])
    null_s4 = []
    for _ in range(300):
        y60 = make_realistic_mixed_clutter(rng, n60, len(s12), dt, hf_frac=0.60)
        null_s4.append(calc_s4_raw(y60[i0:i1], t20))
        e0, es, ew = eval_three(y60)
        null_vals['M0_raw'].append(e0)
        null_vals['M0_PF_seg'].append(es)
        null_vals['M0_PF_win'].append(ew)

    act_recs = []
    for cpm in [1.5, 3.0]:
        for snr_db in [-3.0, 0.0, 3.0]:
            for _ in range(100):
                sgn = 1.0 if rng.random() < 0.5 else -1.0
                v = rng.uniform(0.03, 0.08)
                phi = rng.uniform(0, 2 * np.pi)
                clut = make_realistic_mixed_clutter(rng, n60, len(s12), dt, hf_frac=0.60)
                sig = np.cos(2 * np.pi * (cpm / 60.0) * (t60[:, None] - sgn * (s12[None, :] - s12[0]) / v) + phi)
                sig /= np.std(sig)
                y60 = clut + (10.0 ** (snr_db / 20.0)) * sig
                s4v = calc_s4_raw(y60[i0:i1], t20)
                e0, es, ew = eval_three(y60)
                act_recs.append(dict(cpm=cpm, snr_db=snr_db, sgn=sgn, s4=s4v, M0_raw=e0, M0_PF_seg=es, M0_PF_win=ew))
    adf = pd.DataFrame(act_recs)

    # Pure >5 cpm HF-only clutter (no LF AR1): check residual leakage magnitude
    hf_only_er = dict(M0_raw=[], M0_PF_seg=[], M0_PF_win=[])
    hf_only_de = dict(M0_raw=[], M0_PF_seg=[], M0_PF_win=[])
    for _ in range(200):
        y60 = make_hf_clutter(rng, n60, len(s12), dt)
        r0 = frozen_direction(y60[i0:i1], t20, s12)
        rs = frozen_direction(lowpass_butter_zero_phase(y60, dt)[i0:i1], t20, s12)
        rw = frozen_direction(lowpass_butter_zero_phase(y60[i0:i1], dt), t20, s12)
        for k, rr in [('M0_raw', r0), ('M0_PF_seg', rs), ('M0_PF_win', rw)]:
            hf_only_er[k].append(abs(rr['ER']))
            hf_only_de[k].append(float(rr['directional_energy']))

    a3_realistic = {}
    for k in ['M0_raw', 'M0_PF_seg', 'M0_PF_win']:
        nv = np.abs(np.asarray(null_vals[k], float))
        tau10 = float(np.quantile(nv, 0.90))
        tau05 = float(np.quantile(nv, 0.95))
        det10 = float(np.mean((np.sign(adf[k]) == adf['sgn']) & (adf[k].abs() >= tau10)))
        det05 = float(np.mean((np.sign(adf[k]) == adf['sgn']) & (adf[k].abs() >= tau05)))
        acc_all = float(np.mean(np.sign(adf[k]) == adf['sgn']))
        acc_15 = float(np.mean(np.sign(adf.loc[adf['cpm'] == 1.5, k]) == adf.loc[adf['cpm'] == 1.5, 'sgn']))
        acc_30 = float(np.mean(np.sign(adf.loc[adf['cpm'] == 3.0, k]) == adf.loc[adf['cpm'] == 3.0, 'sgn']))
        a3_realistic[k] = dict(
            null_median_abs_ER=round(float(np.median(nv)), 4),
            null_P90_tau10=round(tau10, 4),
            null_P95_tau05=round(tau05, 4),
            active_raw_sign_acc_all=round(acc_all, 4),
            active_raw_sign_acc_1_5cpm=round(acc_15, 4),
            active_raw_sign_acc_3_0cpm=round(acc_30, 4),
            matched_FPR10_true_det=round(det10, 4),
            matched_FPR05_true_det=round(det05, 4),
            hf_only_dir_energy_median=float(f'{np.median(hf_only_de[k]):.3e}'),
        )

    return dict(A1_clean_waves=a1_clean, A2_strong_HF_leakage=a2_hf_leak, A3_realistic_clutter_and_matched_FPR=a3_realistic)


# ==============================================================================
# STAGE B: Real 239-Case 100% Outcome-Blind Comparison
# ==============================================================================
def _filter_contiguous_segments(A_wall: np.ndarray, valid_t: np.ndarray, dt: float) -> np.ndarray:
    """Apply zero-phase Butterworth <=5 cpm independently on each contiguous valid temporal run (Huang-style)."""
    out = np.full_like(A_wall, np.nan, dtype=float)
    T = len(valid_t)
    i = 0
    while i < T:
        if not valid_t[i]:
            i += 1
            continue
        j = i
        while j < T and valid_t[j]:
            j += 1
        if j - i >= 30:
            out[i:j] = lowpass_butter_zero_phase(A_wall[i:j], dt)
        else:
            out[i:j] = A_wall[i:j]
        i = j
    return out


def run_stage_b_real239() -> dict:
    case_ids = [l.strip() for l in ID_LIST_FILE.read_text(encoding='utf-8').splitlines() if l.strip()]
    man = pd.read_csv(MANIFEST_CSV)
    man['case_id'] = man['case_id'].astype(str)
    man_map = man.set_index('case_id')['a0_spacetime_cache'].to_dict()

    wall_rows = []
    pt_rows = []

    for p_idx, cid in enumerate(case_ids):
        with np.load(Path(str(man_map[cid])), allow_pickle=False) as z:
            t_all = np.asarray(z['interval_center_s'], float)
            s_all = np.asarray(z['s'], float)
            A_all = np.asarray(z['A'], float)
            V_all = np.asarray(z['valid_mask'], bool) & np.isfinite(A_all)

        dt = float(np.median(np.diff(t_all)))
        ids = np.flatnonzero((s_all >= 0.2) & (s_all <= 0.8))
        lo, hi = int(ids[0]), int(ids[-1] + 1)
        s_reg = s_all[lo:hi]
        comp_t = V_all[:, :, lo:hi].all(2)  # (T, 2)
        both_ok_t = comp_t.all(1)
        n20 = max(3, int(round(20.0 / dt)))
        step = max(1, int(round(1.0 / dt)))
        if len(t_all) < n20:
            continue

        # Pre-filter contiguous valid segments for anterior & posterior walls (Huang-style)
        A_pf_ant = _filter_contiguous_segments(A_all[:, 0, lo:hi], comp_t[:, 0], dt)
        A_pf_post = _filter_contiguous_segments(A_all[:, 1, lo:hi], comp_t[:, 1], dt)

        # Accumulators per patient for M0, M0+S4, M0+S4+PF_seg, M0+S4+PF_win
        acc = {k: dict(a=[], p=[], msd=[]) for k in ['M0', 'M0_S4', 'M0_S4_PFseg', 'M0_S4_PFwin']}

        for first in range(0, len(t_all) - n20 + 1, step):
            last = first + n20
            if not both_ok_t[first:last].all():
                continue
            tw = t_all[first:last]
            ya_raw = A_all[first:last, 0, lo:hi]
            yp_raw = A_all[first:last, 1, lo:hi]

            r0_a = frozen_direction(ya_raw, tw, s_reg)['ER']
            r0_p = frozen_direction(yp_raw, tw, s_reg)['ER']
            if r0_a is None or r0_p is None:
                continue

            s4_a = calc_s4_raw(ya_raw, tw)
            s4_p = calc_s4_raw(yp_raw, tw)
            pass_s4 = (s4_a >= S4_THR_DB) and (s4_p >= S4_THR_DB)

            # Segment pre-filtered M0
            rs_a = frozen_direction(A_pf_ant[first:last], tw, s_reg)['ER']
            rs_p = frozen_direction(A_pf_post[first:last], tw, s_reg)['ER']
            # Window-isolated pre-filtered M0
            rw_a = frozen_direction(lowpass_butter_zero_phase(ya_raw, dt), tw, s_reg)['ER']
            rw_p = frozen_direction(lowpass_butter_zero_phase(yp_raw, dt), tw, s_reg)['ER']
            # M3 reference for cross-estimator agreement check
            m3_a = est_m3_ref(ya_raw, tw, s_reg)
            m3_p = est_m3_ref(yp_raw, tw, s_reg)

            acc['M0']['a'].append(float(r0_a))
            acc['M0']['p'].append(float(r0_p))
            acc['M0']['msd'].append(float((r0_a - r0_p) ** 2))

            if pass_s4:
                acc['M0_S4']['a'].append(float(r0_a))
                acc['M0_S4']['p'].append(float(r0_p))
                acc['M0_S4']['msd'].append(float((r0_a - r0_p) ** 2))
                if rs_a is not None and rs_p is not None:
                    acc['M0_S4_PFseg']['a'].append(float(rs_a))
                    acc['M0_S4_PFseg']['p'].append(float(rs_p))
                    acc['M0_S4_PFseg']['msd'].append(float((rs_a - rs_p) ** 2))
                if rw_a is not None and rw_p is not None:
                    acc['M0_S4_PFwin']['a'].append(float(rw_a))
                    acc['M0_S4_PFwin']['p'].append(float(rw_p))
                    acc['M0_S4_PFwin']['msd'].append(float((rw_a - rw_p) ** 2))

            wall_rows.append(dict(pass_s4=pass_s4, m0=r0_a, pf_seg=rs_a, pf_win=rw_a, m3=m3_a))
            wall_rows.append(dict(pass_s4=pass_s4, m0=r0_p, pf_seg=rs_p, pf_win=rw_p, m3=m3_p))

        if len(acc['M0']['msd']) > 0:
            row_pt = dict(patient_idx=p_idx)
            for k in acc:
                if len(acc[k]['msd']) > 0:
                    row_pt[k + '_ant'] = float(np.mean(acc[k]['a']))
                    row_pt[k + '_post'] = float(np.mean(acc[k]['p']))
                    row_pt[k + '_msd'] = float(np.mean(acc[k]['msd']))
            pt_rows.append(row_pt)

    df_w = pd.DataFrame(wall_rows)
    df_ws = df_w[df_w['pass_s4']].copy()
    df_pt = pd.DataFrame(pt_rows)

    # Window-level shift & agreement on S4-passed paired windows
    win_summary = {}
    for col in ['m0', 'pf_seg', 'pf_win']:
        diff = (df_ws[col] - df_ws['m0']).abs()
        win_summary[col] = dict(
            n_wall_windows_s4=int(df_ws[col].notna().sum()),
            median_abs_ER=round(float(df_ws[col].abs().median()), 4),
            median_abs_diff_vs_M0=round(float(diff.median()), 4),
            p90_abs_diff_vs_M0=round(float(diff.quantile(0.90)), 4),
            rho_vs_M0=round(float(spearmanr(df_ws['m0'], df_ws[col], nan_policy='omit')[0]), 4),
            sign_agree_vs_M0=round(float(np.mean(np.sign(df_ws['m0']) == np.sign(df_ws[col]))), 4),
            rho_vs_M3=round(float(spearmanr(df_ws['m3'], df_ws[col], nan_policy='omit')[0]), 4),
            sign_agree_vs_M3=round(float(np.mean(np.sign(df_ws['m3']) == np.sign(df_ws[col]))), 4),
        )

    # Patient-level measurability, medians, and correlations with M0 & M0_S4
    pt_summary = {}
    for k in ['M0', 'M0_S4', 'M0_S4_PFseg', 'M0_S4_PFwin']:
        sub = df_pt[df_pt[k + '_msd'].notna()]
        sub_ov = df_pt[df_pt['M0_S4_msd'].notna() & df_pt[k + '_msd'].notna()]
        pt_summary[k] = dict(
            measurable_patients=int(len(sub)),
            measurable_pct_of_239=round(100.0 * len(sub) / 239.0, 1),
            median_msd=round(float(sub[k + '_msd'].median()), 4),
            msd_rho_vs_M0=round(float(spearmanr(sub['M0_msd'], sub[k + '_msd'])[0]), 4),
            ant_rho_vs_M0=round(float(spearmanr(sub['M0_ant'], sub[k + '_ant'])[0]), 4),
            post_rho_vs_M0=round(float(spearmanr(sub['M0_post'], sub[k + '_post'])[0]), 4),
            msd_rho_vs_M0_S4=round(float(spearmanr(sub_ov['M0_S4_msd'], sub_ov[k + '_msd'])[0]), 4),
            median_abs_msd_diff_vs_M0_S4=round(float((sub_ov[k + '_msd'] - sub_ov['M0_S4_msd']).abs().median()), 4),
        )

    return dict(window_level_s4_passed=win_summary, patient_level_summary=pt_summary)


def main():
    t0 = time.monotonic()
    print('=== Stage A: Synthetic Pre-Filter & Leakage Verification ===', flush=True)
    sa = run_stage_a_synthetic()
    print(f'Stage A done in {time.monotonic()-t0:.1f}s.', flush=True)

    t1 = time.monotonic()
    print('=== Stage B: Real 239-Case 100% Outcome-Blind Comparison ===', flush=True)
    sb = run_stage_b_real239()
    print(f'Stage B done in {time.monotonic()-t1:.1f}s.', flush=True)

    out = dict(
        protocol='Pre-FFT <=5 cpm Low-Pass Pre-Filter Blind Benchmark (100% Outcome-Blind, ZERO AUC)',
        total_elapsed_s=round(time.monotonic() - t0, 2),
        stage_a_synthetic=sa,
        stage_b_real239=sb,
    )
    out_p = OUT_DIR / 'prefilter_blind_results.json'
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
