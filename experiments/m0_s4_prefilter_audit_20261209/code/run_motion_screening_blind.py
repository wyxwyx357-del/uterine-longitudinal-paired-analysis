"""100% Outcome-Blind Benchmark of Effective Motion Screening + Direction Estimation (M0 & M3).

STRICT COMPLIANCE WITH PROTOCOL:
  - ZERO reads of clinical_pregnancy, clinical Excel, or AUC.
  - ZERO modifications to frozen repository, caches, or sealed 239-case ER-MSD results.
  - Does NOT copy Wang 2022's 0.6 curvature threshold (signal definition differs).
  - Does NOT use window ICC or pregnancy AUC as improvement criteria.
  - Tests ONLY whether non-circular motion-activity screening improves true direction detection
    and noise rejection (including matched-FPR comparison between M0 and M3) without severe
    patient measurability loss on the 239 real ~1-minute TVUS cases.
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr, rankdata

REPO = Path(r'C:\Users\LH\.gemini\antigravity\brain\0243a8bf-928a-4cf6-99d6-1a975f7cc7e5\scratch\uterine-repo')
FROZEN_CODE = REPO / '01_feature_extraction' / 'frozen_runtime_20261126' / 'analysis' / 'mse_pregnancy_association' / 'code'
sys.path.insert(0, str(FROZEN_CODE))
from measurement.spectrum import direction as frozen_direction

RUN_DIR = Path(r'C:\Users\LH\Desktop\uterine_dynamic_full_pipeline_20261126_v2 (1)\outputs\engineering20_formal_repo_20261126\01_feature_extraction\outputs\ge60s_273_run_20261130')
MANIFEST_CSV = RUN_DIR / 'manifest_ge60s_273.csv'
ID_LIST_FILE = Path(r'C:\Users\LH\.gemini\antigravity\scratch\uterine_v3_multimodal_exp\_private_cohort_ids\primary_239_case_ids.txt')

OUT_DIR = Path(r'C:\Users\LH\.gemini\antigravity\scratch\uterine_v3_multimodal_exp\stage6_motion_screening_blind')
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    r = rankdata(s)
    pos = (y == 1)
    n1 = int(pos.sum())
    n0 = len(y) - n1
    return float((r[pos].sum() - n1 * (n1 + 1) * 0.5) / (n1 * n0))


# ==============================================================================
# Direction Estimators (Frozen M0 & Candidate M3) + Non-Circular Activity Metrics
# ==============================================================================
def est_m0(y: np.ndarray, t: np.ndarray, s: np.ndarray):
    r = frozen_direction(y, t, s)
    return r['ER'], float(r['directional_energy'])


def est_m3(y: np.ndarray, t: np.ndarray, s: np.ndarray):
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


def compute_activity_metrics(y: np.ndarray, t: np.ndarray, s: np.ndarray, m0_dir_energy: float) -> dict:
    """Strictly NON-CIRCULAR motion-activity metrics (never use direction sign or |ER|/|D_ST|).
    Computed strictly inside the isolated 20s window.
    """
    dt = float(np.median(np.diff(t)))
    nt, ns = y.shape
    x = y - y.mean(axis=0, keepdims=True)

    # 1. Temporal FFT power decomposition: phys band [0.5, 5.0] cpm vs high-freq >5.0 cpm
    ft = np.fft.rfftfreq(nt, d=dt)
    fx_t = np.fft.rfft(x, axis=0)
    pw_t = np.abs(fx_t) ** 2
    m_phys = (ft >= 0.5 / 60.0) & (ft <= 5.0 / 60.0)
    m_hf = ft > 5.0 / 60.0
    e_phys = float(pw_t[m_phys].sum())
    e_hf = float(pw_t[m_hf].sum())
    e_tot = float(pw_t[1:].sum())  # exclude DC

    # S1: Physiological-band RMS amplitude (raw physical units of strain rate)
    # Parseval scaling for rfft: mean(x^2) ~ (2/nt^2)*sum(pw_rfft)
    rms_phys = float(np.sqrt(max(0.0, 2.0 * e_phys / (nt * nt * ns))))
    # S2: Physiological-band power fraction in [0, 1] (gain-invariant)
    band_ratio = float(e_phys / max(e_tot, 1e-25))

    # 2. Spatially varying physiological motion (excludes global common-mode probe/breathing drift!)
    x_nocm = x - x.mean(axis=1, keepdims=True)
    fx_nc = np.fft.rfft(x_nocm, axis=0)
    pw_nc = np.abs(fx_nc) ** 2
    e_nc_phys = float(pw_nc[m_phys].sum())
    e_nc_hf = float(pw_nc[m_hf].sum())
    # S3: Non-common-mode physiological RMS (rejects pure global breathing/probe motion)
    nc_phys_rms = float(np.sqrt(max(0.0, 2.0 * e_nc_phys / (nt * nt * ns))))
    # S4: Gain-invariant Wave-to-Noise Ratio = E_phys(non-CM) / E_hf(total) in dB
    wave_snr_db = float(10.0 * np.log10(max(e_nc_phys, 1e-25) / max(e_hf, 1e-25)))
    # S5: M0 unsigned directional RMS (sqrt(ef+eb)/(nt*ns), independent of sign)
    dir_rms = float(np.sqrt(max(0.0, m0_dir_energy)) / (nt * ns))

    return dict(
        S1_rms_phys=rms_phys,
        S2_band_ratio=band_ratio,
        S3_nc_phys_rms=nc_phys_rms,
        S4_wave_snr_db=wave_snr_db,
        S5_dir_rms=dir_rms,
    )


# ==============================================================================
# STAGE 1: Synthetic Activity Screening & Matched-FPR Direction Verification
# ==============================================================================
def make_realistic_clutter(rng, nt: int, ns: int, dt: float, hf_frac_target: float = 0.60):
    """Realistic TVUS background clutter matching empirical spacetime_2s.npz spectrum:
    ~60% >5 cpm high-frequency speckle/breathing jitter + ~40% correlated low-freq AR(1) clutter + slow global drift.
    """
    # Low-frequency correlated clutter (AR1 tau=1.5s + mild spatial blur)
    raw_lf = rng.standard_normal((nt, ns))
    a = np.exp(-dt / 1.5)
    lf = np.zeros_like(raw_lf)
    lf[0] = raw_lf[0]
    for i in range(1, nt):
        lf[i] = a * lf[i - 1] + np.sqrt(1 - a * a) * raw_lf[i]
    lf = gaussian_filter1d(lf, sigma=0.8, axis=1, mode='nearest')
    # Add global non-propagating drift + breathing (10-18 cpm)
    t = np.arange(nt) * dt
    cm_lf = 0.5 * np.sin(2 * np.pi * (rng.uniform(0.5, 2.5) / 60.0) * t + rng.uniform(0, 2 * np.pi))
    lf = lf + cm_lf[:, None]
    lf /= (np.std(lf) + 1e-12)

    # High-frequency speckle jitter (>5 cpm) + breathing (12-18 cpm)
    hf = rng.standard_normal((nt, ns))
    hf = hf - gaussian_filter1d(hf, sigma=(0.132505 / (5.0 / 60.0)) / dt, axis=0, mode='reflect')
    breath = 0.4 * np.sin(2 * np.pi * (rng.uniform(12.0, 18.0) / 60.0) * t + rng.uniform(0, 2 * np.pi))
    hf = hf + breath[:, None]
    hf /= (np.std(hf) + 1e-12)

    out = np.sqrt(1.0 - hf_frac_target) * lf + np.sqrt(hf_frac_target) * hf
    out /= (np.std(out) + 1e-12)
    return out


def run_stage1_synthetic() -> dict:
    rng = np.random.default_rng(20261209)
    fps = 31.0
    dt = 1.0 / fps
    nt = int(round(20.0 * fps))
    t = np.arange(nt) * dt
    s = np.linspace(0.2, 0.8, 12)

    # 1A: Generate 400 Null windows (pure clutter, varying gain 0.5x-2.0x so gain-invariance is honestly tested!)
    #     + 400 Active Traveling-Wave windows (1.5-3.5 cpm, v=0.03-0.08, wave-to-clutter SNR drawn from [-3, +4] dB,
    #       same random gain 0.5x-2.0x!)
    #     + 200 Quiet/Very-Weak-Wave windows (SNR = -9 dB, essentially unmeasurable noise-dominated)
    records = []
    # Null pure clutter (label=0)
    for _ in range(400):
        gain = rng.uniform(0.5, 2.0)
        y = gain * make_realistic_clutter(rng, nt, len(s), dt)
        m0_v, m0_e = est_m0(y, t, s)
        m3_v = est_m3(y, t, s)
        act = compute_activity_metrics(y, t, s, m0_e)
        records.append(dict(kind='null_clutter', is_active=0, true_sgn=0.0, cpm=0.0, snr_db=-99.0,
                            m0=m0_v, m3=m3_v, **act))

    # Active traveling waves across low (1.5 cpm) and mid (3.0 cpm) frequencies, SNR = -3, 0, +3 dB
    for cpm in [1.5, 3.0]:
        for snr_db in [-3.0, 0.0, 3.0]:
            for _ in range(100):
                gain = rng.uniform(0.5, 2.0)
                sgn = 1.0 if rng.random() < 0.5 else -1.0
                v = rng.uniform(0.03, 0.08)
                phi = rng.uniform(0, 2 * np.pi)
                clut = make_realistic_clutter(rng, nt, len(s), dt)
                sig = np.cos(2 * np.pi * (cpm / 60.0) * (t[:, None] - sgn * (s[None, :] - s[0]) / v) + phi)
                sig /= np.std(sig)
                # Wave amplitude relative to clutter
                amp = 10.0 ** (snr_db / 20.0)
                y = gain * (clut + amp * sig)
                m0_v, m0_e = est_m0(y, t, s)
                m3_v = est_m3(y, t, s)
                act = compute_activity_metrics(y, t, s, m0_e)
                records.append(dict(kind=f'wave_{cpm}cpm_SNR{int(snr_db)}dB', is_active=1, true_sgn=sgn,
                                    cpm=cpm, snr_db=snr_db, m0=m0_v, m3=m3_v, **act))

    df = pd.DataFrame(records)
    act_keys = ['S1_rms_phys', 'S2_band_ratio', 'S3_nc_phys_rms', 'S4_wave_snr_db', 'S5_dir_rms']

    # 1B: Screening separation AUC (Active traveling wave vs Pure realistic clutter under 0.5x-2.0x gain variation)
    screen_auc = {}
    for ak in act_keys:
        screen_auc[ak] = dict(
            all_active_vs_null_AUC=round(fast_auc(df['is_active'].to_numpy(), df[ak].to_numpy()), 4),
            snr0dB_vs_null_AUC=round(fast_auc(
                df.loc[df['snr_db'].isin([-99.0, 0.0]), 'is_active'].to_numpy(),
                df.loc[df['snr_db'].isin([-99.0, 0.0]), ak].to_numpy()
            ), 4),
            snr_m3dB_vs_null_AUC=round(fast_auc(
                df.loc[df['snr_db'].isin([-99.0, -3.0]), 'is_active'].to_numpy(),
                df.loc[df['snr_db'].isin([-99.0, -3.0]), ak].to_numpy()
            ), 4),
            null_p90_threshold=round(float(df.loc[df['is_active'] == 0, ak].quantile(0.90)), 4),
            null_p80_threshold=round(float(df.loc[df['is_active'] == 0, ak].quantile(0.80)), 4),
        )

    # 1C: Fair Matched-FPR Direction Detection (GPT's exact fair comparison!)
    # Calibrate |D| threshold strictly on pure clutter so null FPR = 5% or 10% for EACH estimator separately,
    # then measure True-Direction Detection Rate = P(sign(D) == true_sgn AND |D| >= tau_FPR) on active waves!
    null_df = df[df['is_active'] == 0]
    act_df = df[df['is_active'] == 1]

    matched_fpr = {}
    for fpr_target in [0.10, 0.05]:
        res_f = {}
        for mk in ['m0', 'm3']:
            tau = float(null_df[mk].abs().quantile(1.0 - fpr_target))
            # Overall & stratified by frequency/SNR
            det_all = float(np.mean((np.sign(act_df[mk]) == act_df['true_sgn']) & (act_df[mk].abs() >= tau)))
            by_grp = {}
            for grp, gdf in act_df.groupby('kind'):
                det_g = float(np.mean((np.sign(gdf[mk]) == gdf['true_sgn']) & (gdf[mk].abs() >= tau)))
                acc_g = float(np.mean(np.sign(gdf[mk]) == gdf['true_sgn']))
                by_grp[grp] = dict(raw_sign_acc=round(acc_g, 4), matched_fpr_true_det=round(det_g, 4))
            res_f[mk] = dict(calibrated_absD_threshold=round(tau, 4), all_active_true_det=round(det_all, 4), by_group=by_grp)
        matched_fpr[f'FPR_{int(fpr_target*100)}pct'] = res_f

    # 1D: Effect of Non-Circular Activity Gate (calibrated at Null P80 -> 20% clutter pass, and Null P90 -> 10% clutter pass)
    # on direction accuracy & clutter rejection in a 50/50 mixed population (400 null + 400 active)!
    gate_effect = {}
    for ak in ['S2_band_ratio', 'S4_wave_snr_db', 'S3_nc_phys_rms']:
        g_res = {}
        for q_lbl, q_val in [('unscreened', 0.0), ('null_P75', 0.75), ('null_P85', 0.85), ('null_P90', 0.90)]:
            thr = -1e9 if q_val == 0.0 else float(null_df[ak].quantile(q_val))
            kept_null = float(np.mean(null_df[ak] >= thr))
            kept_act = act_df[act_df[ak] >= thr]
            keep_rate_act = float(len(kept_act) / len(act_df))
            m0_acc = float(np.mean(np.sign(kept_act['m0']) == kept_act['true_sgn'])) if len(kept_act) else np.nan
            m3_acc = float(np.mean(np.sign(kept_act['m3']) == kept_act['true_sgn'])) if len(kept_act) else np.nan
            m0_15 = kept_act[kept_act['cpm'] == 1.5]
            m0_acc_15 = float(np.mean(np.sign(m0_15['m0']) == m0_15['true_sgn'])) if len(m0_15) else np.nan
            m3_acc_15 = float(np.mean(np.sign(m0_15['m3']) == m0_15['true_sgn'])) if len(m0_15) else np.nan
            # Unconditional false-direction rate on null windows (passed gate AND |D| >= null_P90)
            tau_m0 = float(null_df['m0'].abs().quantile(0.90))
            tau_m3 = float(null_df['m3'].abs().quantile(0.90))
            fp_m0 = float(np.mean((null_df[ak] >= thr) & (null_df['m0'].abs() >= tau_m0)))
            fp_m3 = float(np.mean((null_df[ak] >= thr) & (null_df['m3'].abs() >= tau_m3)))
            g_res[q_lbl] = dict(
                threshold=None if q_val == 0.0 else round(thr, 4),
                null_pass_rate=round(kept_null, 4),
                active_recall=round(keep_rate_act, 4),
                m0_sign_acc_kept=round(m0_acc, 4),
                m3_sign_acc_kept=round(m3_acc, 4),
                m0_1_5cpm_acc_kept=round(m0_acc_15, 4),
                m3_1_5cpm_acc_kept=round(m3_acc_15, 4),
                null_joint_fp_m0=round(fp_m0, 4),
                null_joint_fp_m3=round(fp_m3, 4),
            )
        gate_effect[ak] = g_res

    return dict(
        activity_screening_AUC=screen_auc,
        matched_FPR_direction_detection=matched_fpr,
        noncircular_gate_effect=gate_effect,
    )


# ==============================================================================
# STAGE 2: Real 239-Case Outcome-Blind Trade-off (Measurability vs Direction Agreement)
# ==============================================================================
def run_stage2_real239(stage1_null_thrs: dict) -> dict:
    case_ids = [l.strip() for l in ID_LIST_FILE.read_text(encoding='utf-8').splitlines() if l.strip()]
    man = pd.read_csv(MANIFEST_CSV)
    man['case_id'] = man['case_id'].astype(str)
    man_map = man.set_index('case_id')['a0_spacetime_cache'].to_dict()

    wall_rows = []
    pair_rows = []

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
        both_ok_t = V_all[:, :, lo:hi].all(2).all(1)
        n20 = max(3, int(round(20.0 / dt)))
        step = max(1, int(round(1.0 / dt)))

        if len(t_all) < n20:
            continue

        for first in range(0, len(t_all) - n20 + 1, step):
            last = first + n20
            if not both_ok_t[first:last].all():
                continue
            tw = t_all[first:last]
            ya = A_all[first:last, 0, lo:hi]
            yp = A_all[first:last, 1, lo:hi]

            m0_a, m0_ea = est_m0(ya, tw, s_reg)
            m0_p, m0_ep = est_m0(yp, tw, s_reg)
            if m0_a is None or m0_p is None:
                continue
            m3_a = est_m3(ya, tw, s_reg)
            m3_p = est_m3(yp, tw, s_reg)
            if m3_a is None or m3_p is None:
                continue

            act_a = compute_activity_metrics(ya, tw, s_reg, m0_ea)
            act_p = compute_activity_metrics(yp, tw, s_reg, m0_ep)

            wall_rows.append(dict(patient_idx=p_idx, wall='ant', m0=m0_a, m3=m3_a, **act_a))
            wall_rows.append(dict(patient_idx=p_idx, wall='post', m0=m0_p, m3=m3_p, **act_p))
            pair_rows.append(dict(
                patient_idx=p_idx,
                min_S1=min(act_a['S1_rms_phys'], act_p['S1_rms_phys']),
                min_S2=min(act_a['S2_band_ratio'], act_p['S2_band_ratio']),
                min_S3=min(act_a['S3_nc_phys_rms'], act_p['S3_nc_phys_rms']),
                min_S4=min(act_a['S4_wave_snr_db'], act_p['S4_wave_snr_db']),
                min_S5=min(act_a['S5_dir_rms'], act_p['S5_dir_rms']),
                m0_a=m0_a, m0_p=m0_p, m3_a=m3_a, m3_p=m3_p,
            ))

    df_w = pd.DataFrame(wall_rows)
    df_p = pd.DataFrame(pair_rows)
    n_base_pt = int(df_p['patient_idx'].nunique())
    assert n_base_pt == 167 and len(df_p) == 6742

    # 2A: Distribution of gain-invariant activity metrics in real 239 cases vs synthetic null P90!
    dist_summary = {}
    for ak in ['S1_rms_phys', 'S2_band_ratio', 'S3_nc_phys_rms', 'S4_wave_snr_db', 'S5_dir_rms']:
        v = df_w[ak]
        r_m0, _ = spearmanr(v, df_w['m0'].abs())
        r_m3, _ = spearmanr(v, df_w['m3'].abs())
        r_agree, _ = spearmanr(v, (np.sign(df_w['m0']) == np.sign(df_w['m3'])).astype(float))
        dist_summary[ak] = dict(
            real_p10=round(float(v.quantile(0.10)), 4),
            real_p25=round(float(v.quantile(0.25)), 4),
            real_median=round(float(v.quantile(0.50)), 4),
            real_p75=round(float(v.quantile(0.75)), 4),
            real_p90=round(float(v.quantile(0.90)), 4),
            rho_with_abs_M0=round(float(r_m0), 4),
            rho_with_abs_M3=round(float(r_m3), 4),
            rho_with_M0_M3_sign_agree=round(float(r_agree), 4),
        )

    # 2B: Screening trade-off curves on real 239 cases (paired windows & single-wall windows)
    # Test BOTH quantile thresholds (drop bottom 25%, 40%, 50%, 60%) AND synthetic-null-calibrated thresholds (for gain-invariant S2 & S4)
    tradeoff = {}
    for ak, pair_col in [('S2_band_ratio', 'min_S2'), ('S4_wave_snr_db', 'min_S4'), ('S3_nc_phys_rms', 'min_S3'), ('S5_dir_rms', 'min_S5')]:
        rows_t = []
        # Baseline (no screening) + quantile gates
        cut_specs = [('none_0pct', -1e9)]
        for q in [0.25, 0.40, 0.50, 0.60]:
            cut_specs.append((f'drop_bottom_{int(q*100)}pct', float(df_w[ak].quantile(q))))
        if ak in ('S2_band_ratio', 'S4_wave_snr_db'):
            cut_specs.append(('synth_null_P80', stage1_null_thrs[ak]['null_p80_threshold']))
            cut_specs.append(('synth_null_P90', stage1_null_thrs[ak]['null_p90_threshold']))

        for lbl, thr in cut_specs:
            # Single-wall retention & M0-M3 cross-estimator agreement
            kw = df_w[df_w[ak] >= thr]
            rw = df_w[df_w[ak] < thr]
            w_keep_rate = len(kw) / len(df_w)
            pt_wall_any = int(kw['patient_idx'].nunique())
            agree_kept = float(np.mean(np.sign(kw['m0']) == np.sign(kw['m3']))) if len(kw) else np.nan
            agree_rej = float(np.mean(np.sign(rw['m0']) == np.sign(rw['m3']))) if len(rw) else np.nan
            rho_kept = float(spearmanr(kw['m0'], kw['m3'])[0]) if len(kw) >= 10 else np.nan
            med_m0_kept = float(kw['m0'].abs().median()) if len(kw) else np.nan
            med_m3_kept = float(kw['m3'].abs().median()) if len(kw) else np.nan
            # Bilateral paired window retention (both walls must pass)
            kp = df_p[df_p[pair_col] >= thr]
            pair_keep_rate = len(kp) / len(df_p)
            pt_pair_kept = int(kp['patient_idx'].nunique())
            rows_t.append(dict(
                gate=lbl,
                threshold=None if lbl == 'none_0pct' else round(float(thr), 4),
                wall_win_kept_pct=round(100.0 * w_keep_rate, 1),
                pair_win_kept_pct=round(100.0 * pair_keep_rate, 1),
                patients_any_wall_kept=pt_wall_any,
                patients_paired_kept=pt_pair_kept,
                patients_paired_pct_of_239=round(100.0 * pt_pair_kept / 239.0, 1),
                patients_lost_vs_167=167 - pt_pair_kept,
                M0_M3_sign_agree_kept=round(agree_kept, 4) if np.isfinite(agree_kept) else None,
                M0_M3_sign_agree_rejected=round(agree_rej, 4) if np.isfinite(agree_rej) else None,
                M0_M3_rho_kept=round(rho_kept, 4) if np.isfinite(rho_kept) else None,
                kept_median_abs_M0=round(med_m0_kept, 4) if np.isfinite(med_m0_kept) else None,
                kept_median_abs_M3=round(med_m3_kept, 4) if np.isfinite(med_m3_kept) else None,
            ))
        tradeoff[ak] = rows_t

    return dict(
        baseline_measurable_patients=n_base_pt,
        baseline_paired_windows=len(df_p),
        baseline_wall_windows=len(df_w),
        baseline_M0_M3_sign_agree_all=round(float(np.mean(np.sign(df_w['m0']) == np.sign(df_w['m3']))), 4),
        baseline_M0_M3_rho_all=round(float(spearmanr(df_w['m0'], df_w['m3'])[0]), 4),
        activity_distributions_and_correlations=dist_summary,
        screening_tradeoff_curves=tradeoff,
    )


def main():
    t0 = time.monotonic()
    print('=== Stage 1: Synthetic Activity Screening & Matched-FPR Verification ===', flush=True)
    s1 = run_stage1_synthetic()
    print(f'Stage 1 done in {time.monotonic()-t0:.1f}s.', flush=True)

    t1 = time.monotonic()
    print('=== Stage 2: Real 239-Case Outcome-Blind Trade-off ===', flush=True)
    s2 = run_stage2_real239(s1['activity_screening_AUC'])
    print(f'Stage 2 done in {time.monotonic()-t1:.1f}s.', flush=True)

    out = dict(
        protocol='Effective Motion Screening + Direction Estimation Benchmark (100% Outcome-Blind, No AUC, No ICC)',
        total_elapsed_s=round(time.monotonic() - t0, 2),
        stage1_synthetic=s1,
        stage2_real239=s2,
    )
    out_p = OUT_DIR / 'motion_screening_blind_results.json'
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
