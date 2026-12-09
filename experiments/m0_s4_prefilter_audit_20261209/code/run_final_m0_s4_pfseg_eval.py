"""Final Pre-Registered Outcome Check: Blind-Verified M0 + S4 + PF_seg (Huang-order <=5 cpm pre-filter).

STRICT PROTOCOL:
  - Evaluates ONLY the single blind-verified candidate M0 + S4 + PF_seg
    (zero-phase 4th-order Butterworth <=5 cpm low-pass along contiguous valid segments ->
    exact frozen M0 20s 2D-FFT, with pre-locked S4 >= -9.4590 dB computed on RAW 20s windows).
  - PF_win failed Stage A blind verification and is EXCLUDED.
  - ZERO modifications to frozen repo, caches, sealed v3 predictions, or PPT.
  - Exact same 239-patient cohort, 20x5 StratifiedKFold splits, nested preprocessing, and bootstraps.
  - 100% aggregate, de-identified outputs (zero patient IDs).
"""
import os
for _k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_MAX_THREADS']:
    os.environ[_k] = '1'

import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.model_selection import StratifiedKFold

ROOT = Path(r'C:\Users\LH\.gemini\antigravity\scratch\uterine_v3_multimodal_exp')
OUT_DIR = ROOT / 'stage7_prefilter_blind'
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / 'stage2_mainline_g0_g4'))
import run_mainline_g0_g4 as m2

REPO = Path(r'C:\Users\LH\.gemini\antigravity\brain\0243a8bf-928a-4cf6-99d6-1a975f7cc7e5\scratch\uterine-repo')
FROZEN_CODE = REPO / '01_feature_extraction' / 'frozen_runtime_20261126' / 'analysis' / 'mse_pregnancy_association' / 'code'
sys.path.insert(0, str(FROZEN_CODE))
from measurement.spectrum import direction as frozen_direction

RUN_DIR = Path(r'C:\Users\LH\Desktop\uterine_dynamic_full_pipeline_20261126_v2 (1)\outputs\engineering20_formal_repo_20261126\01_feature_extraction\outputs\ge60s_273_run_20261130')
MANIFEST_CSV = RUN_DIR / 'manifest_ge60s_273.csv'

S4_THR_DB = -9.4590


def lowpass_butter_zero_phase(y: np.ndarray, dt: float) -> np.ndarray:
    fs = 1.0 / dt
    sos = butter(4, 5.0 / 60.0, btype='low', fs=fs, output='sos')
    x = y - y.mean(axis=0, keepdims=True)
    padlen = min(x.shape[0] - 1, max(3 * (2 * len(sos) + 1), int(round(4.0 * fs))))
    return sosfiltfilt(sos, x, axis=0, padtype='odd', padlen=padlen)


def filter_contiguous_segments(A_wall: np.ndarray, valid_t: np.ndarray, dt: float) -> np.ndarray:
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
        out[i:j] = lowpass_butter_zero_phase(A_wall[i:j], dt) if (j - i >= 30) else A_wall[i:j]
        i = j
    return out


def calc_s4_raw(y_raw: np.ndarray, t: np.ndarray) -> float:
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


def extract_features_239(case_ids: list[str]) -> pd.DataFrame:
    man = pd.read_csv(MANIFEST_CSV)
    man['case_id'] = man['case_id'].astype(str)
    man_map = man.set_index('case_id')['a0_spacetime_cache'].to_dict()

    rows = []
    for cid in case_ids:
        with np.load(Path(str(man_map[cid])), allow_pickle=False) as z:
            t_all = np.asarray(z['interval_center_s'], float)
            s_all = np.asarray(z['s'], float)
            A_all = np.asarray(z['A'], float)
            V_all = np.asarray(z['valid_mask'], bool) & np.isfinite(A_all)

        dt = float(np.median(np.diff(t_all)))
        ids = np.flatnonzero((s_all >= 0.2) & (s_all <= 0.8))
        lo, hi = int(ids[0]), int(ids[-1] + 1)
        s_reg = s_all[lo:hi]
        comp_t = V_all[:, :, lo:hi].all(2)
        both_ok_t = comp_t.all(1)
        n20 = max(3, int(round(20.0 / dt)))
        step = max(1, int(round(1.0 / dt)))

        s4_a, s4_p, s4_m = [], [], []
        pf_a, pf_p, pf_m = [], [], []

        if len(t_all) >= n20:
            A_pf_ant = filter_contiguous_segments(A_all[:, 0, lo:hi], comp_t[:, 0], dt)
            A_pf_post = filter_contiguous_segments(A_all[:, 1, lo:hi], comp_t[:, 1], dt)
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
                if calc_s4_raw(ya_raw, tw) >= S4_THR_DB and calc_s4_raw(yp_raw, tw) >= S4_THR_DB:
                    s4_a.append(float(r0_a)); s4_p.append(float(r0_p)); s4_m.append(float((r0_a - r0_p) ** 2))
                    rp_a = frozen_direction(A_pf_ant[first:last], tw, s_reg)['ER']
                    rp_p = frozen_direction(A_pf_post[first:last], tw, s_reg)['ER']
                    if rp_a is not None and rp_p is not None:
                        pf_a.append(float(rp_a)); pf_p.append(float(rp_p)); pf_m.append(float((rp_a - rp_p) ** 2))

        rows.append(dict(
            case_id=cid,
            s4_ant=float(np.mean(s4_a)) if s4_m else np.nan,
            s4_post=float(np.mean(s4_p)) if s4_m else np.nan,
            s4_msd=float(np.mean(s4_m)) if s4_m else np.nan,
            pf_ant=float(np.mean(pf_a)) if pf_m else np.nan,
            pf_post=float(np.mean(pf_p)) if pf_m else np.nan,
            pf_msd=float(np.mean(pf_m)) if pf_m else np.nan,
        ))
    return pd.DataFrame(rows)


def evaluate_models(df: pd.DataFrame, model_specs: list, dir_cols_set: set, reg_mode: str):
    all_cols = []
    for sp in model_specs:
        for c in sp['cols']:
            if c not in all_cols:
                all_cols.append(c)

    y = df['clinical_pregnancy'].to_numpy(dtype=int)
    n = len(df)
    raw_all = df[all_cols].to_numpy(dtype=float)
    col_to_idx = {c: i for i, c in enumerate(all_cols)}
    dir_flags = np.array([c in dir_cols_set for c in all_cols], dtype=bool)

    repeat_splits = [list(StratifiedKFold(n_splits=m2.N_FOLDS, shuffle=True, random_state=m2.BASE_SEED + r).split(np.zeros(n), y))
                     for r in range(m2.N_REPEATS)]
    oof_mats = {sp['name']: np.zeros((m2.N_REPEATS, n), dtype=float) for sp in model_specs}

    for r in range(m2.N_REPEATS):
        for f_idx, (tr_idx, te_idx) in enumerate(repeat_splits[r]):
            raw_tr, raw_te = raw_all[tr_idx], raw_all[te_idx]
            y_tr = y[tr_idx]
            inner_seed = m2.BASE_SEED + 1000 * r + 10 * f_idx
            for sp in model_specs:
                mname = sp['name']
                cidx = np.array([col_to_idx[c] for c in sp['cols']], dtype=int)
                _, p_te, _, _ = m2.fit_predict_early_strict(
                    raw_tr[:, cidx], raw_te[:, cidx], y_tr, dir_flags[cidx], reg_mode, inner_seed
                )
                oof_mats[mname][r, te_idx] = p_te

    rng = np.random.default_rng(m2.BASE_SEED + 777)
    idx1, idx0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boot_idx = [np.concatenate([rng.choice(idx1, len(idx1), True), rng.choice(idx0, len(idx0), True)]) for _ in range(2000)]

    rows = []
    p_bar_dict, rep_auc_dict, rep_brier_dict = {}, {}, {}
    for sp in model_specs:
        mname = sp['name']
        mat = oof_mats[mname]
        r_aucs, r_briers, r_slps = [], [], []
        for r in range(m2.N_REPEATS):
            pr = mat[r]
            r_aucs.append(m2.fast_auc(y, pr))
            r_briers.append(float(np.mean((y - pr) ** 2)))
            _, cs = m2.calibration_intercept_slope(y, pr)
            r_slps.append(cs)
        rep_auc_dict[mname] = np.asarray(r_aucs)
        rep_brier_dict[mname] = np.asarray(r_briers)
        p_bar = mat.mean(axis=0)
        p_bar_dict[mname] = p_bar
        b_aucs = np.array([m2.fast_auc(y[si], p_bar[si]) for si in boot_idx])
        rows.append(dict(
            reg_mode=reg_mode, model=mname, n_params=len(sp['cols']),
            rep_AUC_mean=round(float(np.mean(r_aucs)), 4),
            rep_AUC_sd=round(float(np.std(r_aucs, ddof=1)), 4),
            rep_Brier_mean=round(float(np.mean(r_briers)), 4),
            rep_Calib_Slope=round(float(np.nanmean(r_slps)), 4),
            pbar_AUC=round(float(m2.fast_auc(y, p_bar)), 4),
            cond_CI_lo=round(float(np.quantile(b_aucs, 0.025)), 4),
            cond_CI_hi=round(float(np.quantile(b_aucs, 0.975)), 4),
        ))
    return pd.DataFrame(rows), p_bar_dict, rep_auc_dict, rep_brier_dict


def main():
    t0 = time.monotonic()
    assert m2.sha256_file(m2.FEAT_PATH) == m2.EXPECTED_V2_SHA
    sys.path.insert(0, str(m2.REPO_ROOT / '02_longitudinal_analysis'))
    import eval_stage_a_classifier as a
    import eval_final_publication_tables as fp

    primary, _, _ = fp.load(m2.FEAT_PATH, m2.SPEC_PATH, m2.CLIN_PATH, a.read_dedup_override(m2.DEDUP_PATH))
    df = primary.copy().reset_index(drop=True)
    df['I_dir_miss'] = df['record_MSE_time_equal'].isna().astype(float)

    print('Extracting M0+S4 and M0+S4+PF_seg on 239 cases...', flush=True)
    ext = extract_features_239(df['case_id'].astype(str).tolist())
    df = df.merge(ext, on='case_id', how='left', validate='one_to_one')
    df['I_dir_miss_s4'] = df['s4_msd'].isna().astype(float)
    assert int((df['I_dir_miss_s4'] == 0).sum()) == 164
    assert (df['pf_msd'].isna() == df['s4_msd'].isna()).all()

    # Univariate comparison
    obs167 = df[df['I_dir_miss'] == 0]
    obs164 = df[df['I_dir_miss_s4'] == 0]
    y167 = obs167['clinical_pregnancy'].to_numpy(dtype=int)
    y164 = obs164['clinical_pregnancy'].to_numpy(dtype=int)

    uni = []
    for sub, ys, col, lbl in [
        (obs167, y167, 'record_MSE_time_equal', 'M0_ER-MSD (n=167)'),
        (obs164, y164, 's4_msd',                'M0+S4_ER-MSD (n=164)'),
        (obs164, y164, 'pf_msd',                'M0+S4+PFseg_ER-MSD (n=164)'),
        (obs167, y167, 'anterior_ER_mean_paired', 'M0_前壁ER (n=167)'),
        (obs164, y164, 'pf_ant',                  'M0+S4+PFseg_前壁ER (n=164)'),
        (obs167, y167, 'posterior_ER_mean_paired','M0_后壁ER (n=167)'),
        (obs164, y164, 'pf_post',                 'M0+S4+PFseg_后壁ER (n=164)'),
    ]:
        v = sub[col].to_numpy(dtype=float)
        uni.append(dict(
            feature=lbl, n=len(sub),
            preg_med=round(float(np.median(v[ys == 1])), 4),
            nonpreg_med=round(float(np.median(v[ys == 0])), 4),
            raw_AUC=round(m2.fast_auc(ys, v), 4),
            mw_p=round(float(mannwhitneyu(v[ys == 1], v[ys == 0], alternative='two-sided').pvalue), 4),
        ))
    uni_df = pd.DataFrame(uni)

    dir_cols_set = set(m2.D3_DIR + ['s4_ant', 's4_post', 's4_msd', 'pf_ant', 'pf_post', 'pf_msd'])
    specs = [
        dict(name='G1',            cols=m2.CORE4 + ['bmi']),
        dict(name='G2_M0',         cols=m2.CORE4 + ['bmi', 'I_dir_miss']),
        dict(name='G2_S4',         cols=m2.CORE4 + ['bmi', 'I_dir_miss_s4']),
        dict(name='G4_M0',         cols=m2.CORE4 + ['bmi', 'I_dir_miss'] + m2.D3_V2 + m2.D3_DIR),
        dict(name='G4_M0S4',       cols=m2.CORE4 + ['bmi', 'I_dir_miss_s4'] + m2.D3_V2 + ['s4_ant', 's4_post', 's4_msd']),
        dict(name='G4_M0S4PF',     cols=m2.CORE4 + ['bmi', 'I_dir_miss_s4'] + m2.D3_V2 + ['pf_ant', 'pf_post', 'pf_msd']),
        dict(name='G2+MSD_M0',     cols=m2.CORE4 + ['bmi', 'I_dir_miss'] + m2.D1_MSD),
        dict(name='G2+MSD_M0S4',   cols=m2.CORE4 + ['bmi', 'I_dir_miss_s4'] + ['s4_msd']),
        dict(name='G2+MSD_M0S4PF', cols=m2.CORE4 + ['bmi', 'I_dir_miss_s4'] + ['pf_msd']),
    ]
    pairs = [
        ('G1',          'G4_M0S4PF',     'M0+S4+PFseg full dynamic vs G1'),
        ('G4_M0',       'G4_M0S4PF',     'G4_M0S4PF vs frozen G4_M0'),
        ('G4_M0S4',     'G4_M0S4PF',     'G4_M0S4PF vs G4_M0S4 (marginal effect of PF)'),
        ('G1',          'G2+MSD_M0S4PF', 'M0+S4+PFseg ablation vs G1'),
        ('G2_S4',       'G2+MSD_M0S4PF', 'M0+S4+PFseg ablation vs G2_S4'),
        ('G2+MSD_M0',   'G2+MSD_M0S4PF', 'G2+MSD_M0S4PF vs frozen G2+MSD_M0'),
        ('G2+MSD_M0S4', 'G2+MSD_M0S4PF', 'G2+MSD_M0S4PF vs G2+MSD_M0S4 (marginal effect of PF)'),
    ]

    y239 = df['clinical_pregnancy'].to_numpy(dtype=int)
    all_perf, all_pair = [], []
    for rm in ['L2_NestedCV', 'L2_FixedC01']:
        pf, pb, ra, rb = evaluate_models(df, specs, dir_cols_set, rm)
        pr = m2.paired_comparisons(y239, pb, ra, rb, pairs, 'Full239_WithBMI', rm)
        all_perf.append(pf); all_pair.append(pr)

    perf_df = pd.concat(all_perf, ignore_index=True)
    pair_df = pd.concat(all_pair, ignore_index=True)

    uni_df.to_csv(OUT_DIR / 'final_pfseg_univariate.csv', index=False, encoding='utf-8-sig')
    perf_df.to_csv(OUT_DIR / 'final_pfseg_cv_performance.csv', index=False, encoding='utf-8-sig')
    pair_df.to_csv(OUT_DIR / 'final_pfseg_cv_paired.csv', index=False, encoding='utf-8-sig')

    print(f'\nDone in {time.monotonic()-t0:.1f}s')
    print('\n=== 1. Univariate Comparison ===')
    print(uni_df.to_string(index=False))
    print('\n=== 2. Full239_WithBMI L2_NestedCV ===')
    print(perf_df[perf_df['reg_mode'] == 'L2_NestedCV'].to_string(index=False))
    print('\n=== 3. Full239_WithBMI L2_FixedC01 ===')
    print(perf_df[perf_df['reg_mode'] == 'L2_FixedC01'].to_string(index=False))
    print('\n=== 4. Paired Comparisons (L2_NestedCV) ===')
    cols_p = ['comparison', 'rep_dAUC_mean', 'rep_AUC_win_rate', 'pbar_dAUC', 'cond_OOF_dAUC_ci_lo', 'cond_OOF_dAUC_ci_hi', 'rep_dBrier_mean']
    print(pair_df[pair_df['reg_mode'] == 'L2_NestedCV'][cols_p].to_string(index=False))


if __name__ == '__main__':
    main()
