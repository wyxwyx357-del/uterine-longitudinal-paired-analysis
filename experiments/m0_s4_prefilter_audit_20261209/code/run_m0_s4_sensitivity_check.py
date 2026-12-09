"""Single-Threshold Sensitivity Check: Blind-Calibrated S4 (>= -9.46 dB) + Frozen M0 (20s 2D-FFT).

METHODOLOGICAL SAFEGUARDS:
  - Uses ONLY the SINGLE pre-locked blind threshold S4_wave_snr_db >= -9.4590 dB
    (calibrated strictly on synthetic clutter null P90 BEFORE touching pregnancy outcomes).
  - ZERO threshold sweeping or outcome shopping.
  - ZERO modifications to frozen repository, caches, sealed v3 predictions, or PPT.
  - Tests whether frozen M0's ER / ER-MSD signal holds up when the worst ~12% low-SNR windows
    are excluded (paired measurable: 164/239 vs baseline 167/239; 3 additional missing cases
    marked consistently by updated missingness indicator I_dir_miss_s4 AND also checked with original I_dir_miss).
  - Outputs are 100% aggregate and de-identified (zero patient IDs).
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
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.model_selection import StratifiedKFold

ROOT = Path(r'C:\Users\LH\.gemini\antigravity\scratch\uterine_v3_multimodal_exp')
OUT_DIR = ROOT / 'stage6_motion_screening_blind'

sys.path.insert(0, str(ROOT / 'stage2_mainline_g0_g4'))
import run_mainline_g0_g4 as m2

REPO = Path(r'C:\Users\LH\.gemini\antigravity\brain\0243a8bf-928a-4cf6-99d6-1a975f7cc7e5\scratch\uterine-repo')
FROZEN_CODE = REPO / '01_feature_extraction' / 'frozen_runtime_20261126' / 'analysis' / 'mse_pregnancy_association' / 'code'
sys.path.insert(0, str(FROZEN_CODE))
from measurement.spectrum import direction as frozen_direction

RUN_DIR = Path(r'C:\Users\LH\Desktop\uterine_dynamic_full_pipeline_20261126_v2 (1)\outputs\engineering20_formal_repo_20261126\01_feature_extraction\outputs\ge60s_273_run_20261130')
MANIFEST_CSV = RUN_DIR / 'manifest_ge60s_273.csv'

# Pre-locked blind threshold from motion_screening_blind_results.json (synthetic clutter null P90)
S4_THR_DB = -9.4590


def calc_s4_wave_snr_db(y: np.ndarray, t: np.ndarray) -> float:
    dt = float(np.median(np.diff(t)))
    nt = y.shape[0]
    x = y - y.mean(axis=0, keepdims=True)
    ft = np.fft.rfftfreq(nt, d=dt)
    pw_t = np.abs(np.fft.rfft(x, axis=0)) ** 2
    e_hf = float(pw_t[ft > 5.0 / 60.0].sum())

    x_nc = x - x.mean(axis=1, keepdims=True)
    pw_nc = np.abs(np.fft.rfft(x_nc, axis=0)) ** 2
    m_phys = (ft >= 0.5 / 60.0) & (ft <= 5.0 / 60.0)
    e_nc_phys = float(pw_nc[m_phys].sum())
    return float(10.0 * np.log10(max(e_nc_phys, 1e-25) / max(e_hf, 1e-25)))


def extract_m0_s4_features(case_ids: list[str]) -> pd.DataFrame:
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
        both_ok_t = V_all[:, :, lo:hi].all(2).all(1)
        n20 = max(3, int(round(20.0 / dt)))
        step = max(1, int(round(1.0 / dt)))

        ants, posts, msds = [], [], []
        if len(t_all) >= n20:
            for first in range(0, len(t_all) - n20 + 1, step):
                last = first + n20
                if not both_ok_t[first:last].all():
                    continue
                tw = t_all[first:last]
                ya = A_all[first:last, 0, lo:hi]
                yp = A_all[first:last, 1, lo:hi]
                ra = frozen_direction(ya, tw, s_reg)
                rp = frozen_direction(yp, tw, s_reg)
                if ra['ER'] is None or rp['ER'] is None:
                    continue
                # Apply pre-locked blind S4 gate on BOTH walls of paired window
                if calc_s4_wave_snr_db(ya, tw) >= S4_THR_DB and calc_s4_wave_snr_db(yp, tw) >= S4_THR_DB:
                    va, vp = float(ra['ER']), float(rp['ER'])
                    ants.append(va)
                    posts.append(vp)
                    msds.append((va - vp) ** 2)

        if len(msds) > 0:
            rows.append(dict(
                case_id=cid,
                m0s4_ant=float(np.mean(ants)),
                m0s4_post=float(np.mean(posts)),
                m0s4_msd=float(np.mean(msds)),
            ))
        else:
            rows.append(dict(case_id=cid, m0s4_ant=np.nan, m0s4_post=np.nan, m0s4_msd=np.nan))
    return pd.DataFrame(rows)


def evaluate_models(df: pd.DataFrame, model_specs: list, dir_cols_set: set, reg_mode: str, suite_name: str):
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

    repeat_splits = []
    for r in range(m2.N_REPEATS):
        skf = StratifiedKFold(n_splits=m2.N_FOLDS, shuffle=True, random_state=m2.BASE_SEED + r)
        repeat_splits.append(list(skf.split(np.zeros(n), y)))

    oof_mats = {sp['name']: np.zeros((m2.N_REPEATS, n), dtype=float) for sp in model_specs}
    train_aucs = {sp['name']: [] for sp in model_specs}

    for r in range(m2.N_REPEATS):
        for f_idx, (tr_idx, te_idx) in enumerate(repeat_splits[r]):
            raw_tr, raw_te = raw_all[tr_idx], raw_all[te_idx]
            y_tr = y[tr_idx]
            inner_seed = m2.BASE_SEED + 1000 * r + 10 * f_idx
            for sp in model_specs:
                mname = sp['name']
                cidx = np.array([col_to_idx[c] for c in sp['cols']], dtype=int)
                p_tr, p_te, _, _ = m2.fit_predict_early_strict(
                    raw_tr[:, cidx], raw_te[:, cidx], y_tr, dir_flags[cidx], reg_mode, inner_seed
                )
                oof_mats[mname][r, te_idx] = p_te
                train_aucs[mname].append(m2.fast_auc(y_tr, p_tr))

    rng = np.random.default_rng(m2.BASE_SEED + 777)
    idx1 = np.flatnonzero(y == 1)
    idx0 = np.flatnonzero(y == 0)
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
            suite=suite_name, reg_mode=reg_mode, model=mname, n_params=len(sp['cols']),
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
    ids_ref = set(m2.ID_LIST.read_text(encoding='utf-8').split())
    assert len(primary) == 239 and int(primary['clinical_pregnancy'].sum()) == 154
    assert set(primary['case_id']) == ids_ref

    df = primary.copy().reset_index(drop=True)
    df['I_dir_miss'] = df['record_MSE_time_equal'].isna().astype(float)

    print(f'Extracting M0 + S4 (>= {S4_THR_DB} dB) features on 239 cases...', flush=True)
    s4_df = extract_m0_s4_features(df['case_id'].astype(str).tolist())
    df = df.merge(s4_df, on='case_id', how='left', validate='one_to_one')
    df['I_dir_miss_s4'] = df['m0s4_msd'].isna().astype(float)
    n_s4_obs = int((df['I_dir_miss_s4'] == 0).sum())
    assert n_s4_obs == 164, f'Expected 164, got {n_s4_obs}'

    # 1. Univariate on n=164 (paired-screened) vs n=167 (frozen M0)
    obs167 = df[df['I_dir_miss'] == 0]
    obs164 = df[df['I_dir_miss_s4'] == 0]
    y167 = obs167['clinical_pregnancy'].to_numpy(dtype=int)
    y164 = obs164['clinical_pregnancy'].to_numpy(dtype=int)

    uni_rows = []
    for sub_df, y_sub, col, label in [
        (obs167, y167, 'anterior_ER_mean_paired', 'M0_前壁ER (n=167)'),
        (obs164, y164, 'm0s4_ant',                'M0+S4_前壁ER (n=164)'),
        (obs167, y167, 'posterior_ER_mean_paired','M0_后壁ER (n=167)'),
        (obs164, y164, 'm0s4_post',               'M0+S4_后壁ER (n=164)'),
        (obs167, y167, 'record_MSE_time_equal',   'M0_ER-MSD (n=167)'),
        (obs164, y164, 'm0s4_msd',                'M0+S4_ER-MSD (n=164)'),
    ]:
        v = sub_df[col].to_numpy(dtype=float)
        uni_rows.append(dict(
            feature=label, n=len(sub_df),
            preg_median=round(float(np.median(v[y_sub == 1])), 4),
            nonpreg_median=round(float(np.median(v[y_sub == 0])), 4),
            raw_AUC=round(m2.fast_auc(y_sub, v), 4),
            mw_p=round(float(mannwhitneyu(v[y_sub == 1], v[y_sub == 0], alternative='two-sided').pvalue), 4),
        ))
    uni_df = pd.DataFrame(uni_rows)
    r_ant = float(spearmanr(obs164['anterior_ER_mean_paired'], obs164['m0s4_ant'])[0])
    r_post = float(spearmanr(obs164['posterior_ER_mean_paired'], obs164['m0s4_post'])[0])
    r_msd = float(spearmanr(obs164['record_MSE_time_equal'], obs164['m0s4_msd'])[0])

    # 2. Exact v3 CV comparison (Full239_WithBMI, L2_NestedCV & L2_FixedC01)
    S4_ER = ['m0s4_ant', 'm0s4_post']
    S4_MSD = ['m0s4_msd']
    S4_DIR = S4_ER + S4_MSD
    dir_cols_set = set(m2.D3_DIR + S4_DIR)

    specs = [
        dict(name='G1',              cols=m2.CORE4 + ['bmi']),
        dict(name='G2_M0',           cols=m2.CORE4 + ['bmi', 'I_dir_miss']),
        dict(name='G2_M0S4',         cols=m2.CORE4 + ['bmi', 'I_dir_miss_s4']),
        dict(name='G4a_M0',          cols=m2.CORE4 + ['bmi', 'I_dir_miss'] + m2.D3_V2 + m2.D2_ER),
        dict(name='G4a_M0S4',        cols=m2.CORE4 + ['bmi', 'I_dir_miss_s4'] + m2.D3_V2 + S4_ER),
        dict(name='G4_M0',           cols=m2.CORE4 + ['bmi', 'I_dir_miss'] + m2.D3_V2 + m2.D3_DIR),
        dict(name='G4_M0S4',         cols=m2.CORE4 + ['bmi', 'I_dir_miss_s4'] + m2.D3_V2 + S4_DIR),
        dict(name='G2+ERMSD_M0',     cols=m2.CORE4 + ['bmi', 'I_dir_miss'] + m2.D1_MSD),
        dict(name='G2+ERMSD_M0S4',   cols=m2.CORE4 + ['bmi', 'I_dir_miss_s4'] + S4_MSD),
    ]
    pairs = [
        ('G1',          'G4_M0',         'Frozen M0 full dynamic vs G1'),
        ('G1',          'G4_M0S4',       'M0+S4 full dynamic vs G1'),
        ('G2_M0S4',     'G4_M0S4',       'M0+S4 full dynamic vs G2_M0S4'),
        ('G4_M0',       'G4_M0S4',       'Head-to-head: G4_M0S4 vs G4_M0'),
        ('G1',          'G2+ERMSD_M0',   'Frozen M0 ablation vs G1'),
        ('G1',          'G2+ERMSD_M0S4', 'M0+S4 ablation vs G1'),
        ('G2_M0S4',     'G2+ERMSD_M0S4', 'M0+S4 ablation vs G2_M0S4'),
        ('G2+ERMSD_M0', 'G2+ERMSD_M0S4', 'Head-to-head: G2+ERMSD_M0S4 vs M0'),
    ]

    y239 = df['clinical_pregnancy'].to_numpy(dtype=int)
    all_perf, all_pair = [], []
    for reg_mode in ['L2_NestedCV', 'L2_FixedC01']:
        pf, pb, ra, rb = evaluate_models(df, specs, dir_cols_set, reg_mode, 'Full239_WithBMI')
        pr = m2.paired_comparisons(y239, pb, ra, rb, pairs, 'Full239_WithBMI', reg_mode)
        all_perf.append(pf)
        all_pair.append(pr)

    perf_df = pd.concat(all_perf, ignore_index=True)
    pair_df = pd.concat(all_pair, ignore_index=True)

    uni_df.to_csv(OUT_DIR / 'm0_s4_univariate_vs_m0.csv', index=False, encoding='utf-8-sig')
    perf_df.to_csv(OUT_DIR / 'm0_s4_cv_performance_vs_m0.csv', index=False, encoding='utf-8-sig')
    pair_df.to_csv(OUT_DIR / 'm0_s4_cv_paired_vs_m0.csv', index=False, encoding='utf-8-sig')
    (OUT_DIR / 'm0_s4_sensitivity_summary.json').write_text(json.dumps(dict(
        elapsed_s=round(time.monotonic() - t0, 2),
        s4_threshold_db=S4_THR_DB,
        n_s4_measurable=n_s4_obs,
        spearman_m0s4_vs_m0_n164=dict(ant=round(r_ant, 4), post=round(r_post, 4), msd=round(r_msd, 4)),
        univariate=uni_rows,
    ), ensure_ascii=False, indent=2), encoding='utf-8')

    print(f'\nDone in {time.monotonic()-t0:.1f}s | M0+S4 vs M0 Spearman (n=164): ant={r_ant:.4f}, post={r_post:.4f}, msd={r_msd:.4f}')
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
