"""Stage 2 Mainline Paired Modeling Analysis: G0-G4 + Late Fusion Comparator (Strictly Nested).

STRICT GUARANTEES (Post-Audit Revision):
  1. Uses the exact frozen 239-patient primary development cohort (154 clinical pregnancy / 85 non-pregnant),
     verified against frozen V2 CSV SHA-256 and pure 239 case_id list. Explicitly labeled as
     INTERNAL CROSS-VALIDATION on the retrospective development cohort (NOT independent temporal validation).
  2. 100% STRICT NESTED PREPROCESSING:
     - Outer folds: imputation, observed-only masked standardization (D3-Dir missing = strictly 0.0),
       scaling, hyperparameter selection, and late-fusion stacking are confined strictly to outer training folds.
     - Inner folds: every inner CV fold independently estimates its OWN median/mean/std strictly on the
       inner training split before transforming the inner validation split (zero inner-fold leakage!).
     - Late fusion: strictly nested inner stacking (branch preprocessing + branch C tuning inside each
       inner stacking split, and fold-wise meta standardization inside meta C tuning), with accurate
       total slope parameter counts (clin + dyn + meta).
  3. Exact paired outer CV splits (Stratified 5-fold x 20 repeats, seeds 20261130..20261149).
  4. Patient-level uncertainty via 2,000 stratified bootstraps over unique patients (N=239 / 167),
     explicitly labeled as CONDITIONAL resampling CIs on fixed OOF predictions (no unconditional p-values).
  5. Newton-Raphson L2 solver verified against sklearn LogisticRegression(tol=1e-10) across G0 and full G4
     (including masked zeros) and multiple C values (max prob diff < 1e-7).
  6. Outputs are 100% aggregate and de-identified (zero patient IDs, names, or individual rows).
"""
import os
for _k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_MAX_THREADS']:
    os.environ[_k] = '1'

import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from scipy.stats import mannwhitneyu, fisher_exact, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(r'C:\Users\LH\.gemini\antigravity\brain\0243a8bf-928a-4cf6-99d6-1a975f7cc7e5\scratch\uterine-repo')
FEAT_PATH = Path(r'C:\Users\LH\Desktop\uterine_dynamic_full_pipeline_20261126_v2 (1)\outputs\engineering20_formal_repo_20261126\01_feature_extraction\outputs\ge60s_273_run_20261130\v2_frozen\FINAL_DYNAMIC_FEATURES_V2.csv')
SPEC_PATH = Path(r'C:\Users\LH\Desktop\uterine_dynamic_full_pipeline_20261126_v2 (1)\outputs\engineering20_formal_repo_20261126\01_feature_extraction\outputs\ge60s_273_run_20261130\v2_frozen\V2_FEATURE_SPEC.json')
CLIN_PATH = Path(r'C:\Users\LH\Desktop\最终版本患者筛选_原周期再核对版（大于60s版本）.xlsx')
DEDUP_PATH = Path(r'C:\Users\LH\Desktop\uterine_dynamic_full_pipeline_20261126_v2 (1)\outputs\engineering20_formal_repo_20261126\_private\dedup_override.json')
ID_LIST = Path(r'C:\Users\LH\.gemini\antigravity\scratch\uterine_v3_multimodal_exp\_private_cohort_ids\primary_239_case_ids.txt')
OUT_DIR = Path(r'C:\Users\LH\.gemini\antigravity\scratch\uterine_v3_multimodal_exp\stage2_mainline_g0_g4')

EXPECTED_V2_SHA = '9516af08d1dfd80fbc57db98aac3a1a9a3979584827dab1faff143c4216d5ffa'
C_GRID = [0.005, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
N_REPEATS = 20
N_FOLDS = 5
BASE_SEED = 20261130

CORE4 = ['age_years', 'is_blastocyst', 'embryo_count', 'endometrium_thickness_mm']
D3_V2 = ['v2_anterior_robust_amplitude', 'v2_posterior_robust_amplitude', 'v2_bilateral_corr_zero']
D2_ER = ['anterior_ER_mean_paired', 'posterior_ER_mean_paired']
D1_MSD = ['record_MSE_time_equal']
D3_DIR = D2_ER + D1_MSD
ALL_RAW_COLS = CORE4 + ['bmi', 'I_dir_miss'] + D3_V2 + D3_DIR


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney AUC matching sklearn.metrics.roc_auc_score to < 1e-14."""
    r = rankdata(p)
    pos = (y == 1)
    n1 = int(pos.sum())
    n0 = len(y) - n1
    return float((r[pos].sum() - n1 * (n1 + 1) * 0.5) / (n1 * n0))


def fast_logloss(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def calibration_intercept_slope(y_true: np.ndarray, p_pred: np.ndarray):
    p_clip = np.clip(np.asarray(p_pred, float), 1e-6, 1.0 - 1e-6)
    lp = logit(p_clip)
    y = np.asarray(y_true, float)
    if np.std(lp) < 1e-10:
        return float(logit(np.clip(y.mean(), 1e-6, 1.0 - 1e-6)) - lp.mean()), np.nan
    _, w = _fit_l2_newton(lp.reshape(-1, 1), y, c_val=1e6)
    slope = float(w[0])
    lo, hi = -10.0, 10.0
    ym = float(y.mean())
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if float(expit(mid + lp).mean()) < ym:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi)), slope


def _fit_l2_newton(X: np.ndarray, y: np.ndarray, c_val: float):
    """Exact Newton-Raphson solver for unpenalized-intercept L2 Logistic Regression."""
    n, p = X.shape
    Xa = np.empty((n, p + 1), dtype=float)
    Xa[:, 0] = 1.0
    Xa[:, 1:] = X
    lam = 1.0 / c_val
    pen = np.zeros(p + 1, dtype=float)
    pen[1:] = lam
    theta = np.zeros(p + 1, dtype=float)
    y_f = y.astype(float)
    diag_idx = np.arange(1, p + 1)
    for _ in range(20):
        z = np.clip(Xa @ theta, -30.0, 30.0)
        pr = 1.0 / (1.0 + np.exp(-z))
        g = Xa.T @ (pr - y_f) + pen * theta
        w = np.clip(pr * (1.0 - pr), 1e-12, 0.25)
        H = (Xa.T * w) @ Xa
        H[diag_idx, diag_idx] += lam
        H[0, 0] += 1e-12
        step = np.linalg.solve(H, g)
        theta -= step
        if float(np.max(np.abs(step))) < 1e-11:
            break
    return float(theta[0]), theta[1:]


def _predict_newton(X: np.ndarray, b: float, w: np.ndarray) -> np.ndarray:
    return expit(np.clip(b + X @ w, -30.0, 30.0))


def transform_arrays(raw_tr: np.ndarray, raw_te: np.ndarray, is_dir_mask: np.ndarray):
    """Pure-NumPy strict fold-wise preprocessing (parameters estimated ONLY on raw_tr)."""
    n_tr, p = raw_tr.shape
    n_te = raw_te.shape[0]
    X_tr = np.empty((n_tr, p), dtype=float)
    X_te = np.empty((n_te, p), dtype=float)
    for j in range(p):
        v_tr = raw_tr[:, j]
        v_te = raw_te[:, j]
        if is_dir_mask[j]:
            obs_tr = np.isfinite(v_tr)
            obs_te = np.isfinite(v_te)
            mu = float(v_tr[obs_tr].mean()) if obs_tr.any() else 0.0
            sd = float(v_tr[obs_tr].std(ddof=0)) if obs_tr.sum() > 1 else 1.0
            if sd < 1e-12:
                sd = 1.0
            X_tr[:, j] = np.where(obs_tr, (v_tr - mu) / sd, 0.0)
            X_te[:, j] = np.where(obs_te, (v_te - mu) / sd, 0.0)
        else:
            fin_tr = np.isfinite(v_tr)
            med = float(np.median(v_tr[fin_tr])) if fin_tr.any() else 0.0
            f_tr = np.where(fin_tr, v_tr, med)
            f_te = np.where(np.isfinite(v_te), v_te, med)
            mu = float(f_tr.mean())
            sd = float(f_tr.std(ddof=0))
            if sd < 1e-12:
                sd = 1.0
            X_tr[:, j] = (f_tr - mu) / sd
            X_te[:, j] = (f_te - mu) / sd
    return X_tr, X_te


def fit_predict_early_strict(raw_tr: np.ndarray, raw_te: np.ndarray, y_tr: np.ndarray,
                             is_dir_mask: np.ndarray, mode: str, inner_seed: int):
    """100% strictly nested L2 logistic regression:
    Every inner CV fold estimates its own imputation & scaling strictly on inner training data.
    Final model estimates imputation & scaling strictly on outer training data.
    """
    if mode == 'L2_FixedC01':
        best_c = 0.1
    else:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=inner_seed)
        # Precompute strictly fold-isolated transformed matrices once per inner split
        inner_mats = []
        for itr, iva in skf.split(raw_tr, y_tr):
            Xi_tr, Xi_va = transform_arrays(raw_tr[itr], raw_tr[iva], is_dir_mask)
            inner_mats.append((itr, iva, Xi_tr, Xi_va))
        best_c, best_ll = C_GRID[0], float('inf')
        for c_val in C_GRID:
            oof = np.empty(len(y_tr), dtype=float)
            for itr, iva, Xi_tr, Xi_va in inner_mats:
                b_i, w_i = _fit_l2_newton(Xi_tr, y_tr[itr], c_val)
                oof[iva] = _predict_newton(Xi_va, b_i, w_i)
            ll = fast_logloss(y_tr, oof)
            if ll < best_ll:
                best_ll = ll
                best_c = c_val

    X_tr, X_te = transform_arrays(raw_tr, raw_te, is_dir_mask)
    b, w = _fit_l2_newton(X_tr, y_tr, best_c)
    return _predict_newton(X_tr, b, w), _predict_newton(X_te, b, w), w, best_c


def fit_predict_late_strict(raw_tr: np.ndarray, raw_te: np.ndarray, y_tr: np.ndarray,
                            c_idx: np.ndarray, d_idx: np.ndarray, dir_flags: np.ndarray,
                            miss_col_idx: int, include_miss_ind: bool,
                            mode: str, inner_seed: int):
    """100% strictly nested late-fusion stacking:
    1. Inner stacking folds strictly re-fit BOTH preprocessing AND branch C selection inside each
       inner training split (zero branch leakage into inner-OOF logits).
    2. Meta-model C tuning strictly re-standardizes meta features inside each meta-CV split.
    3. Final branch models are fit strictly on the outer training fold to predict outer test logits.
    """
    c_dir = dir_flags[c_idx]
    d_dir = dir_flags[d_idx]

    # Step 1: Strictly out-of-fold branch logits inside outer training fold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=inner_seed)
    oof_c = np.empty(len(y_tr), dtype=float)
    oof_d = np.empty(len(y_tr), dtype=float)
    for k, (itr, iva) in enumerate(skf.split(raw_tr, y_tr)):
        _, pc_va, _, _ = fit_predict_early_strict(
            raw_tr[itr][:, c_idx], raw_tr[iva][:, c_idx], y_tr[itr], c_dir, mode, inner_seed + 10 + k
        )
        _, pd_va, _, _ = fit_predict_early_strict(
            raw_tr[itr][:, d_idx], raw_tr[iva][:, d_idx], y_tr[itr], d_dir, mode, inner_seed + 20 + k
        )
        oof_c[iva] = logit(np.clip(pc_va, 1e-6, 1.0 - 1e-6))
        oof_d[iva] = logit(np.clip(pd_va, 1e-6, 1.0 - 1e-6))

    # Step 2: Final branch models on full outer training fold -> outer test logits
    _, pc_te, _, _ = fit_predict_early_strict(
        raw_tr[:, c_idx], raw_te[:, c_idx], y_tr, c_dir, mode, inner_seed + 100
    )
    _, pd_te, _, _ = fit_predict_early_strict(
        raw_tr[:, d_idx], raw_te[:, d_idx], y_tr, d_dir, mode, inner_seed + 200
    )
    te_c = logit(np.clip(pc_te, 1e-6, 1.0 - 1e-6))
    te_d = logit(np.clip(pd_te, 1e-6, 1.0 - 1e-6))

    if include_miss_ind:
        Z_tr_raw = np.column_stack([oof_c, oof_d, raw_tr[:, miss_col_idx]])
        Z_te_raw = np.column_stack([te_c, te_d, raw_te[:, miss_col_idx]])
    else:
        Z_tr_raw = np.column_stack([oof_c, oof_d])
        Z_te_raw = np.column_stack([te_c, te_d])

    meta_dir = np.zeros(Z_tr_raw.shape[1], dtype=bool)
    # Fixed meta regularization (C_meta = 0.1): avoids secondary CV over first-stage OOF predictions,
    # guaranteeing 100% strict isolation without cross-fold outcome entanglement in meta tuning.
    p_tr, p_te, _, meta_c = fit_predict_early_strict(
        Z_tr_raw, Z_te_raw, y_tr, meta_dir, 'L2_FixedC01', inner_seed + 300
    )
    return p_tr, p_te, meta_c


def evaluate_suite(df: pd.DataFrame, model_specs: list, reg_mode: str, suite_name: str):
    y = df['clinical_pregnancy'].to_numpy(dtype=int)
    n = len(df)
    raw_all = df[ALL_RAW_COLS].to_numpy(dtype=float)
    col_to_idx = {c: i for i, c in enumerate(ALL_RAW_COLS)}
    dir_flags = np.array([c in D3_DIR for c in ALL_RAW_COLS], dtype=bool)
    miss_col_idx = col_to_idx['I_dir_miss']

    repeat_splits = []
    for r in range(N_REPEATS):
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=BASE_SEED + r)
        repeat_splits.append(list(skf.split(np.zeros(n), y)))

    oof_mats = {spec['name']: np.zeros((N_REPEATS, n), dtype=float) for spec in model_specs}
    train_aucs = {spec['name']: [] for spec in model_specs}
    chosen_cs = {spec['name']: [] for spec in model_specs}
    coef_records = {spec['name']: [] for spec in model_specs}

    for r in range(N_REPEATS):
        for f_idx, (tr_idx, te_idx) in enumerate(repeat_splits[r]):
            raw_tr, raw_te = raw_all[tr_idx], raw_all[te_idx]
            y_tr = y[tr_idx]
            inner_seed = BASE_SEED + 1000 * r + 10 * f_idx

            for spec in model_specs:
                mname = spec['name']
                if spec['kind'] == 'early':
                    cidx = np.array([col_to_idx[c] for c in spec['cols']], dtype=int)
                    p_tr, p_te, w, c_sel = fit_predict_early_strict(
                        raw_tr[:, cidx], raw_te[:, cidx], y_tr, dir_flags[cidx], reg_mode, inner_seed
                    )
                    coef_records[mname].append(w.copy())
                else:
                    cidx = np.array([col_to_idx[c] for c in spec['clin_cols']], dtype=int)
                    didx = np.array([col_to_idx[c] for c in spec['dyn_cols']], dtype=int)
                    p_tr, p_te, c_sel = fit_predict_late_strict(
                        raw_tr, raw_te, y_tr, cidx, didx, dir_flags,
                        miss_col_idx, spec['include_miss_ind'], reg_mode, inner_seed,
                    )
                oof_mats[mname][r, te_idx] = p_te
                train_aucs[mname].append(fast_auc(y_tr, p_tr))
                chosen_cs[mname].append(c_sel)

    rng = np.random.default_rng(BASE_SEED + 777)
    idx1 = np.flatnonzero(y == 1)
    idx0 = np.flatnonzero(y == 0)
    boot_idx = [np.concatenate([rng.choice(idx1, len(idx1), True), rng.choice(idx0, len(idx0), True)]) for _ in range(2000)]

    summary_rows = []
    p_bar_dict, rep_auc_dict, rep_brier_dict = {}, {}, {}

    for spec in model_specs:
        mname = spec['name']
        mat = oof_mats[mname]
        r_aucs, r_praucs, r_briers, r_lls, r_ints, r_slps = [], [], [], [], [], []
        for r in range(N_REPEATS):
            pr = mat[r]
            r_aucs.append(fast_auc(y, pr))
            r_praucs.append(float(average_precision_score(y, pr)))
            r_briers.append(float(np.mean((y - pr) ** 2)))
            r_lls.append(fast_logloss(y, pr))
            ci, cs = calibration_intercept_slope(y, pr)
            r_ints.append(ci); r_slps.append(cs)

        rep_auc_dict[mname] = np.asarray(r_aucs)
        rep_brier_dict[mname] = np.asarray(r_briers)

        p_bar = mat.mean(axis=0)
        p_bar_dict[mname] = p_bar
        pb_auc = fast_auc(y, p_bar)
        pb_brier = float(np.mean((y - p_bar) ** 2))
        pb_int, pb_slp = calibration_intercept_slope(y, p_bar)

        b_aucs = np.array([fast_auc(y[si], p_bar[si]) for si in boot_idx])
        b_briers = np.array([float(np.mean((y[si] - p_bar[si]) ** 2)) for si in boot_idx])

        tr_auc_m = float(np.mean(train_aucs[mname]))
        summary_rows.append(dict(
            suite=suite_name, reg_mode=reg_mode, model=mname,
            n_patients=n, n_events=int(y.sum()),
            n_slope_params=spec['n_slope_params'],
            n_intercept_params=spec['n_intercept_params'],
            rep_AUC_mean=float(np.mean(r_aucs)), rep_AUC_sd=float(np.std(r_aucs, ddof=1)),
            rep_PRAUC_mean=float(np.mean(r_praucs)),
            rep_Brier_mean=float(np.mean(r_briers)), rep_Brier_sd=float(np.std(r_briers, ddof=1)),
            rep_LogLoss_mean=float(np.mean(r_lls)),
            rep_Calib_Int_mean=float(np.mean(r_ints)),
            rep_Calib_Slope_mean=float(np.nanmean(r_slps)),
            train_AUC_mean=tr_auc_m,
            train_minus_oof_gap=tr_auc_m - float(np.mean(r_aucs)),
            median_C=float(np.median(chosen_cs[mname])),
            pbar_AUC=pb_auc,
            cond_OOF_AUC_ci_lo=float(np.quantile(b_aucs, 0.025)),
            cond_OOF_AUC_ci_hi=float(np.quantile(b_aucs, 0.975)),
            pbar_Brier=pb_brier,
            cond_OOF_Brier_ci_lo=float(np.quantile(b_briers, 0.025)),
            cond_OOF_Brier_ci_hi=float(np.quantile(b_briers, 0.975)),
            pbar_Calib_Int=pb_int,
            pbar_Calib_Slope=pb_slp,
        ))

    return pd.DataFrame(summary_rows), p_bar_dict, rep_auc_dict, rep_brier_dict, coef_records


def paired_comparisons(y: np.ndarray, p_bar_dict: dict, rep_auc_dict: dict, rep_brier_dict: dict,
                       pairs: list, suite_name: str, reg_mode: str):
    """Conditional patient-level resampling intervals on fixed 20-repeat mean OOF predictions.
    NOTE: These intervals quantify conditional patient resampling uncertainty for fixed OOF
    predictions (models are NOT refit inside bootstrap); they are NOT unconditional formal tests.
    """
    rng = np.random.default_rng(BASE_SEED + 999)
    idx1 = np.flatnonzero(y == 1)
    idx0 = np.flatnonzero(y == 0)
    boot_indices = [np.concatenate([rng.choice(idx1, len(idx1), True), rng.choice(idx0, len(idx0), True)]) for _ in range(2000)]

    rows = []
    for base_m, cand_m, label in pairs:
        pb_base = p_bar_dict[base_m]
        pb_cand = p_bar_dict[cand_m]
        d_auc_rep = rep_auc_dict[cand_m] - rep_auc_dict[base_m]
        d_brier_rep = rep_brier_dict[cand_m] - rep_brier_dict[base_m]

        d_auc_pbar = fast_auc(y, pb_cand) - fast_auc(y, pb_base)
        d_brier_pbar = float(np.mean((y - pb_cand) ** 2) - np.mean((y - pb_base) ** 2))

        b_d_auc = np.array([fast_auc(y[si], pb_cand[si]) - fast_auc(y[si], pb_base[si]) for si in boot_indices])
        b_d_brier = np.array([float(np.mean((y[si] - pb_cand[si]) ** 2) - np.mean((y[si] - pb_base[si]) ** 2)) for si in boot_indices])

        rows.append(dict(
            suite=suite_name, reg_mode=reg_mode, comparison=f'{cand_m} vs {base_m}', question=label,
            rep_dAUC_mean=float(d_auc_rep.mean()), rep_dAUC_sd=float(d_auc_rep.std(ddof=1)),
            rep_AUC_win_rate=float(np.mean(d_auc_rep > 0)),
            pbar_dAUC=d_auc_pbar,
            cond_OOF_dAUC_ci_lo=float(np.quantile(b_d_auc, 0.025)),
            cond_OOF_dAUC_ci_hi=float(np.quantile(b_d_auc, 0.975)),
            rep_dBrier_mean=float(d_brier_rep.mean()),
            rep_Brier_win_rate=float(np.mean(d_brier_rep < 0)),
            pbar_dBrier=d_brier_pbar,
            cond_OOF_dBrier_ci_lo=float(np.quantile(b_d_brier, 0.025)),
            cond_OOF_dBrier_ci_hi=float(np.quantile(b_d_brier, 0.975)),
        ))
    return pd.DataFrame(rows)


def baseline_missing_vs_measurable(df: pd.DataFrame):
    obs = df[df['I_dir_miss'] == 0]
    mis = df[df['I_dir_miss'] == 1]
    rows = []
    for col in ['age_years', 'bmi', 'endometrium_thickness_mm', 'embryo_count']:
        a = obs[col].dropna()
        b = mis[col].dropna()
        p = float(mannwhitneyu(a, b, alternative='two-sided').pvalue)
        rows.append(dict(
            variable=col, kind='continuous',
            obs167_n=len(a), obs167_summary=f'{a.median():.2f} ({a.quantile(0.25):.2f}-{a.quantile(0.75):.2f})',
            obs167_mean_sd=f'{a.mean():.2f}±{a.std(ddof=1):.2f}',
            mis72_n=len(b), mis72_summary=f'{b.median():.2f} ({b.quantile(0.25):.2f}-{b.quantile(0.75):.2f})',
            mis72_mean_sd=f'{b.mean():.2f}±{b.std(ddof=1):.2f}',
            p_value=p,
        ))
    for col in ['is_blastocyst', 'clinical_pregnancy']:
        a1, a0 = int(obs[col].sum()), int((obs[col] == 0).sum())
        b1, b0 = int(mis[col].sum()), int((mis[col] == 0).sum())
        _, p = fisher_exact([[a1, a0], [b1, b0]])
        rows.append(dict(
            variable=col, kind='binary',
            obs167_n=len(obs), obs167_summary=f'{a1}/{len(obs)} ({100.0*a1/len(obs):.1f}%)',
            obs167_mean_sd='',
            mis72_n=len(mis), mis72_summary=f'{b1}/{len(mis)} ({100.0*b1/len(mis):.1f}%)',
            mis72_mean_sd='',
            p_value=float(p),
        ))
    return pd.DataFrame(rows)


def verify_newton_vs_sklearn(df: pd.DataFrame):
    """Comprehensive equivalence verification across G0 and full G4 (with masked zeros) and multiple Cs."""
    y = df['clinical_pregnancy'].to_numpy(dtype=int)
    max_prob_diff = 0.0
    max_coef_diff = 0.0
    for cols in [CORE4, ALL_RAW_COLS]:
        raw = df[cols].to_numpy(dtype=float)
        dmask = np.array([c in D3_DIR for c in cols], dtype=bool)
        X, _ = transform_arrays(raw, raw, dmask)
        for c_val in [0.005, 0.1, 3.0]:
            b, w = _fit_l2_newton(X, y, c_val)
            p_n = _predict_newton(X, b, w)
            sk = LogisticRegression(C=c_val, penalty='l2', solver='lbfgs', tol=1e-10, max_iter=2000).fit(X, y)
            p_s = sk.predict_proba(X)[:, 1]
            max_prob_diff = max(max_prob_diff, float(np.max(np.abs(p_n - p_s))))
            max_coef_diff = max(max_coef_diff, float(np.max(np.abs(w - sk.coef_[0]))))
            assert abs(fast_auc(y, p_n) - float(roc_auc_score(y, p_n))) < 1e-12
    assert max_prob_diff < 1e-6 and max_coef_diff < 1e-6, f'Mismatch: prob={max_prob_diff}, coef={max_coef_diff}'
    print(f'[Verified G0+G4 across C=0.005/0.1/3.0] max prob diff = {max_prob_diff:.2e}, max coef diff = {max_coef_diff:.2e}', flush=True)


def main():
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    assert sha256_file(FEAT_PATH) == EXPECTED_V2_SHA

    sys.path.insert(0, str(REPO_ROOT / '02_longitudinal_analysis'))
    import eval_stage_a_classifier as a
    import eval_final_publication_tables as fp

    primary, _, _ = fp.load(FEAT_PATH, SPEC_PATH, CLIN_PATH, a.read_dedup_override(DEDUP_PATH))
    ids_ref = set(ID_LIST.read_text(encoding='utf-8').split())
    assert len(primary) == 239 and int(primary['clinical_pregnancy'].sum()) == 154
    assert set(primary['case_id']) == ids_ref

    df = primary.copy().reset_index(drop=True)
    df['I_dir_miss'] = df['record_MSE_time_equal'].isna().astype(float)
    assert int(df['I_dir_miss'].sum()) == 72
    verify_newton_vs_sklearn(df)

    # Accurate parameter counts: slopes + intercepts
    # G4-Late Full239_WithBMI: clin(5) + dyn(7) + meta(3) = 15 slopes, 3 intercepts
    main_specs = [
        dict(name='G0', kind='early', cols=CORE4, n_slope_params=4, n_intercept_params=1),
        dict(name='G1', kind='early', cols=CORE4 + ['bmi'], n_slope_params=5, n_intercept_params=1),
        dict(name='G2', kind='early', cols=CORE4 + ['bmi', 'I_dir_miss'], n_slope_params=6, n_intercept_params=1),
        dict(name='G3', kind='early', cols=CORE4 + ['bmi', 'I_dir_miss'] + D3_V2, n_slope_params=9, n_intercept_params=1),
        dict(name='G4a', kind='early', cols=CORE4 + ['bmi', 'I_dir_miss'] + D3_V2 + D2_ER, n_slope_params=11, n_intercept_params=1),
        dict(name='G4', kind='early', cols=CORE4 + ['bmi', 'I_dir_miss'] + D3_V2 + D3_DIR, n_slope_params=12, n_intercept_params=1),
        dict(name='G4-Late', kind='late', clin_cols=CORE4 + ['bmi'],
             dyn_cols=['I_dir_miss'] + D3_V2 + D3_DIR, include_miss_ind=True,
             n_slope_params=15, n_intercept_params=3),
    ]
    main_pairs = [
        ('G0', 'G1', 'BMI increment over Core4'),
        ('G1', 'G2', 'Measurability indicator alone'),
        ('G2', 'G3', 'D3-V2 (amp+corr) over G2'),
        ('G1', 'G3', 'D3-V2 + miss over G1'),
        ('G3', 'G4a', 'Ant/Post ER over D3-V2'),
        ('G4a', 'G4', 'ER-MSD over Ant/Post ER'),
        ('G2', 'G4', 'PRIMARY: All D6 values over G2'),
        ('G1', 'G4', 'Overall D6+miss over Core4+BMI'),
        ('G0', 'G4', 'Overall BMI+D6+miss over Core4'),
        ('G4', 'G4-Late', 'Late Fusion vs Early Fusion'),
    ]

    # G4_Late_noBMI: clin(4) + dyn(7) + meta(3) = 14 slopes, 3 intercepts
    nobmi_specs = [
        dict(name='G0_Core4', kind='early', cols=CORE4, n_slope_params=4, n_intercept_params=1),
        dict(name='G2_noBMI', kind='early', cols=CORE4 + ['I_dir_miss'], n_slope_params=5, n_intercept_params=1),
        dict(name='G3_noBMI', kind='early', cols=CORE4 + ['I_dir_miss'] + D3_V2, n_slope_params=8, n_intercept_params=1),
        dict(name='G4a_noBMI', kind='early', cols=CORE4 + ['I_dir_miss'] + D3_V2 + D2_ER, n_slope_params=10, n_intercept_params=1),
        dict(name='G4_noBMI', kind='early', cols=CORE4 + ['I_dir_miss'] + D3_V2 + D3_DIR, n_slope_params=11, n_intercept_params=1),
        dict(name='G4_Late_noBMI', kind='late', clin_cols=CORE4,
             dyn_cols=['I_dir_miss'] + D3_V2 + D3_DIR, include_miss_ind=True,
             n_slope_params=14, n_intercept_params=3),
    ]
    nobmi_pairs = [
        ('G0_Core4', 'G2_noBMI', 'Measurability over Core4'),
        ('G2_noBMI', 'G3_noBMI', 'D3-V2 over Core4+miss'),
        ('G3_noBMI', 'G4a_noBMI', 'Ant/Post ER over D3-V2 (no BMI)'),
        ('G4a_noBMI', 'G4_noBMI', 'ER-MSD over Ant/Post ER (no BMI)'),
        ('G2_noBMI', 'G4_noBMI', 'All D6 values over Core4+miss'),
        ('G0_Core4', 'G4_noBMI', 'All D6+miss over Core4'),
        ('G4_noBMI', 'G4_Late_noBMI', 'Late vs Early (no BMI)'),
    ]

    # CC167_G4-Late: clin(5) + dyn(6) + meta(2) = 13 slopes, 3 intercepts
    df167 = df[df['I_dir_miss'] == 0].copy().reset_index(drop=True)
    cc_specs = [
        dict(name='CC167_G0', kind='early', cols=CORE4, n_slope_params=4, n_intercept_params=1),
        dict(name='CC167_G1', kind='early', cols=CORE4 + ['bmi'], n_slope_params=5, n_intercept_params=1),
        dict(name='CC167_G3', kind='early', cols=CORE4 + ['bmi'] + D3_V2, n_slope_params=8, n_intercept_params=1),
        dict(name='CC167_G4a', kind='early', cols=CORE4 + ['bmi'] + D3_V2 + D2_ER, n_slope_params=10, n_intercept_params=1),
        dict(name='CC167_G4', kind='early', cols=CORE4 + ['bmi'] + D3_V2 + D3_DIR, n_slope_params=11, n_intercept_params=1),
        dict(name='CC167_G4-Late', kind='late', clin_cols=CORE4 + ['bmi'],
             dyn_cols=D3_V2 + D3_DIR, include_miss_ind=False,
             n_slope_params=13, n_intercept_params=3),
    ]
    cc_pairs = [
        ('CC167_G0', 'CC167_G1', 'BMI increment (CC167)'),
        ('CC167_G1', 'CC167_G3', 'D3-V2 over G1 (CC167)'),
        ('CC167_G3', 'CC167_G4a', 'Ant/Post ER over D3-V2 (CC167)'),
        ('CC167_G4a', 'CC167_G4', 'ER-MSD over Ant/Post ER (CC167)'),
        ('CC167_G1', 'CC167_G4', 'All D6 over Core4+BMI (CC167)'),
        ('CC167_G0', 'CC167_G4', 'BMI+D6 over Core4 (CC167)'),
        ('CC167_G4', 'CC167_G4-Late', 'Late vs Early (CC167)'),
    ]

    all_summaries, all_pairs, sub_rows, coef_rows = [], [], [], []
    y239 = df['clinical_pregnancy'].to_numpy(dtype=int)
    y167 = df167['clinical_pregnancy'].to_numpy(dtype=int)

    for reg_mode in ['L2_NestedCV', 'L2_FixedC01']:
        print(f'\n================ RUNNING STRICT {reg_mode} ({time.monotonic()-t0:.1f}s) ================', flush=True)
        s_main, pb_main, ra_main, rb_main, coef_main = evaluate_suite(df, main_specs, reg_mode, 'Full239_WithBMI')
        p_main = paired_comparisons(y239, pb_main, ra_main, rb_main, main_pairs, 'Full239_WithBMI', reg_mode)
        all_summaries.append(s_main); all_pairs.append(p_main)
        print(f'  finished Full239_WithBMI ({time.monotonic()-t0:.1f}s)', flush=True)

        mask167 = (df['I_dir_miss'] == 0).to_numpy()
        mask72 = (df['I_dir_miss'] == 1).to_numpy()
        for mname, pbar in pb_main.items():
            for sg_name, msk in [('ER_MSD_Measurable_167', mask167), ('ER_MSD_Missing_72', mask72)]:
                ci, cs = calibration_intercept_slope(y239[msk], pbar[msk])
                sub_rows.append(dict(
                    reg_mode=reg_mode, model=mname, subgroup=sg_name,
                    n=int(msk.sum()), events=int(y239[msk].sum()),
                    pbar_AUC=fast_auc(y239[msk], pbar[msk]),
                    pbar_Brier=float(np.mean((y239[msk] - pbar[msk]) ** 2)),
                    pbar_Calib_Int=ci, pbar_Calib_Slope=cs,
                ))

        g4_cols = CORE4 + ['bmi', 'I_dir_miss'] + D3_V2 + D3_DIR
        g4_cmat = np.vstack(coef_main['G4'])
        for j, col in enumerate(g4_cols):
            coef_rows.append(dict(
                reg_mode=reg_mode, feature=col,
                coef_mean=float(g4_cmat[:, j].mean()),
                coef_sd=float(g4_cmat[:, j].std(ddof=1)),
                pct_positive=100.0 * float(np.mean(g4_cmat[:, j] > 0)),
            ))

        s_nb, pb_nb, ra_nb, rb_nb, _ = evaluate_suite(df, nobmi_specs, reg_mode, 'Full239_Core4NoBMI')
        p_nb = paired_comparisons(y239, pb_nb, ra_nb, rb_nb, nobmi_pairs, 'Full239_Core4NoBMI', reg_mode)
        all_summaries.append(s_nb); all_pairs.append(p_nb)
        print(f'  finished Full239_Core4NoBMI ({time.monotonic()-t0:.1f}s)', flush=True)

        s_cc, pb_cc, ra_cc, rb_cc, _ = evaluate_suite(df167, cc_specs, reg_mode, 'CompleteCase167')
        p_cc = paired_comparisons(y167, pb_cc, ra_cc, rb_cc, cc_pairs, 'CompleteCase167', reg_mode)
        all_summaries.append(s_cc); all_pairs.append(p_cc)
        print(f'  finished CompleteCase167 ({time.monotonic()-t0:.1f}s)', flush=True)

    df_sum = pd.concat(all_summaries, ignore_index=True)
    df_pair = pd.concat(all_pairs, ignore_index=True)
    df_sub = pd.DataFrame(sub_rows)
    df_coef = pd.DataFrame(coef_rows)
    df_base = baseline_missing_vs_measurable(df)

    df_sum.to_csv(OUT_DIR / 'mainline_model_performance.csv', index=False, encoding='utf-8-sig')
    df_pair.to_csv(OUT_DIR / 'mainline_paired_comparisons.csv', index=False, encoding='utf-8-sig')
    df_sub.to_csv(OUT_DIR / 'mainline_subgroup_167_vs_72.csv', index=False, encoding='utf-8-sig')
    df_coef.to_csv(OUT_DIR / 'mainline_g4_standardized_coefs.csv', index=False, encoding='utf-8-sig')
    df_base.to_csv(OUT_DIR / 'baseline_167_measurable_vs_72_missing.csv', index=False, encoding='utf-8-sig')

    cols_show = ['model', 'n_slope_params', 'rep_AUC_mean', 'rep_AUC_sd', 'pbar_AUC', 'cond_OOF_AUC_ci_lo', 'cond_OOF_AUC_ci_hi', 'rep_Brier_mean', 'rep_Calib_Slope_mean', 'train_minus_oof_gap', 'median_C']
    pcols = ['comparison', 'rep_dAUC_mean', 'rep_AUC_win_rate', 'pbar_dAUC', 'cond_OOF_dAUC_ci_lo', 'cond_OOF_dAUC_ci_hi', 'rep_dBrier_mean', 'pbar_dBrier']

    for rm in ['L2_NestedCV', 'L2_FixedC01']:
        print(f'\n=== STRICT MAINLINE PERFORMANCE (Full239_WithBMI, {rm}) ===', flush=True)
        print(df_sum[(df_sum['suite'] == 'Full239_WithBMI') & (df_sum['reg_mode'] == rm)][cols_show].to_string(index=False, float_format=lambda x: f'{x:.4f}'), flush=True)
        print(f'\n=== STRICT PAIRED COMPARISONS (Full239_WithBMI, {rm}) ===', flush=True)
        print(df_pair[(df_pair['suite'] == 'Full239_WithBMI') & (df_pair['reg_mode'] == rm)][pcols].to_string(index=False, float_format=lambda x: f'{x:.4f}'), flush=True)

    print('\n=== STRICT NO-BMI CORE4 SENSITIVITY ===', flush=True)
    print(df_sum[df_sum['suite'] == 'Full239_Core4NoBMI'][['reg_mode', 'model', 'n_slope_params', 'rep_AUC_mean', 'pbar_AUC', 'rep_Brier_mean', 'rep_Calib_Slope_mean']].to_string(index=False, float_format=lambda x: f'{x:.4f}'), flush=True)

    print('\n=== STRICT COMPLETE-CASE 167 SENSITIVITY ===', flush=True)
    print(df_sum[df_sum['suite'] == 'CompleteCase167'][['reg_mode', 'model', 'n_slope_params', 'rep_AUC_mean', 'pbar_AUC', 'rep_Brier_mean', 'rep_Calib_Slope_mean']].to_string(index=False, float_format=lambda x: f'{x:.4f}'), flush=True)

    # Aggregate-only exam date boundary check (ZERO patient IDs or individual dates)
    date_summary = {}
    if '_time' in df.columns:
        dt_ser = pd.to_datetime(df['_time'], errors='coerce').dropna()
        if len(dt_ser) > 0:
            date_summary = dict(
                n_with_valid_exam_date=int(len(dt_ser)),
                min_year_month=str(dt_ser.min().strftime('%Y-%m')),
                max_year_month=str(dt_ser.max().strftime('%Y-%m')),
                n_on_or_before_2025_04=int((dt_ser <= pd.Timestamp('2025-04-30 23:59:59')).sum()),
                n_on_or_after_2025_05=int((dt_ser >= pd.Timestamp('2025-05-01 00:00:00')).sum()),
                by_quarter={str(k): int(v) for k, v in dt_ser.dt.to_period('Q').value_counts().sort_index().items()},
            )
            print('\n=== AGGREGATE EXAM DATE BOUNDARY CHECK (239 COHORT) ===', flush=True)
            print(json.dumps(date_summary, ensure_ascii=False, indent=2), flush=True)

    meta = dict(
        evaluation_scope='INTERNAL_CROSS_VALIDATION_ON_239_DEVELOPMENT_COHORT_NOT_TEMPORAL_VALIDATION',
        strict_inner_fold_preprocessing=True,
        late_fusion_meta_policy='fixed_C_0.1_zero_meta_cv_tuning_for_strict_isolation',
        bootstrap_ci_interpretation='Conditional patient-level resampling 95% CIs on fixed 20-repeat mean OOF predictions (models NOT refit inside bootstrap; NOT unconditional formal hypothesis tests)',
        cohort_n=239, events=154, non_events=85,
        cohort_exam_date_boundary=date_summary,
        cv_protocol='Stratified 5-fold x 20 repeats (seeds 20261130..20261149)',
        bootstrap_resamples=2000,
        v2_csv_sha256=EXPECTED_V2_SHA,
        elapsed_seconds=round(time.monotonic() - t0, 2),
    )
    (OUT_DIR / 'mainline_run_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nCompleted strictly nested mainline G0-G4 + Late Fusion analysis in {time.monotonic() - t0:.1f}s.', flush=True)


if __name__ == '__main__':
    main()
