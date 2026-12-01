"""Versioned export from immutable V1/Shadow caches; no tracking or outcomes.

Run with Python -B. Existing files are never overwritten. CSV cells inherited
from V1 are read/written as strings, including empty cells and leading zeros.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import csv
import hashlib
import io
import json
import subprocess
import unittest
import numpy as np
from v2_shadow.common import ROOT, digest, load_npz, clean
from v2_shadow.features import (aggregate, epsilon_filtered, per_section,
                                pair_length_statistics, span_fraction)

VERSION = 'v2-frozen-20261130-cov70-span70'
BASE = '95fa3b233329b4b258e3fc84db2b0bc8b213c13f'
SHADOW = ROOT / '01_feature_extraction/outputs/v2_shadow_20261130'
OUT = ROOT / '01_feature_extraction/outputs/v2_frozen_20261130'
NEW_SOURCE = ('export_v2_frozen.py', 'test_v2_frozen_export.py')
V1 = ROOT.parents[1] / 'outputs/p29/f/FINAL_DYNAMIC_FEATURES.csv'
MANIFEST = ROOT.parents[1] / 'outputs/strict20_v1_production_20261129/manifest.csv'
AMP = ['v2_anterior_robust_amplitude', 'v2_posterior_robust_amplitude']
PAIR = ['v2_exploratory_anterior_pair_length_centered',
        'v2_exploratory_posterior_pair_length_centered']
CORR = 'v2_bilateral_corr_zero'
MAPPING = dict(zip(AMP + [CORR, CORR + '_median'] + PAIR, [
    'interval_SD_mean_ant_cov70_span70', 'interval_SD_mean_post_cov70_span70',
    'bilateral_corr_zero_fisher_cov70_span70', 'bilateral_corr_zero_median_cov70_span70',
    'pairlength_3A_SD_mean_ant_cov70_span70', 'pairlength_3A_SD_mean_post_cov70_span70']))
NUMERIC = list(AMP + [CORR, CORR + '_median'] + PAIR)
for prefix in AMP:
    NUMERIC += [prefix + '_' + suffix for suffix in (
        'valid_section_count', 'requested_section_count',
        'valid_section_fraction', 'retained_span_fraction')]
for prefix in PAIR:
    NUMERIC += [prefix + '_' + suffix for suffix in (
        'valid_section_fraction', 'retained_span_fraction')]
NUMERIC += ['v2_bilateral_' + suffix for suffix in (
    'valid_pair_count', 'requested_pair_count', 'valid_pair_fraction',
    'retained_span_fraction', 'common_duration_s', 'min_wall_activity')]
STATUSES = [p + '_status' for p in AMP + [CORR] + PAIR]
COLUMNS = ['case_id', 'v2_spec_version', 'v2_outcomes_read', 'v2_input_status'] + NUMERIC + STATUSES


def git_observations():
    commands = [
        'branch --show-current', 'rev-parse HEAD', 'rev-parse main',
        'merge-base HEAD ' + BASE,
        'diff --ignore-cr-at-eol --name-only', 'diff --cached --name-only',
        'diff --name-only -- 01_feature_extraction/frozen_runtime_20261126/',
        'diff --name-only']
    out = {}
    for command in commands:
        p = subprocess.run(['git', *command.split()], cwd=ROOT,
                           capture_output=True, text=True, encoding='utf-8')
        if p.returncode:
            raise RuntimeError('Read-only Git command failed: ' + command)
        out['git ' + command] = p.stdout.rstrip('\r\n')
    return out


def assert_gate(observations):
    assert observations['git branch --show-current'] == 'v2-shadow-features-20261130'
    assert observations['git rev-parse HEAD'] == BASE
    assert observations['git merge-base HEAD ' + BASE] == BASE
    for command in ['git diff --ignore-cr-at-eol --name-only',
                    'git diff --cached --name-only',
                    'git diff --name-only -- 01_feature_extraction/frozen_runtime_20261126/']:
        assert observations[command] == '', 'Startup/end diff gate failed'


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames
        assert columns and len(columns) == len(set(columns))
        rows = list(reader)
        assert all(None not in r and None not in r.values() for r in rows)
    return columns, rows


def validate_ids(rows):
    ids = [r['case_id'] for r in rows]
    if any(not isinstance(x, str) or not x or x != x.strip() for x in ids):
        raise ValueError('Empty or non-exact identifier')
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate identifier')
    return ids


def exact_join(v1_columns, v1_rows, new_columns, new_rows):
    if set(v1_columns) & set(new_columns) != {'case_id'}:
        raise ValueError('Additional table must have no V1 column overlap except key')
    original = validate_ids(v1_rows)
    additional = validate_ids(new_rows)
    if original != additional:
        raise ValueError('Exact string IDs and row order must agree')
    suffix = [k for k in new_columns if k != 'case_id']
    return v1_columns + suffix, [dict(a, **{k: b[k] for k in suffix})
                                for a, b in zip(v1_rows, new_rows)]


def number(value):
    if value is None or value == '':
        return np.nan
    return float(value)


def missing_row(case_id):
    return dict(case_id=case_id, v2_spec_version=VERSION, v2_outcomes_read='false',
                v2_input_status='missing_upstream_input',
                **{k: np.nan for k in NUMERIC},
                **{k: 'missing_upstream_input' for k in STATUSES})


def spatial_qc(values, s):
    good = np.isfinite(values)
    count = int(good.sum())
    requested = len(values)
    fraction = count / requested
    span = span_fraction(s, good)
    passed = (count >= 3 and fraction + 1e-12 >= .70
              and np.isfinite(span) and span + 1e-12 >= .70)
    return dict(status='completed' if passed else 'insufficient_spatial_support',
                valid_section_count=count, requested_section_count=requested,
                valid_section_fraction=fraction, retained_span_fraction=span)


def equal_number(a, b):
    a, b = number(a), number(b)
    return bool((np.isnan(a) and np.isnan(b)) or
                (np.isfinite(a) and np.isfinite(b) and abs(a-b) < 1e-12))


def export_row(case_id, record, metric):
    row = missing_row(case_id)
    if record['status'] != 'evaluable':
        assert metric['status'] == 'missing_upstream_input'
        return row
    assert metric['status'] == 'evaluable'
    row['v2_input_status'] = 'evaluable_a0'
    values, support = metric['values'], metric['support']
    row.update({column: number(values[key]) for column, key in MAPPING.items()})
    # Reuse the verified numerical functions only to recover per-wall support.
    # No compute_spacetime, V1 summary, M1, video or tracking calls are made.
    maps = load_npz(record['maps'])
    tracks, grid = load_npz(record['tracks']), load_npz(record['grid'])
    ids = np.flatnonzero((maps['s'] >= .2) & (maps['s'] <= .8))
    s = np.asarray(maps['s'])[ids]
    amp = per_section(epsilon_filtered(maps)[:, :, ids])[:, :, 0]
    length, _ = pair_length_statistics(tracks, grid)
    length = length[0, :, ids, 0].T
    assert length.shape == amp.shape == (2, len(ids))
    for names, measurements in [(AMP, amp), (PAIR, length)]:
        for wall, name in enumerate(names):
            qc = spatial_qc(measurements[wall], s)
            for key, value in qc.items():
                column = name + '_' + key
                if column in COLUMNS:
                    row[column] = value
            recomputed = aggregate(measurements[wall], s, .70, .70, 'mean')
            assert equal_number(row[name], recomputed), 'Existing Shadow values/support disagree'
            assert np.isfinite(row[name]) == (qc['status'] == 'completed')
    row[CORR + '_status'] = ('completed' if np.isfinite(row[CORR])
                             else 'insufficient_spatial_support')
    row['v2_bilateral_requested_pair_count'] = support['requested_sections']
    for suffix in ['valid_pair_count', 'valid_pair_fraction', 'retained_span_fraction',
                   'common_duration_s', 'min_wall_activity']:
        row['v2_bilateral_' + suffix] = number(support['bilateral_' + suffix])
    assert row['v2_bilateral_requested_pair_count'] == len(ids)
    valid_corr = (support['bilateral_valid_pair_count'] >= 3
                  and support['bilateral_valid_pair_fraction'] + 1e-12 >= .70
                  and number(support['bilateral_retained_span_fraction']) + 1e-12 >= .70)
    assert np.isfinite(row[CORR]) == valid_corr
    return row


def cell(value):
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return ''
    return str(value)


def write_csv_new(path, columns, rows):
    with Path(path).open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows({k: cell(r[k]) for k in columns} for r in rows)


def write_json_new(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(clean(value), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def snapshot(records, observations):
    groups = {}
    for label, directory in [
        ('frozen_runtime', ROOT/'01_feature_extraction/frozen_runtime_20261126'),
        ('shadow_source', ROOT/'01_feature_extraction/v2_shadow'),
        ('shadow_outputs', SHADOW)]:
        files = [p for p in directory.rglob('*') if p.is_file()
                 and not (label == 'shadow_source' and p.name in NEW_SOURCE)]
        groups[label] = {str(p.resolve()): digest(p) for p in sorted(files)}
    npzs = sorted({r[k] for r in records if r['status'] == 'evaluable'
                   for k in ['maps', 'tracks', 'grid']})
    assert len(npzs) == 78
    groups['original_npz'] = {p: digest(p) for p in npzs}
    groups['v1_table'] = {str(V1): digest(V1)}
    groups['manifest'] = {str(MANIFEST): digest(MANIFEST)}
    groups['existing_eol_diff'] = {str(ROOT/p): digest(ROOT/p) for p in
                                  observations['git diff --name-only'].splitlines()}
    return groups


def public_manifest(groups):
    """Opaque labels avoid exposing original NPZ/directory identities."""
    result = {}
    for group, items in groups.items():
        entries = [{'file': f'{group}/{i:04d}', 'sha256': sha}
                   for i, (_, sha) in enumerate(sorted(items.items()))]
        payload = json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()
        result[group] = dict(count=len(entries),
                             manifest_sha256=hashlib.sha256(payload).hexdigest(),
                             files=entries)
    return result


def file_inventory():
    return {str(p.relative_to(ROOT)).replace('\\', '/') for p in ROOT.rglob('*')
            if p.is_file() and '.git' not in p.relative_to(ROOT).parts}


def summaries(rows):
    result = {}
    for name in MAPPING:
        x = np.array([number(r[name]) for r in rows]); x = x[np.isfinite(x)]
        result[name] = dict(n=int(len(x)), denominator_a0=26, denominator_all=40,
                            **{k: float(v) for k, v in zip(
                                ['P10', 'P25', 'P50', 'P75', 'P90', 'min', 'max'],
                                np.r_[np.quantile(x, [.1, .25, .5, .75, .9]), x.min(), x.max()])})
    return result


def crosscheck_shadow(rows, stats):
    _, old = read_csv(SHADOW/'feature_coverage_and_distributions.csv')
    old = {r['feature']: r for r in old}
    errors = {}
    for name, shadow_key in MAPPING.items():
        reference = old[shadow_key]
        actual = stats[name]
        assert int(reference['denominator']) == 26
        assert actual['n'] == int(reference['available_n'])
        delta = max(abs(actual[a]-number(reference[b])) for a, b in [
            ('P10', 'p10'), ('P50', 'median'), ('P90', 'p90'), ('min', 'min'), ('max', 'max')])
        assert delta < 1e-12
        errors[name] = dict(n=actual['n'], max_distribution_abs_diff=delta)
    return dict(status='PASS', features=errors,
                compared_statistics=['P10', 'P50', 'P90', 'min', 'max'],
                P25_P75='Computed from the new final CSV; not stored in old Shadow CSV')


def verify_rows(v1_columns, original, new_columns, additional, final_columns, final):
    assert len(original) == len(additional) == len(final) == 40
    assert validate_ids(original) == validate_ids(additional) == validate_ids(final)
    assert set(new_columns) & set(v1_columns) == {'case_id'}
    assert final_columns[:len(v1_columns)] == v1_columns
    assert all(a[k] == b[k] for a, b in zip(original, final) for k in v1_columns)
    missing = [r for r in additional if r['v2_input_status'] == 'missing_upstream_input']
    assert len(missing) == 14
    assert sum(r['v2_input_status'] == 'evaluable_a0' for r in additional) == 26
    assert all(r[k] == '' for r in missing for k in NUMERIC)
    assert all(r[k] == 'missing_upstream_input' for r in missing for k in STATUSES)
    return dict(status='PASS', rows=40, evaluable_a0=26, missing_upstream_input=14,
                exact_id_order=True, overlapping_nonkey_columns=0,
                changed_V1_cells=0, V1_numeric_max_abs_diff=0.0,
                V1_missing_positions_unchanged=True, missing_input_numeric_cells_blank=True)


def equivalence(rows):
    result = {}
    for v2, v1 in zip(AMP, ['anterior_amplitude', 'posterior_amplitude']):
        pairs = [(number(r[v2]), number(r[v1])) for r in rows
                 if np.isfinite(number(r[v1]))]
        assert pairs and all(np.isfinite(a) for a, _ in pairs)
        error = max(abs(a-b) for a, b in pairs)
        assert error < 1e-12
        result[v2] = dict(n=len(pairs), max_abs_diff=error)
    return dict(status='PASS', walls=result)


def unit_tests():
    from v2_shadow import test_v2_frozen_export
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_v2_frozen_export)
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    assert result.wasSuccessful(), 'Export unit tests failed'
    return dict(status='PASS', tests_run=result.testsRun, failures=len(result.failures),
                errors=len(result.errors))


def report_text(provenance, stats, checks, counts, evidence):
    lines = ['# V2 测量层正式冻结报告', '',
        f'- spec_version: `{VERSION}`',
        '- outcomes_read=false；真实视频读取帧数=0；无追踪重跑、无新扰动或合成验证。',
        '- 本次仅复用既有 V1/Shadow 缓存、逐例中间结果与已验证函数。', '',
        '## Git provenance', '']
    for command, value in provenance['before'].items():
        if command != 'git diff --name-only':
            lines += [f'- `{command}` → `{value if value else "(empty)"}`']
    lines += [f'- 执行前后既有 EOL-only 文件数量均为 {counts["existing_eol_diff"]}；精确列表与逐文件 SHA-256 完全不变；无新增已跟踪文件 diff。',
              '- 上述三条 diff 门禁执行后仍为空；本地 main SHA 未变。',
              '- V1 冻结依据：此前 SOURCE_LOCK/verify_environment 核验 exit code=0；本次另对受保护文件逐一复核 SHA-256。', '',
              '## 冻结角色与使用契约', '',
              '| 角色 | 字段 |', '|---|---|',
              '| 正式主测量（V2） | v2_anterior_robust_amplitude；v2_posterior_robust_amplitude；v2_bilateral_corr_zero |',
              '| 正式主测量（V1 原样继承） | anterior_ER_mean_paired；posterior_ER_mean_paired；record_MSE_time_equal |',
              '| 最终主分析外保留 / 工程归档 | R2_frequency_cpm |',
              '| 历史对照 / QC | V1 anterior_amplitude；posterior_amplitude；V2 覆盖与连续支持 QC；bilateral_corr_zero_median 敏感性值 |',
              '| 探索性测量 | V2 前/后壁 pair_length_centered（③A）；V1 m1_prop_rate_min_per_min |',
              '| Shadow 留档，不进核心 | ③B 线性去趋势 pair-length；④ fixed-noise ATF |', '',
              '下游建模以 V2 稳健振幅为主 Amplitude，V1 振幅仅作历史对照与 QC。严禁将 V1 与 V2 Amplitude 作为两个独立预测变量同时输入同一模型。M1 数值及缺失状态从 V1 原样继承，仅角色降级为探索性；additional 表不复制任何 V1 非键列。', '',
              '## 唯一锁定的测量定义', '',
              '- s_range=[0.2,0.8]；有效比例≥70%、有效数≥3、保留跨度≥70%。全部可分析截面/配对参与聚合及跨度计算，禁止搜索或挑选子集。浮点边界沿用既有 Shadow 的 1e-12 数值容差。',
              '- 幅度：冻结 V1 band_limited_signal，逐连续段≥12 s、频带0.5–5次/分；段内总体 SD 按样本数加权 RMS，再对全部可分析截面取算术平均；不跨缺口滤波。',
              '- 双壁相关：冻结 filtered_runs；同一截面前后壁共同连续段≥15 s，段内 Pearson r 经 clip ±(1−1e−7) 后以 n_b−3 加权 Fisher-z 合并，跨截面等权 Fisher-z；median 仅敏感性/QC。方差≤1e−12 时 Pearson 未定义而保留 NaN；不另设低活跃度排除规则。',
              '- common_duration_s：对每个具有共同连续支持的固定配对，先求该配对合格时间区间的并集长度，再跨这些配对取算术平均；包括 Pearson 未定义但时域支持存在的配对。min_wall_activity：每配对两壁 pooled MAD（1.4826×MAD）的较小值，再跨同一共同支持配对取中位数。',
              '- ③A：仅在 (seg_inner,seg_outer,pose_epoch) 分别恒定且有效步连续、时长≥15 s 的块内计算 `R(t) = (L(t) - median(L)) / median(L)`；不同点的 segment_id 不必相等。各块 SD 按样本数加权 RMS，再跨全部可分析截面 mean；不跨断口。',
              '- 任一主测量未通过规则保持 NaN；缺上游输入的14行所有 V2 数值（包括 QC）均为空。真实零值如实保留，缺失不补0。', '',
              '## 70% 规则的冻结依据', '',
              '按用户已确认的覆盖率与扰动稳定性平衡冻结，未使用妊娠结局或 AUC，也不宣称“最佳门槛”。既有19例完整检查的随机删2截面（10 seed）记录如下；本轮未重跑实验。span≥70%继续限制极端单侧缺失。', '',
              '| 既有指标 | cov80_span70 paired_n/19 | cov70_span70 paired_n/19 | ICC(A,1) 80→70 | Spearman 80→70 |',
              '|---|---:|---:|---:|---:|']
    for label, low, high in evidence:
        lines.append(f'| {label} | {low["paired_n_median"]}/19 | {high["paired_n_median"]}/19 | {float(low["ICC_A1_median"]):.8g} → {float(high["ICC_A1_median"]):.8g} | {float(low["Spearman_median"]):.8g} → {float(high["Spearman_median"]):.8g} |')
    lines += ['', '## 本次导出表的覆盖与分布', '',
              '以下统计全部直接读取新生成的 FINAL_DYNAMIC_FEATURES_V2.csv 计算；分位数为线性分位数。26为可评估A0检查数，40为总检查数。', '',
              '| feature | n/26 | n/40 | P10 | P25 | P50 | P75 | P90 | min | max |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, d in stats.items():
        lines.append('| ' + ' | '.join([name, f'{d["n"]}/26', f'{d["n"]}/40'] +
            [f'{d[k]:.12g}' for k in ['P10','P25','P50','P75','P90','min','max']]) + ' |')
    lines += ['', 'bilateral_corr_zero：真实分布没有明显贴边或饱和，病例间存在数值差异。该表述不作临床或生理机制推断。', '',
              '## 自动化核验与只读保护', '',
              f'- 单元测试：{checks["1_unit_tests"]["tests_run"]}/{checks["1_unit_tests"]["tests_run"]} PASS。',
              '- 行/列：40/40；ID字符串及行序完全一致；V1原列逐单元格相同；非键列名重叠0；14行缺上游数值全空。',
              f'- 旧 Shadow 交叉核验：6项覆盖数一致；已有分位数/极值最大误差={max(d["max_distribution_abs_diff"] for d in checks["3_shadow_crosscheck"]["features"].values()):.17g}。P25/P75为本次从新表计算。',
              '- V1完整病例幅度等价性：' + '；'.join(f'{name} n={d["n"]}, max_abs_diff={d["max_abs_diff"]:.17g}' for name,d in checks['4_complete_case_equivalence']['walls'].items()) + '。',
              '- 全部5项核验 PASS；受保护既有文件逐文件 SHA-256 零变更。',
              '- 保护文件数量：' + '；'.join(f'{k}={v}' for k,v in counts.items()) + '。',
              '- 只新增两个指定脚本及本目录五份产物；无其他新文件，无暂存、提交或推送。',
              '- 完整逐文件保护哈希以不含身份的组内编号保存在 V2_FREEZE_VERIFICATION.json；SPEC记录各组清单哈希及产物SHA-256。', '',
              '产物：V2_ADDITIONAL_FEATURES.csv、FINAL_DYNAMIC_FEATURES_V2.csv、V2_FEATURE_SPEC.json、V2_FEATURE_FREEZE_REPORT.md、V2_FREEZE_VERIFICATION.json。', '']
    return '\n'.join(lines)


def main():
    before = git_observations(); assert_gate(before)
    assert not OUT.exists(), 'Output directory must not already exist'
    assert subprocess.run(['git','check-ignore','-q',str(OUT.relative_to(ROOT))],
                          cwd=ROOT, capture_output=True).returncode == 0
    records = json.loads((SHADOW/'records_local.json').read_text(encoding='utf-8'))
    assert len(records) == 40 and [r['ordinal'] for r in records] == list(range(40))
    protected = snapshot(records, before)
    inventory = file_inventory()
    tests = unit_tests()
    v1_columns, v1_rows = read_csv(V1)
    _, manifest = read_csv(MANIFEST)
    assert validate_ids(v1_rows) == validate_ids(manifest)
    assert len(v1_rows) == 40
    new_rows = []
    for source, record in zip(v1_rows, records):
        metric = json.loads((SHADOW/'real_metrics'/f'{record["ordinal"]:03d}.json').read_text(encoding='utf-8'))
        assert metric['ordinal'] == record['ordinal']
        assert (source['a0_status'] == 'completed') == (record['status'] == 'evaluable')
        new_rows.append(export_row(source['case_id'], record, metric))
    # Validate the join before creating any output files.
    final_columns, final_rows = exact_join(v1_columns, v1_rows, COLUMNS, new_rows)
    OUT.mkdir(parents=True, exist_ok=False)
    write_csv_new(OUT/'V2_ADDITIONAL_FEATURES.csv', COLUMNS, new_rows)
    write_csv_new(OUT/'FINAL_DYNAMIC_FEATURES_V2.csv', final_columns, final_rows)
    nc, nr = read_csv(OUT/'V2_ADDITIONAL_FEATURES.csv')
    fc, fr = read_csv(OUT/'FINAL_DYNAMIC_FEATURES_V2.csv')
    stats = summaries(fr)
    checks = dict(
        **{'1_unit_tests': tests},
        **{'2_rows_and_columns': verify_rows(v1_columns, v1_rows, nc, nr, fc, fr)},
        **{'3_shadow_crosscheck': crosscheck_shadow(fr, stats)},
        **{'4_complete_case_equivalence': equivalence(fr)})
    _, stress = read_csv(SHADOW/'perturbation_seed_summary.csv')
    stress = {r['feature']: r for r in stress if r['kind'] == 'drop_random_2'}
    evidence = [(label, stress[key+'_cov80_span70'], stress[key+'_cov70_span70']) for label,key in [
        ('前壁 SD+mean', 'interval_SD_mean_ant'), ('双壁 Fisher r','bilateral_corr_zero_fisher')]]
    after = git_observations(); assert_gate(after)
    assert before == after, 'Git observations changed'
    current = snapshot(records, after)
    assert protected == current, 'Protected file bytes or inventory changed'
    assert not ((file_inventory()-inventory) - {
        '01_feature_extraction/outputs/v2_frozen_20261130/V2_ADDITIONAL_FEATURES.csv',
        '01_feature_extraction/outputs/v2_frozen_20261130/FINAL_DYNAMIC_FEATURES_V2.csv'}), 'Unexpected new file'
    public = public_manifest(protected)
    counts = {k: v['count'] for k,v in public.items()}
    provenance = dict(before=before, after=after, existing_eol_only_file_count=counts['existing_eol_diff'],
                      existing_diff_file_list=before['git diff --name-only'].splitlines(),
                      existing_diff_list_and_sha256_unchanged=True, no_new_tracked_diff=True)
    integrity = dict(status='PASS', protected_groups=counts, changed_files=0,
        git_provenance=provenance, outcomes_read=False, real_video_frames_read=0,
        new_perturbations_run=0, new_synthetic_validations_run=0, tracking_runs=0,
        only_two_new_scripts_and_five_outputs=True,
        prior_SOURCE_LOCK_and_verify_environment_exit_code=0,
        per_file_sha256=public)
    checks['5_readonly_integrity'] = integrity
    report = report_text(provenance, stats, checks, counts, evidence)
    with (OUT/'V2_FEATURE_FREEZE_REPORT.md').open('x', encoding='utf-8') as f:
        f.write(report)
    spec = dict(
        spec_version=VERSION, outcomes_read=False, real_video_frames_read=0,
        missing_policy='blank/NaN; never impute zero; all V2 numeric QC blank for missing upstream input',
        git_provenance=provenance,
        primary_measurements=AMP+[CORR,'anterior_ER_mean_paired','posterior_ER_mean_paired','record_MSE_time_equal'],
        excluded_from_final_primary_analysis=['R2_frequency_cpm'],
        legacy_reference_qc=['anterior_amplitude','posterior_amplitude'],
        sensitivity_and_qc=[CORR+'_median','coverage','retained_span','common_duration','min_wall_activity'],
        exploratory_measurements=PAIR+['m1_prop_rate_min_per_min'],
        shadow_archived_not_in_core=['3B linear-detrended pair-length','4 fixed-noise ATF'],
        collinearity_contract='Use V2 robust amplitude as the primary Amplitude. V1 amplitude is historical reference/QC only. Never jointly enter V1 and V2 Amplitude as independent predictors in the same model.',
        spatial_rule=dict(name='cov70_span70',s_range=[.2,.8],minimum_fraction=.70,
            minimum_count=3,minimum_retained_span_fraction=.70,numerical_boundary_tolerance=1e-12,
            valid_fraction='finite analyzable count / all requested count',
            retained_span_fraction='(max(s_valid)-min(s_valid))/(max(s_requested)-min(s_requested))',
            aggregation_members='all analyzable sections/pairs',subset_search_permitted=False),
        definitions=dict(
            robust_amplitude=dict(input='V1 epsilon_2s',filter='exact frozen band_limited_signal; 0.5-5 cycles/min; native continuous runs >=12 s; no gap bridging',
                temporal='sqrt(sum_b(n_b * population_SD_b**2)/sum_b(n_b))',spatial='arithmetic mean over all analyzable sections'),
            bilateral_corr_zero=dict(input='V1 A_2s, exact frozen filtered_runs',common_run_minimum_s=15,
                within_pair='tanh(sum_b((n_b-3)*atanh(clip(r_b,+/-(1-1e-7))))/sum_b(n_b-3))',
                across_pairs='tanh(mean_j(atanh(r_j)))',sensitivity='median_j(r_j) under identical cov70_span70',
                undefined_Pearson='variance <=1e-12 or undefined r remains NaN',additional_low_activity_exclusion=False,
                common_duration_s='For each fixed pair with >=15s common runs, union [interval_start_s[a],interval_end_s[b-1]]; then arithmetic mean across all common-supported pairs, including undefined Pearson pairs',
                min_wall_activity='Within each common-supported pair: min over two walls of pooled 1.4826*MAD on common runs; then median across common-supported pairs'),
            pair_length_3A=dict(length='Euclidean norm of corrected outer-inner paired coordinates',
                blocks='target_valid, pose_valid, finite coordinates, step_valid, constant individual seg_inner/seg_outer and pose_epoch; different point IDs may differ; duration >=15s',
                formula='R(t) = (L(t) - median(L)) / median(L)',centering='median separately inside each block; median(L)>0',
                temporal='sample-weighted RMS population SD of within-block R(t)',spatial='mean over all analyzable sections',linear_detrend=False),
            inherited_V1='Every original V1 column, value, missing cell, status and row order remains unchanged; M1 retained only once with exploratory role'),
        freezing_basis='User-authorized coverage/stability tradeoff from existing outcome-blind Shadow tests; no outcome/AUC or automatic best-threshold selection',
        cohort=dict(total=40,evaluable_a0=26,missing_upstream_input=14),
        protected_inputs_sha256={k:{'count':v['count'],'manifest_sha256':v['manifest_sha256']} for k,v in public.items()},
        formal_V1_table_sha256=digest(V1),manifest_csv_sha256=digest(MANIFEST),
        new_source_sha256={name:digest(ROOT/'01_feature_extraction/v2_shadow'/name) for name in NEW_SOURCE},
        output_sha256={name:digest(OUT/name) for name in ['V2_ADDITIONAL_FEATURES.csv','FINAL_DYNAMIC_FEATURES_V2.csv','V2_FEATURE_FREEZE_REPORT.md']},
        hash_contract='Full per-file protected input hashes are in V2_FREEZE_VERIFICATION.json using opaque group/ordinal labels. Verification hashes the other four outputs; neither JSON embeds its own recursive hash.',
        additional_columns=COLUMNS)
    write_json_new(OUT/'V2_FEATURE_SPEC.json', spec)
    verification = dict(spec_version=VERSION,outcomes_read=False,overall='PASS',checks=checks,
                        distributions_from_exported_final_csv=stats,
                        output_sha256={p.name:digest(p) for p in sorted(OUT.iterdir()) if p.is_file()})
    write_json_new(OUT/'V2_FREEZE_VERIFICATION.json', verification)
    assert sorted(p.name for p in OUT.iterdir()) == sorted([
        'V2_ADDITIONAL_FEATURES.csv','FINAL_DYNAMIC_FEATURES_V2.csv','V2_FEATURE_SPEC.json',
        'V2_FEATURE_FREEZE_REPORT.md','V2_FREEZE_VERIFICATION.json'])
    expected_new = {'01_feature_extraction/outputs/v2_frozen_20261130/'+p.name for p in OUT.iterdir()}
    assert file_inventory()-inventory == expected_new
    assert not inventory-file_inventory()
    assert before == git_observations()
    assert protected == snapshot(records, before)
    print(json.dumps(dict(overall='PASS',unit_tests=tests,
        rows_and_columns=checks['2_rows_and_columns'],
        shadow_crosscheck=checks['3_shadow_crosscheck'],
        amplitude_equivalence=checks['4_complete_case_equivalence'],
        protected_counts=counts,outcomes_read=False,real_video_frames_read=0),indent=2))


if __name__ == '__main__':
    main()
