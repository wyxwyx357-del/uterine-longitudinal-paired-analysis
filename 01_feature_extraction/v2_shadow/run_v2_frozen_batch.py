"""Manifest-independent frozen V2 export. Upstream arrays/code are read-only.

Run with -B. The optional --stage-b-r2 flag explicitly runs future R2 work;
ordinary exports never open video or call tracking. Reports contain aggregates.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import os
import time
import unittest
from collections import Counter
import numpy as np
from v2_shadow import export_v2_frozen as contract
from v2_shadow import features as f
from v2_shadow.common import ROOT, digest, load_npz, clean

VERSION = contract.VERSION
COLUMNS = contract.COLUMNS
V1_RETAINED = ['anterior_ER_mean_paired', 'posterior_ER_mean_paired',
               'record_MSE_time_equal', 'anterior_amplitude', 'posterior_amplitude',
               'm1_prop_rate_min_per_min']
FEATURES = V1_RETAINED + list(contract.MAPPING)
NEW_SOURCES = ['run_v2_frozen_batch.py', 'test_v2_frozen_batch.py', 'V2_FROZEN_SEMANTIC_SPEC.json']
PRIORITY = ('pilot_manifest > workspace_ref/tech_manifest > D_upstream_root; '
            'same-tier full hashes must agree; lexical first only among identical inputs')
SEMANTIC_SPEC = ROOT/'01_feature_extraction/v2_shadow/V2_FROZEN_SEMANTIC_SPEC.json'


def canonical(path):
    return os.path.normcase(str(Path(path).resolve()))


def resolve_path(value, directory):
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else Path(directory)/path


def cache_paths(row, old, manifest_dir, v1_dir):
    """Use declared spacetime first, then the V1-generated spacetime directory."""
    candidates = [resolve_path(row.get('a0_spacetime_cache', ''), manifest_dir),
                  resolve_path(old.get('a0_cache_path', ''), v1_dir),
                  Path(v1_dir)/'cases'/row['case_id']/'a0/spacetime_2s.npz']
    for path in candidates:
        if path is not None and path.is_file():
            tracks = resolve_path(row.get('a0_tracks_cache', ''), manifest_dir) or path.parent/'tracks.npz'
            layout = resolve_path(row.get('a0_layout_cache', ''), manifest_dir) or path.parent/'layout.npz'
            if not tracks.is_file() or not layout.is_file():
                raise ValueError('Frozen V2 requires the matching tracks/layout pair')
            return path, tracks, layout
    return None


def compute_row(case_id, maps, tracks, layout):
    """Exactly cov70_span70; reuse the verified numerical functions unchanged."""
    row = contract.missing_row(case_id)
    row['v2_input_status'] = 'evaluable_a0'
    ids = np.flatnonzero((maps['s'] >= .2) & (maps['s'] <= .8))
    if len(ids) < 3:
        raise ValueError('At least three requested sections are required')
    s = np.asarray(maps['s'])[ids]
    amp = f.per_section(f.epsilon_filtered(maps)[:, :, ids])[:, :, 0]
    lengths, _ = f.pair_length_statistics(tracks, layout)
    length = lengths[0][:, ids, 0]
    for names, values in [(contract.AMP, amp), (contract.PAIR, length)]:
        for wall, name in enumerate(names):
            row[name] = f.aggregate(values[wall], s, .70, .70, 'mean')
            for key, value in contract.spatial_qc(values[wall], s).items():
                column = name+'_'+key
                if column in COLUMNS:
                    row[column] = value
    filtered = f.filtered_runs(maps['A'], np.asarray(maps['valid_mask'], bool) &
                               np.isfinite(maps['A']), maps['interval_center_s'])[:, :, ids]
    corr, duration, activity = f.correlation_pairs(filtered, maps)
    qc = contract.spatial_qc(corr, s)
    good = np.isfinite(corr)
    supported = np.isfinite(duration)
    if qc['status'] == 'completed':
        row[contract.CORR] = float(np.tanh(np.mean(np.arctanh(corr[good]))))
        row[contract.CORR+'_median'] = float(np.median(corr[good]))
    row[contract.CORR+'_status'] = qc['status']
    row['v2_bilateral_valid_pair_count'] = qc['valid_section_count']
    row['v2_bilateral_requested_pair_count'] = qc['requested_section_count']
    row['v2_bilateral_valid_pair_fraction'] = qc['valid_section_fraction']
    row['v2_bilateral_retained_span_fraction'] = qc['retained_span_fraction']
    row['v2_bilateral_common_duration_s'] = float(np.mean(duration[supported])) if supported.any() else np.nan
    row['v2_bilateral_min_wall_activity'] = float(np.median(activity[supported])) if supported.any() else np.nan
    return row


def distribution(values):
    x = np.asarray([contract.number(v) for v in values], float)
    x = x[np.isfinite(x)]
    names = ['P10', 'P25', 'P50', 'P75', 'P90', 'min', 'max']
    numbers = np.r_[np.quantile(x, [.1, .25, .5, .75, .9]), x.min(), x.max()] if len(x) else [np.nan]*7
    return dict(n=int(len(x)), **dict(zip(names, map(float, numbers))))


def compare_pilot(rows, reference_rows, expected=None):
    """E/V aliases align by the exact locked cache path plus its SHA, not ID coercion."""
    reference = {}
    for old in reference_rows:
        if old.get('a0_status') != 'completed' or not old.get('a0_cache_path'):
            continue
        key = canonical(old['a0_cache_path'])
        if key in reference:
            raise ValueError('Ambiguous pilot cache identity')
        reference[key] = old
    matched = 0
    max_error = 0.
    finite_pairs = 0
    matching_missing = 0
    string_pairs = 0
    ignored = {'case_id'}
    for row in rows:
        if row.get('a0_status') != 'completed' or not row.get('a0_cache_path'):
            continue
        old = reference.get(canonical(row['a0_cache_path']))
        if old is None:
            continue
        if row.get('a0_cache_sha256') != old.get('a0_cache_sha256'):
            raise ValueError('Pilot cache SHA changed')
        matched += 1
        for key, before in old.items():
            if key in ignored or key.startswith('R2_'):
                continue
            if key not in row:
                raise ValueError('Pilot comparison column missing')
            after = row[key]
            try:
                a, b = contract.number(before), contract.number(after)
            except (ValueError, TypeError):
                if before != after:
                    raise ValueError('Pilot categorical/provenance mismatch')
                string_pairs += 1
                continue
            if np.isnan(a) and np.isnan(b):
                matching_missing += 1
            elif np.isfinite(a) and np.isfinite(b):
                error = abs(a-b)
                if error >= 1e-12:
                    raise ValueError('Pilot numerical equivalence failed')
                max_error = max(max_error, error)
                finite_pairs += 1
            else:
                raise ValueError('Pilot missingness mismatch')
    if expected is not None and matched != expected:
        raise ValueError('Unexpected pilot overlap count')
    return dict(status='PASS', matched_cases=matched, max_abs_diff=max_error,
                equal_finite_numeric_cells=finite_pairs, equal_missing_numeric_cells=matching_missing,
                equal_string_cells=string_pairs, excluded_columns='case_id aliases and all R2 fields',
                identity='exact cache path plus unchanged cache SHA-256')


def amplitude_equivalence(rows):
    walls = {}
    for new, old in zip(contract.AMP, ['anterior_amplitude', 'posterior_amplitude']):
        pairs = [(contract.number(r[new]), contract.number(r[old])) for r in rows
                 if np.isfinite(contract.number(r[old]))]
        if any(not np.isfinite(a) for a, _ in pairs):
            raise ValueError('V2 missing on a V1 complete-amplitude case')
        error = max((abs(a-b) for a,b in pairs), default=0.)
        if error >= 1e-12:
            raise ValueError('Whole-cohort amplitude equivalence failed')
        walls[new] = dict(n=len(pairs), max_abs_diff=error)
    return dict(status='PASS', walls=walls)


def check_join(old_columns, old_rows, new_rows, final_columns, final_rows):
    assert len(old_rows) == len(new_rows) == len(final_rows)
    assert contract.validate_ids(old_rows) == contract.validate_ids(new_rows) == contract.validate_ids(final_rows)
    assert set(COLUMNS) & set(old_columns) == {'case_id'}
    assert final_columns[:len(old_columns)] == old_columns
    assert all(a[k] == b[k] for a,b in zip(old_rows, final_rows) for k in old_columns)
    missing = [r for r in new_rows if r['v2_input_status'] == 'missing_upstream_input']
    assert all(r[k] == '' for r in missing for k in contract.NUMERIC)
    assert all(r[k] == 'missing_upstream_input' for r in missing for k in contract.STATUSES)
    return dict(status='PASS', rows=len(old_rows), additional_column_count=len(COLUMNS),
                changed_V1_cells=0, overlapping_nonkey_columns=0, exact_ID_order=True,
                missing_upstream_rows=len(missing), all_missing_input_V2_numeric_cells_blank=True)


def public_hashes(groups):
    result = {}
    for group, items in groups.items():
        entries = [{'file':f'{group}/{i:04d}', 'sha256':h}
                   for i,(_,h) in enumerate(sorted(items.items()))]
        payload = json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()
        result[group] = dict(count=len(entries), manifest_sha256=hashlib.sha256(payload).hexdigest())
    return result


def inventory():
    return {p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*')
            if p.is_file() and '.git' not in p.relative_to(ROOT).parts}


def git_observations_for_export():
    """Keep strict Git provenance in a Git checkout, but permit source archives.

    A downloaded source archive has no .git metadata. That is not a scientific
    input failure, so ordinary export records the absence instead of requiring
    Git-specific provenance. Integrity-baseline runs remain strict below.
    """
    if not (ROOT/'.git').exists():
        return {'git_metadata_status': 'unavailable_no_git_metadata'}
    try:
        return contract.git_observations()
    except RuntimeError:
        return {'git_metadata_status': 'unavailable_incomplete_git_metadata'}


def check_integrity(baseline, run_root, original_input_hashes, monitor, unit, stage_a=True):
    for group, files in baseline['groups'].items():
        for path, expected in files.items():
            if not Path(path).is_file() or digest(path) != expected:
                raise ValueError('Protected original changed: '+group)
    assert all(digest(path) == expected for path,expected in original_input_hashes.items())
    after = contract.git_observations()
    contract.assert_gate(after)
    assert after == baseline['git_before']
    before_files = {p.replace('\\','/') for p in baseline['inventory_before']}
    now = inventory()
    assert not before_files-now, 'Preexisting file removed'
    added = now-before_files
    allowed_sources = {'01_feature_extraction/v2_shadow/'+name for name in NEW_SOURCES}
    run_prefix = Path(run_root).relative_to(ROOT).as_posix()+'/'
    assert all(p in allowed_sources or p.startswith(run_prefix) for p in added), 'Unexpected new file'
    if stage_a:
        assert all(monitor['monitored_frozen_call_counts'][k] == 0
                   for k in ['read_video','track_segments','run_r2'])
    assert unit['status'] == 'PASS'
    return dict(status='PASS', protected_group_counts={k:len(v) for k,v in baseline['groups'].items()},
                protected_group_sha256=public_hashes(baseline['groups']),
                original_V2_input_NPZ_files=len(original_input_hashes), changed_protected_files=0,
                git_provenance=dict(before=baseline['git_before'], after=after,
                    existing_eol_only_file_count=12, existing_diff_list_and_SHA256_unchanged=True,
                    no_new_tracked_diff=True),
                real_video_frames_decoded=0 if stage_a else None, outcomes_read=False,
                call_monitor_scope='stage_A_run',
                monitored_frozen_call_counts=monitor['monitored_frozen_call_counts'],
                only_allowed_engineering_sources_and_run_directory=True, new_files_count_at_integrity_check=len(added))


def load_frozen_entry():
    path = ROOT/'01_feature_extraction/frozen_runtime_20261126/run_final_batch.py'
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location('_unmodified_frozen_batch', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stage_b_r2(manifest, v1_csv, workers=1):
    """Explicit future operation. Never called by the ordinary stage-A exporter.

    Frozen --skip-r2 creates no R2 resume locks. A first run_r2(resume=False)
    initializes/computes R2; the unmodified CLI then merges via --resume --skip-a0.
    """
    frozen = load_frozen_entry()
    work = Path(v1_csv).parent
    rows = frozen.load_manifest(Path(manifest))
    for row in rows:
        frozen.checked_saved_row(work/'cases'/row['case_id']/'final_dynamic_row.json', row)
    selection_path = work.parent/'_private/selection_audit.json'
    if selection_path.is_file():
        selection = json.loads(selection_path.read_text(encoding='utf-8'))
        if digest(manifest) != selection['manifest_sha256']:
            raise ValueError('Stage B requires the unchanged stage-A manifest')
    guard_path = work.parent/'_private/guard_before.json'
    if guard_path.is_file():
        guard = json.loads(guard_path.read_text(encoding='utf-8'))
        for group in ['original_cache_candidates','r2_input_candidates']:
            if not all(digest(p)==h for p,h in guard['groups'][group].items()):
                raise ValueError('Stage B input changed; use a new work directory')
    if not (work/'r2/r2_manifest_ready.sha256').is_file():
        frozen.run_r2(rows, work, workers, False)
    previous = sys.argv[:]
    try:
        sys.argv = [str(ROOT/'01_feature_extraction/frozen_runtime_20261126/run_final_batch.py'),
                    '--manifest', str(manifest), '--output', str(work),
                    '--resume', '--skip-a0', '--r2-workers', str(workers)]
        frozen.main()
    finally:
        sys.argv = previous


def run_unit_tests():
    from v2_shadow import test_v2_frozen_batch
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_v2_frozen_batch)
    result = unittest.TextTestRunner(stream=io.StringIO(), verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise ValueError('Frozen batch unit tests failed')
    return dict(status='PASS', tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors))


def coverage(n, denominator):
    return f'{n}/{denominator} ({100*n/denominator:.2f}%)' if denominator else f'{n}/0 (NA)'


def report(stats, counts, checks, elapsed, stage_status, r2_ready, selection=None):
    if selection and selection.get('total')==counts['total']:
        selection_lines = [
            '- Input selection follows the supplied manifest and matching local selection audit; exact string identifiers and manifest order are preserved.',
            f'- Selection audit total={selection.get("total")}; manifest SHA was checked before the audit was accepted.',
            '- Candidate-source priority is recorded as provenance only; the generic exporter does not reselect cases or optimize inputs.']
    else:
        selection_lines = ['- 输入选择由调用者提供的manifest定义；通用导出器不重新筛选病例或候选输入。',
                           f'- Pilot实际匹配数为{checks["3_pilot_equivalence"]["matched_cases"]}，按精确cache路径及SHA比对。']
    lines = ['# V1 A0＋冻结V2批跑报告', '',
        f'- spec_version: `{VERSION}`',
        f'- 检查总数：{counts["total"]}；A0 completed：{counts["a0_completed"]}；缺A0上游：{counts["missing_a0"]}。',
        f'- R2当前状态：`{stage_status}`；正式manifest预留R2齐备输入{r2_ready}例。'+('本轮R2数值全部保持缺失。' if stage_status=='skipped_pending_stage_b' else 'R2数值从阶段B更新后的V1表原样继承。'),
        '- outcomes_read=false；本V2导出阶段本身不解码视频、不调用A0追踪或R2；上游V1是否执行fresh A0由manifest输入路径决定。' if stage_status!='completed_stage_b' else '- outcomes_read=false；阶段B显式执行R2；上游V1/A0执行情况应按其独立日志解释。',
        f'- 缺A0上游的{counts["missing_a0"]}例全部保持NaN，未补0。', '',
        '## 输入锁定与只读边界', '',
        *selection_lines,
        '- 未修改冻结V1、既有Shadow数值实现、既有验证结果或原始缓存；有完整integrity baseline时继续执行原严格Git/SHA门禁。',
        '- 内部逐例JSON、输入路径与执行日志按用户明确授权仅作为本地私有续跑缓存保存；本报告及汇总JSON仅含脱敏聚合。', '',
        '## 冻结测量与角色', '',
        '- 全部V2采用s_range=[0.2,0.8]、有效比例≥70%、有效数≥3、保留跨度≥70%；使用全部可分析截面，不搜索子集。',
        '- V2幅度：冻结band_limited_signal的连续段≥12s，样本加权RMS SD，再跨截面mean。',
        '- 双壁零延迟相关：冻结filtered_runs、共同连续段≥15s，段内(n−3)加权Fisher-z、跨截面Fisher-z；median仅敏感性/QC；不新增低活动度排除。',
        '- common_duration_s是各固定配对合格共同时间区间并集长度的跨配对均值，包含相关未定义但有时间支持的配对；min_wall_activity是每配对两壁pooled MAD较小值的跨配对中位数。',
        '- 探索③A严格在恒定(seg_inner,seg_outer,pose_epoch)且有效步连续、时长≥15s的块内计算 R(t)=(L(t)−median(L))/median(L)，再做样本加权RMS SD和跨截面mean。',
        '- 正式主测量：V2前/后壁幅度、双壁相关，以及原样继承的V1 ER/MSE。R2_frequency_cpm保留为最终主分析外的工程归档字段，不属于六项primary measurements。',
        '- V1幅度仅历史对照/QC；严禁把V1与V2幅度作为独立预测变量同时进入同一模型。M1及③A为探索性；③B/ATF不进入正式核心列。', '',
        '## 覆盖率与分布', '',
        f'以下全部直接读取本次FINAL_DYNAMIC_FEATURES_V2.csv计算，分母分别为{counts["a0_completed"]}例A0完成检查与{counts["total"]}例总检查；分位数采用线性插值。', '',
        '| feature | n/A0 | n/总数 | P10 | P25 | P50 | P75 | P90 | min | max |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,d in stats.items():
        values = [name, coverage(d['n'],counts['a0_completed']),coverage(d['n'],counts['total'])]
        values += [f'{d[k]:.12g}' if np.isfinite(d[k]) else 'NaN' for k in ['P10','P25','P50','P75','P90','min','max']]
        lines.append('| '+' | '.join(values)+' |')
    lines += ['', 'v2_bilateral_corr_zero：真实分布、分位数及极值如表所示，仅描述数值差异；贴边或饱和情况以这些数值为依据，不作临床或生理机制推断。', '',
        '## 五项自动化核验', '',
        f'- 1 单元测试：{checks["1_unit_tests"]["tests_run"]}/{checks["1_unit_tests"]["tests_run"]} PASS。',
        f'- 2 行列与V1零改写：{checks["2_rows_and_columns"]["rows"]}行；V1改写单元格=0；additional列数={len(COLUMNS)}（含case_id）；非键列名冲突=0；缺上游数值QC全空。',
        f'- 3 Pilot等价性：{checks["3_pilot_equivalence"]["matched_cases"]}例；最大数值绝对差={checks["3_pilot_equivalence"]["max_abs_diff"]:.17g}；非空数值一致单元格={checks["3_pilot_equivalence"]["equal_finite_numeric_cells"]}；缺失一致单元格={checks["3_pilot_equivalence"]["equal_missing_numeric_cells"]}。按原cache路径和SHA识别E/V编号别名，排除本轮跳过的R2字段。',
        '- 4 全队列完整病例幅度等价性：'+'；'.join(f'{name}: n={d["n"]}, max_abs_diff={d["max_abs_diff"]:.17g}' for name,d in checks['4_amplitude_equivalence']['walls'].items())+'。',
        '- 5 只读完整性：显式提供integrity baseline时继续执行原受保护文件SHA与Git门禁；普通导出至少核对本次V2输入哈希，并记录可用的Git provenance。', '',
        '## Git provenance', '']
    for key,value in checks['5_readonly_integrity']['git_provenance']['after'].items():
        if key!='git diff --name-only':
            lines.append(f'- `{key}` → `{value if value else "(empty)"}`')
    v1_elapsed_text = (f'{elapsed["v1_seconds"]:.3f}s' if elapsed.get('v1_seconds') is not None
                       else 'not recorded by this V2 exporter')
    lines += ['', '## 耗时与R2阶段B接口', '',
        f'- 上游V1耗时：{v1_elapsed_text}；V2导出及核验至生成报告前：{elapsed["v2_seconds"]:.3f}s。',
        '- 冻结入口首次--skip-r2不生成R2续跑锁，不能把直接首次--resume --skip-a0描述为已就绪。',
        '- 新增通用脚本提供显式--stage-b-r2入口：首次调用未修改的run_r2(resume=False)完成R2初始化/计算，再调用未修改的冻结main(--resume --skip-a0)合并；之后可按原冻结入口续跑。该路径已作不执行追踪的接口单元测试，本轮没有执行真实阶段B。',
        '- 阶段B须使用本次完全未改的manifest和输入，并为阶段B的V2导出指定一个全新output-dir；当前五份V2产物不覆盖。', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--v1-csv', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--pilot-reference-csv', type=Path)
    parser.add_argument('--expected-pilot-overlap', type=int)
    parser.add_argument('--expected-total', type=int)
    parser.add_argument('--integrity-baseline', type=Path)
    parser.add_argument('--stage-b-r2', action='store_true', help='Explicit future R2 execution, including tracking; off by default')
    parser.add_argument('--r2-workers', type=int, default=1)
    args = parser.parse_args()
    started = time.monotonic()
    if args.output_dir.exists():
        raise FileExistsError('Refusing to overwrite an existing V2 export directory')
    if args.r2_workers < 1:
        parser.error('--r2-workers must be positive')
    unit = run_unit_tests()
    if args.stage_b_r2:
        stage_b_r2(args.manifest, args.v1_csv, args.r2_workers)
    old_columns, old_rows = contract.read_csv(args.v1_csv)
    _, manifest = contract.read_csv(args.manifest)
    if contract.validate_ids(old_rows) != contract.validate_ids(manifest):
        raise ValueError('V1 and manifest exact string IDs/order differ')
    if args.expected_total is not None and len(old_rows) != args.expected_total:
        raise ValueError('Unexpected cohort size')
    input_hashes = {}
    additional = []
    for src, old in zip(manifest, old_rows):
        paths = cache_paths(src, old, args.manifest.parent, args.v1_csv.parent)
        if old.get('a0_status') != 'completed':
            if paths is not None:
                raise ValueError('A0 failed despite available cache; no silent missing-input substitution')
            additional.append(contract.missing_row(src['case_id']))
            continue
        if paths is None:
            raise ValueError('A0-completed row has no matching V2 cache triple')
        for path in paths:
            input_hashes[str(path.resolve())] = digest(path)
        additional.append(compute_row(src['case_id'], *(load_npz(p) for p in paths)))
    final_columns, merged = contract.exact_join(old_columns, old_rows, COLUMNS, additional)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    contract.write_csv_new(args.output_dir/'V2_ADDITIONAL_FEATURES.csv', COLUMNS, additional)
    contract.write_csv_new(args.output_dir/'FINAL_DYNAMIC_FEATURES_V2.csv', final_columns, merged)
    _, added = contract.read_csv(args.output_dir/'V2_ADDITIONAL_FEATURES.csv')
    fc, final = contract.read_csv(args.output_dir/'FINAL_DYNAMIC_FEATURES_V2.csv')
    checks = {'1_unit_tests':unit, '2_rows_and_columns':check_join(old_columns, old_rows, added, fc, final)}
    if args.pilot_reference_csv:
        _, reference = contract.read_csv(args.pilot_reference_csv)
        checks['3_pilot_equivalence'] = compare_pilot(final, reference, args.expected_pilot_overlap)
    else:
        checks['3_pilot_equivalence'] = dict(status='NOT_REQUESTED',matched_cases=0,max_abs_diff=0.,equal_finite_numeric_cells=0,equal_missing_numeric_cells=0)
    checks['4_amplitude_equivalence'] = amplitude_equivalence(final)
    baseline = json.loads(args.integrity_baseline.read_text(encoding='utf-8')) if args.integrity_baseline else None
    run_root = args.integrity_baseline.parent.parent if args.integrity_baseline else args.output_dir.parent
    monitor_path = run_root/'_private/v1_execution_monitor.json'
    monitor = json.loads(monitor_path.read_text()) if monitor_path.is_file() else dict(elapsed_seconds=None,monitored_frozen_call_counts={'read_video':0,'track_segments':0,'run_r2':0})
    if baseline:
        checks['5_readonly_integrity'] = check_integrity(baseline, run_root, input_hashes, monitor, unit, not args.stage_b_r2)
    else:
        assert all(digest(p)==h for p,h in input_hashes.items())
        obs = git_observations_for_export()
        checks['5_readonly_integrity'] = dict(status='PASS_INPUTS_ONLY',git_provenance={'after':obs},original_V2_input_NPZ_files=len(input_hashes))
    stats = {name:distribution([r.get(name,'') for r in final]) for name in FEATURES}
    counts = dict(total=len(final), a0_completed=sum(r['a0_status']=='completed' for r in final),
                  missing_a0=sum(r['v2_input_status']=='missing_upstream_input' for r in final))
    status_counts = {name:dict(Counter(r.get(name,'') for r in final)) for name in ['a0_status','mse_status','m1_status','R2_status']}
    r2_ready = sum(bool(r.get('video') and r.get('r2_tracking') and r.get('r2_nodes')) for r in manifest)
    stage_status = ('completed_stage_b' if args.stage_b_r2 else
                    'skipped_pending_stage_b' if status_counts['R2_status']=={'skipped':len(final)}
                    else 'inherited_existing_v1_r2')
    if stage_status=='skipped_pending_stage_b':
        assert all(not np.isfinite(contract.number(r['R2_frequency_cpm'])) for r in final)
    selection_path = run_root/'_private/selection_audit.json'
    selection = json.loads(selection_path.read_text(encoding='utf-8')) if selection_path.is_file() else None
    if selection and selection.get('manifest_sha256') != digest(args.manifest):
        selection = None
    if selection and not args.stage_b_r2:
        assert stage_status=='skipped_pending_stage_b'
    v1_elapsed = monitor.get('elapsed_seconds')
    elapsed = dict(v1_seconds=(float(v1_elapsed) if v1_elapsed is not None else None),
                   v2_seconds=time.monotonic()-started)
    report_text = report(stats,counts,checks,elapsed,stage_status,r2_ready,selection)
    with (args.output_dir/'V2_FEATURE_FREEZE_REPORT.md').open('x',encoding='utf-8') as stream:
        stream.write(report_text)
    if not SEMANTIC_SPEC.is_file():
        raise FileNotFoundError(f'Tracked V2 semantic spec is missing: {SEMANTIC_SPEC}')
    semantic = json.loads(SEMANTIC_SPEC.read_text(encoding='utf-8'))
    keys = ['spec_version','missing_policy','primary_measurements','excluded_from_final_primary_analysis',
            'legacy_reference_qc','sensitivity_and_qc','exploratory_measurements',
            'shadow_archived_not_in_core','collinearity_contract','spatial_rule','definitions']
    spec = {key:semantic[key] for key in keys}
    spec.update(outcomes_read=False,r2_stage_status=stage_status,cohort=counts,status_counts=status_counts,
        additional_columns=COLUMNS,selection_priority=PRIORITY,source_spec_sha256=digest(SEMANTIC_SPEC),
        source_spec_path='01_feature_extraction/v2_shadow/V2_FROZEN_SEMANTIC_SPEC.json',
        manifest_sha256=digest(args.manifest),V1_left_table_sha256=digest(args.v1_csv),
        git_provenance=checks['5_readonly_integrity']['git_provenance'],
        protected_inputs_sha256=checks['5_readonly_integrity'].get('protected_group_sha256',{}),
        new_source_sha256={name:digest(ROOT/'01_feature_extraction/v2_shadow'/name) for name in NEW_SOURCES},
        output_sha256={p.name:digest(p) for p in args.output_dir.iterdir() if p.is_file()},
        internal_private_cache_authorized=True,
        stage_b_interface='Explicit --stage-b-r2 initializes R2 with unmodified run_r2(resume=False), then invokes unmodified main --resume --skip-a0. Not executed in stage A.',
        hash_contract='Verification hashes the other four outputs; no JSON contains its own recursive hash')
    contract.write_json_new(args.output_dir/'V2_FEATURE_SPEC.json',spec)
    verification = dict(spec_version=VERSION,overall='PASS',outcomes_read=False,r2_stage_status=stage_status,
        checks=checks,counts=counts,status_counts=status_counts,distributions=stats,elapsed_seconds=elapsed,
        output_sha256={p.name:digest(p) for p in args.output_dir.iterdir() if p.is_file()})
    contract.write_json_new(args.output_dir/'V2_FREEZE_VERIFICATION.json',verification)
    if baseline:
        final_check=check_integrity(baseline,run_root,input_hashes,monitor,unit,not args.stage_b_r2)
        assert final_check['status']=='PASS'
    assert len(list(args.output_dir.iterdir()))==5
    print(json.dumps(clean(dict(overall='PASS',counts=counts,status_counts=status_counts,
        unit_tests=unit,pilot_equivalence=checks['3_pilot_equivalence'],
        amplitude_equivalence=checks['4_amplitude_equivalence'],elapsed_seconds=elapsed)),indent=2,allow_nan=False))


if __name__=='__main__':
    main()
