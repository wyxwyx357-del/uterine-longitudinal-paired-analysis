"""Aggregate all prespecified cells; no optimization or adoption decisions."""
import sys,json,subprocess
from pathlib import Path
from collections import defaultdict,Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from v2_shadow.common import ROOT,save,digest,compare,rho,distribution,clean
from v2_shadow.protocol import SEEDS,COVERAGES,SPANS,NEGATIVES
OUT=ROOT/'01_feature_extraction/outputs/v2_shadow_20261130'

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def number(x):return float(x) if x is not None else np.nan
def matrix(rows,keys):return np.asarray([[number(r.get(k)) for k in keys] for r in rows],float)
def meanwall(values,label):
    a=number(values.get(f'ATF_{label}_ant'));b=number(values.get(f'ATF_{label}_post'))
    return (a+b)/2 if np.isfinite([a,b]).all() else np.nan
def avg(values):
    a=np.asarray(values,float);return float(np.mean(a[np.isfinite(a)])) if np.isfinite(a).any() else np.nan
def table(name,rows):
    frame=pd.DataFrame(rows);frame.to_csv(OUT/name,index=False,encoding='utf-8-sig');return frame

def real_tables(records):
    valid=[r for r in records if r['status']=='evaluable'];assert len(valid)==26
    keys=sorted(valid[0]['values']);ordinal={r['ordinal']:i for i,r in enumerate(valid)}
    baseline=matrix([r['values'] for r in valid],keys)
    coverage=[]
    for k,key in enumerate(keys):
        d=distribution(baseline[:,k]);coverage.append(dict(feature=key,denominator=26,available_n=d['n'],coverage_fraction=d['n']/26,**{x:v for x,v in d.items() if x!='n'}))
    table('feature_coverage_and_distributions.csv',coverage)
    # Private local rows contain only internal ordinals, never source identifiers.
    rows=[dict(observation_ordinal=r['ordinal'],status=r['status'],**r['values']) for r in records]
    table('shadow_features_local.csv',rows)
    grouped=defaultdict(list)
    for r in valid:
        for p in r['perturbations']:grouped[p['kind'],p['seed']].append((r['ordinal'],p['values']))
    raw=[]
    for (kind,seed),items in sorted(grouped.items()):
        indices=[ordinal[i] for i,v in items];x=baseline[indices];y=matrix([v for i,v in items],keys)
        for k,key in enumerate(keys):
            result=compare(x[:,k],y[:,k])
            raw.append(dict(kind=kind,seed=seed,feature=key,denominator=26,evaluated_subset_n=len(items),
                            available_fraction_of_26=result['perturbed_available']/26,
                            available_fraction_of_evaluated_subset=result['perturbed_available']/len(items),**result))
    byseed=table('perturbation_by_seed.csv',raw);summary=[]
    metrics=['paired_n','baseline_available','perturbed_available','ICC_A1','Spearman','median_absolute_error','median_relative_error','relative_error_n','median_signed_change']
    for (kind,key),g in byseed.groupby(['kind','feature'],sort=True):
        row=dict(kind=kind,feature=key,denominator=int(g.denominator.iloc[0]),requested_seed_count=10,
                 evaluated_subset_n=int(g.evaluated_subset_n.iloc[0]),
                 unique_seed_realizations=int(len(g)),deterministic=len(g)==1)
        for col in ['available_fraction_of_26','available_fraction_of_evaluated_subset']:
            row[col+'_median']=float(g[col].median());row[col+'_min']=float(g[col].min());row[col+'_max']=float(g[col].max())
        for m in metrics:
            a=pd.to_numeric(g[m],errors='coerce').dropna()
            row[m+'_median']=float(a.median()) if len(a) else np.nan
            row[m+'_min']=float(a.min()) if len(a) else np.nan
            row[m+'_max']=float(a.max()) if len(a) else np.nan
        summary.append(row)
    table('perturbation_seed_summary.csv',summary)
    support={k:distribution([r['support'][k] for r in valid]) for k in ['bilateral_common_duration_s','bilateral_common_supported_pair_count','bilateral_valid_pair_count','bilateral_valid_pair_fraction','bilateral_retained_span_fraction','bilateral_min_wall_activity']}
    consistency=[]
    for wall in ['ant','post']:
        a=baseline[:,keys.index(f'V1_amplitude_{wall}')];b=baseline[:,keys.index(f'interval_SD_mean_{wall}_cov100_span0')]
        d=compare(a,b);v=np.isfinite(a)&np.isfinite(b)
        d['maximum_absolute_difference']=float(np.max(abs(a[v]-b[v]))) if v.any() else np.nan
        consistency.append(dict(wall=wall,**d))
    table('V1_SD_pooling_consistency.csv',consistency)
    return valid,keys,baseline,coverage,summary,support,consistency

def synthetic_tables(synthetic,keys):
    groups=defaultdict(list)
    for r in synthetic:
        s=r['spec'];groups[tuple(s[k] for k in ['kind','duration','frequency','amplitude','direction','coupling'])].append(r)
    rows=[]
    for group,items in groups.items():
        meta=dict(zip(['kind','duration_s','frequency_cpm','strain_amplitude','direction','coupling'],group))
        for key in keys:
            x=[number(r['reference'].get(key)) for r in items];y=[number(r['values'].get(key)) for r in items]
            pair=compare(x,y);x=np.asarray(x);y=np.asarray(y);good=np.isfinite(x)&np.isfinite(y)
            gain=float(x[good]@y[good]/(x[good]@x[good])) if good.any() and x[good]@x[good]>0 else np.nan
            rows.append(dict(**meta,feature=key,denominator=len(items),measured_median=distribution(y)['median'],reference_median=distribution(x)['median'],gain_measured_vs_exact_reference=gain,**pair))
    table('synthetic_feature_accuracy.csv',rows)
    sync=[r for r in synthetic if r['spec']['kind']=='non_propagating_sync'];response=[]
    for duration in (60,80,120):
        for frequency in (.8,1.5,3.):
            items=[r for r in sync if r['spec']['duration']==duration and r['spec']['frequency']==frequency]
            for key in keys:
                if not key.startswith(('interval_','pairlength_')):continue
                amplitude=np.array([r['spec']['amplitude'] for r in items]);y=np.array([number(r['values'].get(key)) for r in items]);x=np.array([number(r['reference'].get(key)) for r in items]);v=np.isfinite(x)&np.isfinite(y)
                response.append(dict(duration_s=duration,frequency_cpm=frequency,feature=key,denominator=len(items),available_n=int(np.isfinite(y).sum()),
                                     amplitude_monotonicity_Spearman=rho(amplitude,y),
                                     gain_measured_vs_exact_reference=float(x[v]@y[v]/(x[v]@x[v])) if v.any() and x[v]@x[v]>0 else np.nan,
                                     median_response_per_input_strain=float(np.median(y[np.isfinite(y)]/amplitude[np.isfinite(y)])) if np.isfinite(y).any() else np.nan,
                                     median_absolute_bias=compare(x,y)['median_absolute_error']))
    table('frequency_response_and_amplitude_monotonicity.csv',response)
    coupling=[]
    for direction in ('C2F','F2C'):
        for status in ('in_phase','anti_phase','independent'):
            items=[r for r in synthetic if r['spec']['kind']=='travelling_wave' and r['spec']['direction']==direction and r['spec']['coupling']==status]
            key='bilateral_corr_zero_fisher_cov100_span0'
            coupling.append(dict(direction=direction,coupling=status,denominator=len(items),
                                 measured=distribution([number(r['values'][key]) for r in items]),
                                 exact_reference=distribution([number(r['reference'][key]) for r in items])))
    save(OUT/'travelling_wave_correlation_separation.json',coupling)
    negatives=[]
    for kind in NEGATIVES:
        items=[r for r in synthetic if r['spec']['kind']==kind];key='bilateral_corr_zero_fisher_cov100_span0'
        negatives.append(dict(condition=kind,denominator=len(items),
                              correlation=distribution([number(r['values'][key]) for r in items]),
                              min_wall_activity=distribution([number(r['support']['bilateral_min_wall_activity']) for r in items])))
    save(OUT/'negative_control_bilateral_correlation.json',negatives)
    return response,coupling,negatives

def threshold_tables(thresholds,synthetic,real):
    rows=[];known=[r for r in synthetic if r['spec']['amplitude']>0]
    duration=[number(r['effective_observation_seconds']) for r in real];amplitude=[number(r['mean_v1_amplitude']) for r in real]
    for detail in thresholds['details']:
        label=detail['source']+'__'+detail['rule'].replace('.','p')
        row=dict(detail)
        for kind in NEGATIVES:
            values=[meanwall(r['values'],label) for r in synthetic if r['spec']['kind']==kind]
            row[kind+'_FPR']=avg(values);row[kind+'_n']=int(np.isfinite(values).sum())
        observed=np.array([meanwall(r['values'],label) for r in known]);reference=np.array([meanwall(r['reference'],label) for r in known]);good=np.isfinite(observed)&np.isfinite(reference)
        row['known_strain_ATF_signed_bias']=float(np.mean(observed[good]-reference[good])) if good.any() else np.nan
        row['known_strain_ATF_median_absolute_error']=float(np.median(abs(observed[good]-reference[good]))) if good.any() else np.nan
        row['known_strain_n']=int(good.sum())
        for suffix in ['ant','post','overlap','jaccard']:
            d=distribution([number(r['values'][f'ATF_{label}_{suffix}']) for r in real])
            for stat,value in d.items():row['real_'+suffix+'_'+stat]=value
        y=[meanwall(r['values'],label) for r in real]
        row['Spearman_ATF_vs_effective_observation_seconds']=rho(y,duration)
        row['Spearman_ATF_vs_mean_v1_amplitude']=rho(y,amplitude)
        row['duration_correlation_n']=int((np.isfinite(y)&np.isfinite(duration)).sum())
        row['amplitude_correlation_n']=int((np.isfinite(y)&np.isfinite(amplitude)).sum())
        rows.append(row)
    table('fixed_threshold_full_comparison.csv',rows)
    return rows

def null_jitter_tables(synthetic,thresholds,real):
    baseline={tuple(r['spec'][k] for k in ['texture','duration','kind']):r for r in synthetic if r['spec']['kind'] in NEGATIVES}
    groups=defaultdict(list);M1_failures=Counter();M1_failure_groups=Counter()
    for path in sorted((OUT/'null_jitter_metrics').glob('*.json')):
        r=read(path);key=tuple(r['spec'][k] for k in ['texture','duration','kind']);ref=baseline[key]
        for pert in r['perturbations']:
            diag=pert.get('v1_diagnostics',{})
            if diag.get('M1_status')=='failed_frozen_smoothing_boundary':
                M1_failures[diag['M1_failure_reason']]+=1
                M1_failure_groups[(r['spec']['kind'],pert['jitter_px'])]+=1
            for label in thresholds['thresholds']:
                value=meanwall(pert['values'],label);base=meanwall(ref['values'],label)
                groups[label,pert['jitter_px'],pert['seed'],r['spec']['kind']].append((value,value-base))
    byseed=[]
    for (label,level,seed,kind),values in groups.items():
        byseed.append(dict(threshold=label,jitter_px=level,seed=seed,condition=kind,FPR=avg([a for a,b in values]),FPR_increment=avg([b for a,b in values])))
    frame=table('negative_jitter_FPR_by_seed.csv',byseed);rows=[]
    for (label,level,kind),g in frame.groupby(['threshold','jitter_px','condition']):
        rows.append(dict(threshold=label,jitter_px=level,condition=kind,seed_count=len(g),
                         FPR_median=g.FPR.median(),FPR_min=g.FPR.min(),FPR_max=g.FPR.max(),
                         FPR_increment_median=g.FPR_increment.median(),FPR_increment_min=g.FPR_increment.min(),FPR_increment_max=g.FPR_increment.max()))
    table('negative_jitter_FPR_seed_summary.csv',rows)
    overall=[]
    for (label,level),g in frame.groupby(['threshold','jitter_px']):
        per_seed=g.groupby('seed')[['FPR','FPR_increment']].mean()
        delta=[];overlap=[]
        for seed in SEEDS:
            changes=[];joint=[]
            for r in real:
                p=next(p for p in r['perturbations'] if p['kind']==f'jitter_{level:g}px' and p['seed']==seed)
                changes.append(meanwall(p['values'],label)-meanwall(r['values'],label))
                joint.append(number(p['values'][f'ATF_{label}_overlap'])-number(r['values'][f'ATF_{label}_overlap']))
            delta.append(avg(changes));overlap.append(avg(joint))
        item=dict(threshold=label,jitter_px=level,seed_count=10)
        for name,values in [('negative_FPR',per_seed.FPR),('negative_FPR_increment',per_seed.FPR_increment),('real_ATF_increment',delta),('real_overlap_increment',overlap)]:
            d=distribution(values)
            for stat in ['median','min','max']:item[name+'_'+stat]=d[stat]
        overall.append(item)
    table('jitter_ATF_and_negative_FPR_overall.csv',overall)
    save(OUT/'frozen_M1_stress_runtime_failures.json',dict(negative_jitter_realizations=900,
         failed_realizations=sum(M1_failures.values()),failure_reason_counts=dict(M1_failures),
         grouped=[dict(condition=kind,jitter_px=level,failed_realizations=count) for (kind,level),count in sorted(M1_failure_groups.items())],
         real_26_runtime_failures=0,unperturbed_synthetic_runtime_failures=0,
         handling='Only failed frozen M1 outputs are NaN; all other measurements retained. No V1 code or smoothing parameter changed.'))
    return rows,overall

def integrity():
    b=read(OUT/'integrity_before_local.json')
    def git(*args):return subprocess.check_output(['git','-c','safe.directory=*',*args],cwd=ROOT,stderr=subprocess.PIPE).decode().strip()
    assert git('rev-parse','main')==b['main']
    assert git('rev-parse','HEAD')==b['HEAD']
    assert git('branch','--show-current')=='v2-shadow-features-20261130'
    assert all(digest(ROOT/path)==sha for path,sha in b['source_sha256'].items()),'Tracked V1 source changed'
    assert all(digest(path)==sha for path,sha in b['input_npz_sha256'].items()),'Original NPZ changed'
    assert all(digest(path)==sha for path,sha in b['technical_input_sha256'].items()),'Formal table or manifest changed'
    work=Path(b['work']);now={str(p.relative_to(work)):[p.stat().st_size,p.stat().st_mtime_ns] for p in work.rglob('*') if p.is_file()}
    assert now==b['work_stats'],'Existing V1 work directory changed'
    assert not git('diff','--cached','--name-only')
    env=subprocess.run([sys.executable,'-B',str(ROOT/'01_feature_extraction/frozen_runtime_20261126/verify_environment.py')],capture_output=True,text=True,encoding='utf-8')
    assert env.returncode==0,'Frozen environment verification failed'
    save(OUT/'verify_environment_final.json',json.loads(env.stdout))
    return dict(main_unchanged=True,all_tracked_V1_source_bytes_unchanged=True,frozen_runtime_unchanged=True,
                original_NPZ_SHA256_unchanged=len(b['input_npz_sha256']),existing_V1_work_files_unchanged=len(now),
                verify_environment_exit_code=0,staged_files=0,commit_performed=False,push_performed=False,
                real_video_frames_read=0,outcomes_read=False)

def compact_table(columns,rows):return dict(columns=columns,rows=rows)

def summary_json(value,level=0):
    """Keep each numeric table row on one line without rounding any values."""
    pad='  '*level
    if isinstance(value,dict):
        return '{\n'+',\n'.join('  '*(level+1)+json.dumps(k,ensure_ascii=False)+': '+summary_json(v,level+1) for k,v in value.items())+'\n'+pad+'}'
    if isinstance(value,list) and value and any(isinstance(v,(dict,list)) for v in value):
        return '[\n'+',\n'.join('  '*(level+1)+summary_json(v,level+1) for v in value)+'\n'+pad+']'
    return json.dumps(value,ensure_ascii=False,allow_nan=False)

def make_summary(real,coverage,perturb,response,coupling,negatives,threshold_rows,support,consistency,null_overall,verified):
    cover={r['feature']:r for r in coverage};coverage_rows=[]
    for c in (100,80,70,60):
        for span in (0,70):
            suffix=f'cov{c}_span{span}'
            names=[f'interval_SD_mean_{w}_{suffix}' for w in ['ant','post']]+[f'bilateral_corr_zero_fisher_{suffix}']+[f'pairlength_{v}_SD_mean_{w}_{suffix}' for v in ['3A','3B'] for w in ['ant','post']]
            coverage_rows.append([c,span,*[cover[n]['available_n'] for n in names]])
    columns=['source','rule','threshold_s_inverse','static_FPR','brightness_global_FPR','brightness_focal_FPR','rigid_perfect_FPR','rigid_0p25px_FPR','known_ATF_signed_bias','known_ATF_median_absolute_error',
             'real_ant_P10','real_ant_median','real_ant_P90','real_post_P10','real_post_median','real_post_P90','real_overlap_P10','real_overlap_median','real_overlap_P90','rho_ATF_duration','rho_ATF_V1_amplitude']
    threshold_matrix=[]
    for r in threshold_rows:
        threshold_matrix.append([r['source'],r['rule'],r['threshold_s_inverse'],*[r[k+'_FPR'] for k in NEGATIVES],r['known_strain_ATF_signed_bias'],r['known_strain_ATF_median_absolute_error'],
                                 *[r[f'real_{wall}_{stat}'] for wall in ['ant','post','overlap'] for stat in ['p10','median','p90']],r['Spearman_ATF_vs_effective_observation_seconds'],r['Spearman_ATF_vs_mean_v1_amplitude']])
    anchors=['interval_SD_mean_ant_cov100_span0','bilateral_corr_zero_fisher_cov100_span0','pairlength_3A_SD_mean_ant_cov100_span0','pairlength_3B_SD_mean_ant_cov100_span0','V1_amplitude_ant','V1_ER_ant','V1_MSE','V1_M1_rate']
    kinds=['trim_both_10pct','start_plus_5s','end_minus_5s','truncate_30s_aux','jitter_0.1px','jitter_0.25px','jitter_0.5px']
    lookup={(r['kind'],r['feature']):r for r in perturb}
    perturb_rows=[]
    for kind in kinds:
        for feature in anchors:
            r=lookup[kind,feature]
            perturb_rows.append([kind,feature,r['unique_seed_realizations'],r['paired_n_median'],r['ICC_A1_median'],r['ICC_A1_min'],r['ICC_A1_max'],r['Spearman_median'],r['relative_error_n_median'],r['median_relative_error_median'],r['median_relative_error_min'],r['median_relative_error_max']])
    response_lookup={(r['duration_s'],r['frequency_cpm'],r['feature']):r for r in response};response_rows=[]
    for duration in (60,80,120):
        for frequency in (.8,1.5,3.):
            cells=[response_lookup[duration,frequency,k] for k in [anchors[0],anchors[2],anchors[3]]]
            response_rows.append([duration,frequency,*[r['amplitude_monotonicity_Spearman'] for r in cells],*[r['gain_measured_vs_exact_reference'] for r in cells],*[r['median_response_per_input_strain'] for r in cells],*[r['available_n'] for r in cells]])
    summary=dict(version='V2_SHADOW_3_PLUS_1_MEASUREMENT_VALIDATION',outcomes_read=False,status='completed_shadow_comparison_only',
        measurement_names=dict(interval='robust_interval_strain_amplitude',bilateral_corr_zero='bilateral_zero_lag_radial_activity_correlation',
                               pairlength='relative_radial_pair_length_variation',ATF='fixed_noise_active_time_fraction'),
        execution=dict(branch='v2-shadow-features-20261130',base_commit='95fa3b233329b4b258e3fc84db2b0bc8b213c13f',main_commit='d2406aaa602755bd291bce33eefa31fb83b3eaf4',
                       unit_tests=read(OUT/'unit_tests.json'),evaluable_A0_denominator=26,input_inventory_denominator=40,missing_upstream_input=14,
                       original_tracks_layout_pairs=26,synthetic_calibration_datasets=6,synthetic_validation_datasets=120,
                       synthetic_duration_s=[60,80,120],synthetic_native_dt_s=.2,calibration_texture_count=1,independent_validation_texture_count=2,
                       real_perturbation_seeds=list(SEEDS),spatial_stress_complete_cases=sum(r['stress_complete'] for r in real),
                       negative_jitter_realizations=900,ICC_definition='ICC(A,1)',real_tracking_rerun=False,
                       all_26_V1_baselines_reproduced=all(r['baseline_V1_reproduced'] for r in real)),
        integrity=verified,
        support_diagnostic_verification=read(OUT/'support_refresh_complete.json'),
        frozen_M1_stress_runtime_failures=read(OUT/'frozen_M1_stress_runtime_failures.json'),
        coverage_SD_mean_anchor=compact_table(['coverage_percent','required_span_percent','interval_ant_n','interval_post_n','bilateral_corr_n','3A_ant_n','3A_post_n','3B_ant_n','3B_post_n'],coverage_rows),
        V1_SD_pooling_consistency=consistency,
        bilateral_support=support,
        negative_bilateral_correlation=negatives,
        travelling_coupling_separation=coupling,
        frequency_response_SD_mean_anterior_anchor=compact_table(['duration_s','frequency_cpm','interval_monotonicity_rho','3A_monotonicity_rho','3B_monotonicity_rho','interval_gain_vs_exact','3A_gain_vs_exact','3B_gain_vs_exact','interval_response_per_input_strain','3A_response_per_input_strain','3B_response_per_input_strain','interval_n','3A_n','3B_n'],response_rows),
        fixed_threshold_comparison=compact_table(columns,threshold_matrix),
        ATF_correlation_denominators=dict(effective_observation_seconds=26,mean_V1_amplitude=21),
        jitter_ATF_and_negative_FPR=compact_table(['threshold','jitter_px','negative_FPR_median','negative_FPR_min','negative_FPR_max','negative_FPR_increment_median','negative_FPR_increment_min','negative_FPR_increment_max','real_ATF_increment_median','real_ATF_increment_min','real_ATF_increment_max','real_overlap_increment_median'],
            [[r[k] for k in ['threshold','jitter_px','negative_FPR_median','negative_FPR_min','negative_FPR_max','negative_FPR_increment_median','negative_FPR_increment_min','negative_FPR_increment_max','real_ATF_increment_median','real_ATF_increment_min','real_ATF_increment_max','real_overlap_increment_median']] for r in null_overall]),
        perturbation_SD_mean_anterior_and_V1_anchors=compact_table(['perturbation','feature','unique_realizations','paired_n_median','ICC_A1_median','ICC_A1_min','ICC_A1_max','Spearman_median','relative_error_n_median','relative_error_median','relative_error_min','relative_error_max'],perturb_rows),
        complete_ablation_tables=['feature_coverage_and_distributions.csv','synthetic_feature_accuracy.csv','frequency_response_and_amplitude_monotonicity.csv','perturbation_by_seed.csv','perturbation_seed_summary.csv','fixed_threshold_full_comparison.csv','negative_jitter_FPR_by_seed.csv','negative_jitter_FPR_seed_summary.csv','jitter_ATF_and_negative_FPR_overall.csv','V1_SD_pooling_consistency.csv'],
        interpretation_limits=['No threshold, coverage requirement or feature automatically selected or frozen.',
                               'All available sections participate after each gate; retained span uses all of them.',
                               '26 is the real feature denominator; 14 upstream-missing records remain NaN.',
                               'The named independent nonoverlapping windows do not establish statistical independence.',
                               'Perturbation robustness is not test-retest reliability.',
                               'Real ATF changes have unknown biological truth; FPR increments are measured only on synthetic negatives.',
                               'Synthetic image warps are software validation, not acoustic resimulation or independent clinical validation.',
                               'Noise thresholds are calibrated on measured frozen-CUDA tracks only; truth tracks provide reference/error only.',
                               'Rigid pose translation residual preserves exact pair lengths; perfect/residual banks are nevertheless reported separately.',
                               '30 s truncation is an auxiliary stress test, not an adoption gate.',
                               'Deterministic temporal and end-dropout tests have one unique realization; their ten-seed median/min/max are identical.'])
    return summary

def report(summary):
    def fmt(v):return 'NA' if v is None or (isinstance(v,(float,np.floating)) and not np.isfinite(v)) else f'{v:.4g}' if isinstance(v,(float,np.floating)) else str(v)
    e=summary['execution'];lines=['# V2 Shadow 3+1：无结局测量学验证','',
        '`outcomes_read=false`。全部结果仅用于候选对比，没有自动选择覆盖门槛、噪声阈值或宣布正式采纳。','',
        '## 1. 范围与执行','',
        '- 输入清单40次检查；V2特征主分母为26次可评估A0。14次缺上游输入保持 missing_upstream_input 与 NaN。',
        '- 只读同目录 spacetime/tracks/layout，共78个原NPZ；真实视频读取帧数为0。',
        f'- 单元测试 {e["unit_tests"]["passed"]}/{e["unit_tests"]["total"]} 通过；冻结环境与SOURCE_LOCK校验通过；main、全部已跟踪V1源文件和原始NPZ字节未变。',
        '- 合成标定6组，独立纹理验证120组；均经图像扭曲→冻结CUDA LK→冻结2秒 compute_spacetime。真值轨迹仅作参考，未用于噪声标定。',
        '- 合成时长60/80/120秒，原生采样间隔0.2秒；同步收缩0.8/1.5/3.0 cpm × 0.5%/2%/5%已知伸缩；行波含双方向、同相/反相/非耦合。',
        f'- 空间缺失压力测试固定使用原V1双壁幅度及MSE均完整的 {e["spatial_stress_complete_cases"]} 次检查；随机扰动使用固定10种子。另完成900次合成阴性高斯抖动。','',
        '## 2. 覆盖率消融','',
        '① robust_interval_strain_amplitude；② bilateral_corr_zero；③保守命名 relative_radial_pair_length_variation（3A段中位中心化，3B再线性去趋势）；④ fixed_noise_active_time_fraction。','',
        '下表展示预设 SD+mean 锚点，数字均为26次中的有效次数。MAD/P90、mean/median和全部覆盖/跨度组合的完整结果见 feature_coverage_and_distributions.csv；展示锚点不代表选优。','',
        '|覆盖%|跨度%|①前壁|①后壁|②相关|③A前壁|③A后壁|③B前壁|③B后壁|','|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    lines.extend('|'+ '|'.join(fmt(x) for x in row)+'|' for row in summary['coverage_SD_mean_anchor']['rows'])
    lines+=['','①对epsilon逐段调用冻结滤波；SD按样本数加权RMS，MAD/P90对该截面的全部独立滤波样本集合计算。②对每个固定截面偶分段计算，再按(n−3)及截面等权Fisher-z汇总；没有低活动剔除。③允许内外点段编号不同，但任一点段、pose epoch或连续步支持变化即断块。所有可分析截面都参与聚合，没有搜索子集。','',
            '## 3. 与V1幅度口径的一致性','', '|壁|配对数|最大绝对差|ICC(A,1)|','|---|---:|---:|---:|']
    for row in summary['V1_SD_pooling_consistency']:lines.append('|'+ '|'.join(fmt(row[k]) for k in ['wall','paired_n','maximum_absolute_difference','ICC_A1'])+'|')
    lines+=['','## 4. 阴性控制下的双壁相关','',
            '相关高不等于有真实活动；需同时查看共同支持和连续活动幅值。零方差时Pearson仍为NA，但共同支持时长与实测零活动量照常保留；已对全部缓存统一核对，特征值与阈值未改。以下为100%覆盖、无跨度附加限制的固定锚点。','',
            '|条件|序列数|相关可算数|相关中位数|相关最小–最大|最小壁MAD中位数(s^-1)|','|---|---:|---:|---:|---|---:|']
    for r in summary['negative_bilateral_correlation']:
        c=r['correlation'];lines.append(f'|{r["condition"]}|{r["denominator"]}|{c["n"]}|{fmt(c["median"])}|{fmt(c["min"])}–{fmt(c["max"])}|{fmt(r["min_wall_activity"]["median"])}|')
    lines+=['','|行波方向|双壁关系|序列数|实测相关中位数|精确参考中位数|','|---|---|---:|---:|---:|']
    for r in summary['travelling_coupling_separation']:lines.append(f'|{r["direction"]}|{r["coupling"]}|{r["denominator"]}|{fmt(r["measured"]["median"])}|{fmt(r["exact_reference"]["median"])}|')
    lines+=['','## 5. 已知幅值单调性与频响','',
            '前壁 SD+mean、100%覆盖固定锚点。每个时长/频率有2纹理×3幅值；增益是实测相对同定义精确参考的零截距增益，不把①的2秒区间应变幅度与③的长度变化视作相同生理量。','',
            '|秒|cpm|①幅值ρ|③A幅值ρ|③B幅值ρ|①增益|③A增益|③B增益|各有效数①/③A/③B|','|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for row in summary['frequency_response_SD_mean_anterior_anchor']['rows']:
        lines.append('|'+ '|'.join(fmt(x) for x in row[:8])+'|'+'/'.join(fmt(x) for x in row[11:])+'|')
    lines+=['','以下直接报告实测SD/已知输入伸缩幅值，展示三种定义的频率响应；不能以相对同定义参考的增益接近1替代这一比较。','',
            '|秒|cpm|①SD/输入幅值|③A SD/输入幅值|③B SD/输入幅值|','|---:|---:|---:|---:|---:|']
    for row in summary['frequency_response_SD_mean_anterior_anchor']['rows']:
        lines.append('|'+ '|'.join(fmt(x) for x in row[:2]+row[8:11])+'|')
    lines+=['','完整频响、偏倚、恢复误差及全部统计量见 synthetic_feature_accuracy.csv 与 frequency_response_and_amplitude_monotonicity.csv。','',
            '## 6. 全部12个固定物理阈值的同场对比','',
            'FPR仅指已知无几何活动的独立合成阴性序列，按序列等权平均双壁ATF。已知伸缩偏差为实测ATF减去同阈值下精确参考ATF。标定纹理与验证纹理分离；两种刚体标定分别报告。MAD采用1.4826×中位绝对偏差。','',
            '|噪声来源|规则|阈值(s^-1)|静态FPR|全局亮度FPR|局灶亮度FPR|刚体完美FPR|刚体残差FPR|已知伸缩ATF偏差|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in summary['fixed_threshold_comparison']['rows']:lines.append('|'+ '|'.join(fmt(x) for x in row[:9])+'|')
    lines+=['','|噪声来源|规则|前壁ATF P10/中位/P90|后壁ATF P10/中位/P90|双壁同步重叠率 P10/中位/P90|ATF–时长ρ|ATF–V1幅度ρ|','|---|---|---|---|---|---:|---:|']
    for row in summary['fixed_threshold_comparison']['rows']:
        lines.append('|'+str(row[0])+'|'+str(row[1])+'|'+'/'.join(fmt(x) for x in row[10:13])+'|'+'/'.join(fmt(x) for x in row[13:16])+'|'+'/'.join(fmt(x) for x in row[16:19])+'|'+fmt(row[19])+'|'+fmt(row[20])+'|')
    lines+=['','真实ATF主分母26；与有效观测秒数相关的配对数26，与双壁V1平均幅度相关的配对数21。双壁重叠率分母为该固定截面偶共同可观察样本，另存Jaccard敏感性值。完整阈值表及高斯抖动FPR增量见 fixed_threshold_full_comparison.csv、negative_jitter_FPR_by_seed.csv、negative_jitter_FPR_seed_summary.csv。没有自动选阈值。','',
            '### 高斯定位抖动下的ATF与假阳性增量','',
            '各行均为10种子中位数[min,max]。合成阴性FPR在5种阴性条件间等权；真实ATF增量仅为测量变化。','',
            '|阈值|抖动px|阴性FPR|阴性FPR增量|真实ATF增量|','|---|---:|---|---|---|']
    for r in summary['jitter_ATF_and_negative_FPR']['rows']:
        lines.append(f'|{r[0]}|{fmt(r[1])}|{fmt(r[2])}[{fmt(r[3])},{fmt(r[4])}]|{fmt(r[5])}[{fmt(r[6])},{fmt(r[7])}]|{fmt(r[8])}[{fmt(r[9])},{fmt(r[10])}]|')
    lines+=['',
            '## 7. 真实缓存扰动稳健性','',
            '这不是 test-retest reliability。所有绝对一致系数均为ICC(A,1)，保留负值；相对误差排除分母为0的基线并另报有效数。覆盖率主分母统一为26，同时明确空间缺失实际评估的19次完整检查子集及其子集覆盖率。时间裁切及两端定向删除为确定性操作，仅1个独特实现，十种子摘要的min=max；随机截面删除及高斯抖动均有10个实现。','',
            '下表显示前壁SD+mean、100%覆盖及V1固定锚点的时间裁切/抖动结果。完整双壁、全部统计量、全部覆盖/跨度及空间缺失结果均在 perturbation_by_seed.csv 和 perturbation_seed_summary.csv。30秒截短单列为辅助压力测试，不作通过/失败门槛。','',
            '|扰动|指标|配对数/相对误差有效数中位|ICC(A,1)中位[min,max]|Spearman中位|相对误差中位[min,max]|','|---|---|---|---|---:|---|']
    aliases={'interval_SD_mean_ant_cov100_span0':'①SD','bilateral_corr_zero_fisher_cov100_span0':'②r','pairlength_3A_SD_mean_ant_cov100_span0':'③A SD','pairlength_3B_SD_mean_ant_cov100_span0':'③B SD'}
    for r in summary['perturbation_SD_mean_anterior_and_V1_anchors']['rows']:
        lines.append(f'|{r[0]}|{aliases.get(r[1],r[1])}|{fmt(r[3])}/{fmt(r[8])}|{fmt(r[4])}[{fmt(r[5])},{fmt(r[6])}]|{fmt(r[7])}|{fmt(r[9])}[{fmt(r[10])},{fmt(r[11])}]|')
    failures=summary['frozen_M1_stress_runtime_failures']
    lines+=['','真实数据没有生理活动真值，抖动导致的ATF增量只能称测量变化；假阳性增量仅在合成阴性数据上报告。',
            f'冻结M1在 {failures["failed_realizations"]}/900 次合成阴性抖动中触发既有错误：Smoothing span exceeds the continuous input run。这些对照仅M1结果记NaN，其余指标保留；未改变M1平滑参数或逻辑。真实26次检查与未扰动合成验证中的该运行异常均为0。','',
            '## 8. 交付与边界','',
            '- 所有主候选完整消融矩阵已写入聚合CSV；所有门槛均保留，不排序宣布最佳。',
            '- main仍指向原提交；新增代码仅位于独立v2_shadow目录。冻结运行时代码、锁文件、正式入口、纵向模块及既有V1输出字节未变。未暂存、未提交、未推送。',
            '- 原78个NPZ运行前后SHA-256一致，14条上游缺输入记录没有补跑或填零。',
            '- 图像warp是软件测量验证，不能替代声学散斑模拟、独立临床验证或真实重复检查。',
            '- 完美刚体与0.25px残差为两套独立标定口径；纯刚体校正残余本身不改变精确径向点对长度，因此噪声阈值相近并不意外。',
            '- 阴性低活动中的高相关需结合连续活动幅值判断；没有新增低活动剔除标志或患者专用阈值。','']
    return '\n'.join(lines)

def main():
    for marker in ['synthetic_complete.json','real_complete.json','null_jitter_complete.json','support_refresh_complete.json']:
        assert (OUT/marker).is_file(),'A prespecified experiment stage is incomplete'
    records=[read(p) for p in sorted((OUT/'real_metrics').glob('*.json'))];assert len(records)==40
    syn=[read(p) for p in sorted((OUT/'synthetic_metrics').glob('*.json'))]
    synthetic=[r for r in syn if r['spec']['bank']=='validation'];assert len(synthetic)==120
    real,keys,baseline,coverage,perturb,support,consistency=real_tables(records)
    response,coupling,negatives=synthetic_tables(synthetic,keys)
    thresholds=read(OUT/'fixed_thresholds.json');threshold_rows=threshold_tables(thresholds,synthetic,real)
    _,null_overall=null_jitter_tables(synthetic,thresholds,real)
    verified=integrity()
    summary=clean(make_summary(real,coverage,perturb,response,coupling,negatives,threshold_rows,support,consistency,null_overall,verified))
    (OUT/'v2_shadow_validation_summary.json').write_text(summary_json(summary)+'\n',encoding='utf-8')
    document=report(summary)
    # Only aggregate fields and synthetic condition labels are permitted here.
    import re
    for content in [json.dumps(summary,ensure_ascii=False),document]:
        assert not re.search(r'[A-Za-z]:[\\/]|/Users/|/home/|\\\\',content)
        assert 'case_id' not in content
    (OUT/'V2_SHADOW_VALIDATION_REPORT.md').write_text(document,encoding='utf-8')
    save(OUT/'DELIVERY_CHECK.json',dict(aggregate_privacy_check='PASS',all_stages_complete=True,thresholds_selected=False,outcomes_read=False,integrity=verified))
    print('SHADOW_VALIDATION_COMPLETE; evaluable=26; thresholds=12; no automatic selection',flush=True)

if __name__=='__main__':main()
