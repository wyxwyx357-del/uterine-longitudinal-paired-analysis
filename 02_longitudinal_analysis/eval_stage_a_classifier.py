"""Prespecified outcome analysis, physically outside the feature repository.

No R2 files are opened. Only aggregate tables are written; no identifiers,
patient rows, probabilities, names or input paths are serialized.
"""
import os
for _key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS']:
    os.environ[_key] = '1'
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import argparse, csv, hashlib, io, json, re, subprocess, time, warnings, zipfile
import xml.etree.ElementTree as ET
import posixpath
from collections import Counter
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationError
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, balanced_accuracy_score
from sklearn.utils.class_weight import compute_sample_weight

SEED, BOOTSTRAPS, REPEATS, FOLDS = 20261130, 2000, 20, 5
WORKSPACE = Path(__file__).resolve().parents[1]
FORMAL = WORKSPACE
FIELD_MAP = {
    '临床检查编号':'case_id','初筛状态':'screen','临床_手术结局':'surgery',
    '临床_生化妊娠':'bio','临床_临床妊娠':'clinical','临床_姓名':'patient_name',
    '视频检查时间（首帧）':'exam_time','临床_年龄':'age','临床_女方BMI':'bmi',
    '临床_胚胎情况':'embryo','视频胚胎类别':'video_embryo','重复患者提示':'repeat_note',
    '临床_子宫内膜厚度(mm)':'thickness','临床_分型':'endo_type',
    '临床_蠕动（正向）':'fwd','临床_蠕动（反向）':'bwd','临床_容积(ml)':'volume',
    '临床_S/D（内膜血流）':'sd','临床_PI（内膜血流）':'pi','临床_RI（内膜血流）':'ri',
    '临床_VI（内膜血流）':'vi','临床_FI（内膜血流）':'fi','临床_VFI（内膜血流）':'vfi',
    '移植前天数':'days'}
MAIN = ['v2_anterior_robust_amplitude','v2_posterior_robust_amplitude','v2_bilateral_corr_zero',
        'anterior_ER_mean_paired','posterior_ER_mean_paired','record_MSE_time_equal']
EXPLORATORY = ['v2_exploratory_anterior_pair_length_centered',
               'v2_exploratory_posterior_pair_length_centered','m1_prop_rate_min_per_min']
LEGACY = ['anterior_amplitude','posterior_amplitude']
DYNAMIC = MAIN+EXPLORATORY+LEGACY+['v2_bilateral_corr_zero_median']
CORE4 = ['age_years','is_blastocyst','embryo_count','endometrium_thickness_mm']
US9 = CORE4+['days_before_transfer','endometrium_type_is_C','endometrium_volume_ml','vfi','clin_total_peristalsis_cpm']
CLINICAL = ['age_years','bmi','is_blastocyst','embryo_count','days_before_transfer',
            'endometrium_thickness_mm','endometrium_type_is_C','endometrium_volume_ml',
            'vfi','vi','fi','pi','ri','sd_ratio','arterial_spectrum_undetected',
            'clin_fwd_cpm','clin_bwd_cpm','clin_total_peristalsis_cpm']
SETS = {'D_V2_Core3':MAIN[:3], 'D_V2_Primary6':MAIN,
        'D_V1_Legacy5':LEGACY+MAIN[3:], 'C_Core4':CORE4,'C_US8':US9,
        'C_Core4_plus_V2_Core3':CORE4+MAIN[:3],
        'C_Core4_plus_V2_Primary6':CORE4+MAIN,
        'C_US8_plus_V2_Primary6':US9+MAIN}
SENSITIVITY_SETS = ['C_Core4','C_Core4_plus_V2_Core3','C_Core4_plus_V2_Primary6']
METRICS = ['AUC','PR_AUC_AP','Brier','Balanced_Accuracy']
STANDARD = {'是','否','-',''}
TAG = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4194304),b''):h.update(block)
    return h.hexdigest()


def git_gate(formal):
    result={}
    for command in ['diff --ignore-cr-at-eol --name-only','diff --cached --name-only']:
        p=subprocess.run(['git','-c','safe.directory='+str(formal),*command.split()],cwd=formal,
                         capture_output=True,text=True,encoding='utf-8')
        if p.returncode:raise ValueError('Formal repository Git query failed')
        result['git '+command]=p.stdout.strip()
    return result


def read_selected_xlsx(path):
    """Decode only FIELD_MAP cells; folder outcomes, diagnosis and paths are ignored."""
    with zipfile.ZipFile(path) as z:
        workbook=ET.fromstring(z.read('xl/workbook.xml'))
        relationships=ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        paths={r.attrib['Id']:(posixpath.normpath('xl/'+r.attrib['Target']) if not r.attrib['Target'].startswith('/') else r.attrib['Target'].lstrip('/')) for r in relationships}
        sheet=next(iter(workbook.find(TAG+'sheets')))
        rid=sheet.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']
        sheet_path=paths[rid]
        def shared_strings(wanted):
            values={}
            if not wanted or 'xl/sharedStrings.xml' not in z.namelist():return values
            index=0
            with z.open('xl/sharedStrings.xml') as stream:
                for _,element in ET.iterparse(stream,events=('end',)):
                    if element.tag==TAG+'si':
                        if index in wanted:values[index]=''.join(t.text or '' for t in element.iter(TAG+'t'))
                        index+=1;element.clear()
            return values
        def value(cell):
            item=cell.find(TAG+'v')
            return cell.attrib.get('t',''),(item.text or '') if item is not None else ''.join(t.text or '' for t in cell.iter(TAG+'t'))
        headers={}
        with z.open(sheet_path) as stream:
            for _,element in ET.iterparse(stream,events=('end',)):
                if element.tag==TAG+'row':
                    header_cells=[(c.attrib['r'],*value(c)) for c in element.findall(TAG+'c')];break
        strings=shared_strings({int(v) for _,kind,v in header_cells if kind=='s' and v})
        for ref,kind,v in header_cells:
            label=strings[int(v)] if kind=='s' and v else v
            if label in FIELD_MAP:headers[re.sub(r'\d+$','',ref)]=FIELD_MAP[label]
        if set(headers.values())!=set(FIELD_MAP.values()):raise ValueError('Required clinical column missing')
        raw=[];wanted=set()
        with z.open(sheet_path) as stream:
            for _,element in ET.iterparse(stream,events=('end',)):
                if element.tag!=TAG+'row':continue
                if int(element.attrib.get('r','0'))==1:element.clear();continue
                row={name:('','') for name in headers.values()}
                for cell in element.findall(TAG+'c'):
                    column=re.sub(r'\d+$','',cell.attrib.get('r',''))
                    if column not in headers:continue
                    kind,v=value(cell)
                    if kind=='s' and v:wanted.add(int(v))
                    row[headers[column]]=(kind,v)
                if row['case_id'][1]:raw.append(row)
                element.clear()
        strings=shared_strings(wanted)
        rows=[{k:(strings[int(v)] if kind=='s' and v else v) for k,(kind,v) in row.items()} for row in raw]
        props=workbook.find(TAG+'workbookPr')
        origin='1904-01-01' if props is not None and props.attrib.get('date1904') in {'1','true'} else '1899-12-30'
    return rows,origin


def numeric(value,kind='plain'):
    text=str(value).strip().replace('−','-') if value is not None else ''
    if text in {'','-','nan','None'} or any(s in text for s in ['未检出','未探及','无法','杂乱无序','混杂运动']):return np.nan
    if kind=='motion':
        text=re.sub(r'^(正向|反向)(运动)?','',text)
        text=re.sub(r'(次\s*[/／]\s*分|次每分|次/分钟)$','',text)
    else:
        text=re.sub(r'(岁|mm|ml|mL|%|天)$','',text,flags=re.I).strip()
    if not re.fullmatch(r'[-+]?\d+(?:\.\d+)?',text):return np.nan
    answer=float(text)
    return np.nan if kind=='bmi' and answer>60 else answer


def exam_datetime(value,origin):
    text=str(value).strip()
    if re.fullmatch(r'\d+(?:\.\d+)?',text):return pd.Timestamp(origin)+pd.to_timedelta(float(text),unit='D')
    return pd.to_datetime(text,errors='coerce')


def video_stage(text):
    text=str(text)
    blast='囊' in text;cleavage=any(x in text for x in ['细胞','卵裂','融合'])
    if blast and not cleavage:return 1.
    if cleavage and not blast:return 0.
    return np.nan


def embryo(text,fallback=''):
    text=str(text).strip()
    if not text:return dict(is_blastocyst=video_stage(fallback),embryo_count=np.nan,embryo_group='fallback',embryo_source='video_fallback')
    pieces=[p.strip() for p in re.split('[,，、]',text) if p.strip()]
    kinds=[]
    for piece in pieces:
        blast=bool(re.search(r'[3-6][ABC][ABC]',piece,re.I)) or '早囊' in piece or '囊胚' in piece
        cell=bool(re.search(r'\d+C[ⅠⅡⅢIV]+',piece,re.I)) or bool(re.search(r'CPC?',piece,re.I))
        kinds.append('blastocyst' if blast and not cell else 'cleavage' if cell and not blast else 'unknown')
    known=set(kinds)
    group='blastocyst' if known=={'blastocyst'} else 'cleavage' if known=={'cleavage'} else 'mixed' if known=={'blastocyst','cleavage'} else 'unknown'
    stage=1. if group in {'blastocyst','mixed'} else 0. if group=='cleavage' else np.nan
    return dict(is_blastocyst=stage,embryo_count=float(len(pieces)),embryo_group=group,embryo_source='checked_clinical')


def outcomes(surgery,bio,clinical):
    surgery,bio,clinical=[str(x).strip() for x in [surgery,bio,clinical]]
    secondary=1. if bio=='是' else 0. if bio=='否' else np.nan
    if clinical not in STANDARD:return np.nan,secondary,'nonstandard_clinical_text'
    if clinical=='是':return 1.,secondary,'explicit_clinical_yes'
    if clinical=='否':return 0.,secondary,'explicit_clinical_no'
    if surgery=='移植' and bio=='否':return 0.,secondary,'biochemical_negative_after_transfer'
    if bio=='是':return np.nan,secondary,'clinical_followup_pending'
    if not surgery and not bio and not clinical:return np.nan,secondary,'unlocated_original_cycle_blank'
    return np.nan,secondary,'unresolved_outcome'


def compatible(a,b):
    reasons=[]
    if not np.isfinite(a['age_years']) or not np.isfinite(b['age_years']):reasons.append('missing_age')
    elif abs((b['age_years']-a['age_years'])-(b['_time'].year-a['_time'].year))>2:reasons.append('age_year_mismatch')
    if np.isfinite(a['bmi']) and np.isfinite(b['bmi']) and abs(b['bmi']-a['bmi'])>1.5:reasons.append('BMI_mismatch')
    return not reasons,'+'.join(reasons)


def assign_uids(frame):
    """Only explicitly flagged rows may merge; complete-link avoids chain merging."""
    frame=frame.copy();uids=np.arange(len(frame));next_uid=len(frame);bad=Counter();ambiguous=0
    flagged=frame['_repeat_flag'].to_numpy(bool)
    for name,part in frame.loc[flagged].groupby('_name',sort=False,dropna=False):
        indices=part.sort_values(['_time','_order'],kind='stable').index.tolist()
        if not name:
            bad['empty_name_flagged_rows']+=len(indices);continue
        for k,i in enumerate(indices):
            for j in indices[k+1:]:
                ok,reason=compatible(frame.loc[i],frame.loc[j])
                if not ok:bad[reason]+=1
        groups=[]
        for i in indices:
            candidates=[g for g in groups if all(compatible(frame.loc[i],frame.loc[j])[0] for j in g)]
            if len(candidates)==1:
                group=candidates[0];uids[i]=uids[group[0]];group.append(i)
            else:
                if len(candidates)>1:ambiguous+=1
                uids[i]=next_uid;next_uid+=1;groups.append([i])
    frame['patient_uid']=uids
    frame.drop(columns=['_name','_repeat_flag'],inplace=True)
    return frame,dict(incompatible_flagged_pair_reasons=dict(bad),ambiguous_multi_group_links_kept_separate=ambiguous)


def safe_category(value):
    value=str(value)
    safe={'','-','是','否','保留','移植','取消移植','取消','未移植','取卵','异位妊娠','宫外孕','失访'}
    return value if value in safe else '其他非标准文本（脱敏）'


def deduplicate_records(rows, override=None):
    """Select duplicates only through an explicit local rule, never a study ID."""
    if override is not None and not isinstance(override, dict):
        raise ValueError('Dedup override must be a JSON object')
    rules = {} if override is None else {r['case_id']: r for r in override.get('duplicates', [])}
    if override is not None and len(rules) != len(override.get('duplicates', [])):
        raise ValueError('Duplicate rules must have unique identifiers')
    grouped = {}
    for order, row in enumerate(rows, 1):
        case = row['case_id']
        if not case or case != case.strip():
            raise ValueError('Invalid exact examination ID')
        grouped.setdefault(case, []).append((order, row))
    duplicate_ids = {case for case, values in grouped.items() if len(values) > 1}
    if duplicate_ids != set(rules):
        raise ValueError('Explicit dedup override required for every duplicate and only duplicates')
    selected = []
    for case, values in grouped.items():
        if len(values) == 1:
            selected.append(values[0])
            continue
        rule = rules[case]
        positions = [order for order, row in values]
        if positions != rule['data_row_positions'] or rule['keep_data_row'] not in positions:
            raise ValueError('Dedup override positions do not match input')
        selected.append(next(item for item in values if item[0] == rule['keep_data_row']))
    if override is not None:
        if 'expected_raw_rows' in override and override['expected_raw_rows'] != len(rows):
            raise ValueError('Dedup raw-row count differs')
        if 'expected_unique_exams' in override and override['expected_unique_exams'] != len(selected):
            raise ValueError('Dedup unique-row count differs')
    return sorted(selected, key=lambda item: item[0])


def read_dedup_override(path):
    if path is None:
        return None
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def parse_analysis_arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--clinical-excel', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--dedup-override', type=Path)
    return parser.parse_args()


def prepare_clinical(rows,origin,dedup_override=None):
    raw_count=len(rows);selected=deduplicate_records(rows,dedup_override)
    combos=Counter();anomalies=Counter();parsed=[];discordance=Counter();invalid_outcomes=Counter()
    for order,row in selected:
        combos[tuple(safe_category(row[k]) for k in ['screen','surgery','bio','clinical'])]+=1
        age=numeric(row['age']);bmi=numeric(row['bmi'],'bmi');date=exam_datetime(row['exam_time'],origin)
        if pd.isna(date):raise ValueError('Examination time missing or invalid; earliest-cycle order cannot be guessed')
        clinical,bio,reason=outcomes(row['surgery'],row['bio'],row['clinical'])
        if not np.isfinite(clinical):invalid_outcomes[reason]+=1
        for field in ['bio','clinical']:
            if row[field].strip() not in STANDARD:anomalies['nonstandard_'+field+':'+safe_category(row[field])]+=1
        if not np.isfinite(bmi) and np.isfinite(numeric(row['bmi'])) and numeric(row['bmi'])>60:anomalies['BMI_over_60_set_missing']+=1
        emb=embryo(row['embryo'],row['video_embryo']);historical=video_stage(row['video_embryo'])
        if np.isfinite(emb['is_blastocyst']) and np.isfinite(historical) and row['embryo'].strip():
            discordance['both_stage_known']+=1
            if emb['is_blastocyst']!=historical:discordance['checked_clinical_vs_video_disagree']+=1
            if emb['embryo_group']=='blastocyst' and historical==0:discordance['clinical_blastocyst_video_cleavage']+=1
            if emb['embryo_group']=='cleavage' and historical==1:discordance['clinical_cleavage_video_blastocyst']+=1
        discordance['mixed_transfers']+=emb['embryo_group']=='mixed'
        discordance['video_fallback_rows']+=emb['embryo_source']=='video_fallback'
        fwd,bwd=numeric(row['fwd'],'motion'),numeric(row['bwd'],'motion')
        for key in ['fwd','bwd']:
            if any(x in row[key] for x in ['杂乱无序','混杂运动']):anomalies['irregular_motion_'+key]+=1
        arterial=[row[k] for k in ['pi','ri','sd']]
        undetected=1. if any(any(x in text for x in ['未检出','未探及']) for text in arterial) else 0. if any(np.isfinite(numeric(text)) for text in arterial) else np.nan
        is_nontransfer=bool(re.search('取消|未移植|未行移植|未手术',row['surgery'])) or row['surgery'].strip()=='取卵'
        item=dict(case_id=row['case_id'],screen=row['screen'].strip(),surgery=row['surgery'].strip(),
                  clinical_pregnancy=clinical,biochemical_pregnancy=bio,outcome_reason=reason,
                  nontransfer=is_nontransfer,age_years=age,bmi=bmi,_time=date,_order=order,
                  _name=row['patient_name'].strip(),_repeat_flag='疑似同一患者重复周期' in row['repeat_note'],
                  days_before_transfer=numeric(row['days']),endometrium_thickness_mm=numeric(row['thickness']),
                  endometrium_type_is_C=1. if row['endo_type']=='C型' else 0. if row['endo_type'] in {'A型','B型'} else np.nan,
                  endometrium_volume_ml=numeric(row['volume']),arterial_spectrum_undetected=undetected,
                  clin_fwd_cpm=fwd,clin_bwd_cpm=bwd,
                  clin_total_peristalsis_cpm=fwd+bwd if np.isfinite(fwd) and np.isfinite(bwd) else np.nan,
                  vfi=numeric(row['vfi']),vi=numeric(row['vi']),fi=numeric(row['fi']),pi=numeric(row['pi']),ri=numeric(row['ri']),sd_ratio=numeric(row['sd']),**emb)
        parsed.append(item)
    frame=pd.DataFrame(parsed);flagged=int(frame['_repeat_flag'].sum())
    frame,group_report=assign_uids(frame)
    # All references to names/notes in the original records are destroyed now.
    for row in rows:
        row.pop('patient_name',None);row.pop('repeat_note',None)
    rows.clear();selected.clear();parsed.clear()
    assert not any(k in frame for k in ['_name','patient_name','repeat_note'])
    audit=dict(raw_rows=raw_count,unique_exams=len(frame),flagged_repeat_rows=flagged,
               patient_count_all=frame['patient_uid'].nunique(),outcome_combinations=[dict(zip(['screen','surgery','bio','clinical'],key),n=n) for key,n in combos.items()],
               unresolved_primary_reasons=dict(invalid_outcomes),parse_anomalies=dict(anomalies),embryo_audit=dict(discordance),**group_report)
    return frame,audit


def cohorts(frame,outcome='clinical_pregnancy'):
    eligible=frame['screen'].eq('保留') & ~frame['nontransfer'] & frame[outcome].isin([0.,1.]) & frame['a0_status'].eq('completed')
    ordered=frame.sort_values(['_time','_order'],kind='stable')
    primary=ordered.loc[eligible.loc[ordered.index]].drop_duplicates('patient_uid',keep='first').sort_values('_order').copy()
    strict=ordered.drop_duplicates('patient_uid',keep='first')
    strict=strict.loc[eligible.loc[strict.index]].sort_values('_order').copy()
    all_cycles=frame.loc[eligible].sort_values('_order').copy()
    assert primary['patient_uid'].is_unique and strict['patient_uid'].is_unique
    assert set(strict['patient_uid'])<=set(primary['patient_uid'])
    return primary,strict,all_cycles


def count_metrics(pos,neg,levels,probability=True):
    pos=np.atleast_2d(pos);neg=np.atleast_2d(neg);n1=pos.sum(1);n0=neg.sum(1)
    lower=n0[:,None]-np.cumsum(neg,axis=1)
    auc=(pos*(lower+.5*neg)).sum(1)/(n1*n0)
    if not probability:return auc[:,None]
    cp=np.cumsum(pos,axis=1);total=np.cumsum(pos+neg,axis=1)
    precision=np.divide(cp,total,out=np.zeros_like(cp,dtype=float),where=total>0)
    ap=(precision*pos/n1[:,None]).sum(1)
    brier=(pos*(1-levels)**2+neg*levels**2).sum(1)/(n1+n0)
    positive=levels>=.5
    balanced=.5*(pos[:,positive].sum(1)/n1+neg[:,~positive].sum(1)/n0)
    return np.column_stack([auc,ap,brier,balanced])


def bootstrap_metrics(y,score,bootstraps=BOOTSTRAPS,seed=SEED,probability=True):
    y=np.asarray(y,int);score=np.asarray(score,float)
    levels,inv=np.unique(score,return_inverse=True);k=len(levels);levels=levels[::-1]
    positive=np.bincount(inv[y==1],minlength=k)[::-1];negative=np.bincount(inv[y==0],minlength=k)[::-1]
    n1,n0=int(positive.sum()),int(negative.sum())
    if not n1 or not n0:raise ValueError('Bootstrap requires both outcome classes')
    rng=np.random.default_rng(seed)
    p=rng.multinomial(n1,positive/n1,size=bootstraps);n=rng.multinomial(n0,negative/n0,size=bootstraps)
    return count_metrics(p,n,levels,probability)


def univariate(frame,columns,outcome='clinical_pregnancy',bootstrap=True):
    records=[]
    for number,column in enumerate(columns):
        valid=frame[[outcome,column]].dropna();y=valid[outcome].astype(int).to_numpy();x=valid[column].to_numpy(float)
        one=x[y==1];zero=x[y==0]
        row=dict(feature=column,n=len(x),n1=len(one),n0=len(zero))
        for label,values in [('success',one),('failure',zero)]:
            for name,value in zip(['P25','P50','P75'],np.quantile(values,[.25,.5,.75]) if len(values) else [np.nan]*3):row[label+'_'+name]=float(value)
        if len(one) and len(zero):
            auc=float(roc_auc_score(y,x));row.update(p=float(mannwhitneyu(one,zero,alternative='two-sided').pvalue),raw_AUC=auc,direction='+' if auc>.5 else '-' if auc<.5 else '0',direction_free_AUC=abs(auc-.5)+.5)
            ci=np.quantile(bootstrap_metrics(y,x,seed=SEED+number,probability=False)[:,0],[.025,.975]) if bootstrap else [np.nan,np.nan]
            row.update(raw_AUC_CI_low=float(ci[0]),raw_AUC_CI_high=float(ci[1]))
        else:row.update(p=np.nan,raw_AUC=np.nan,direction='NA',direction_free_AUC=np.nan,raw_AUC_CI_low=np.nan,raw_AUC_CI_high=np.nan)
        records.append(row)
    table=pd.DataFrame(records);table['q_main6_BH']=np.nan
    indices=[table.index[table['feature'].eq(name)][0] for name in MAIN if table['feature'].eq(name).any()]
    if len(indices)==6:
        p=table.loc[indices,'p'].to_numpy(float);q=multipletests(np.where(np.isfinite(p),p,1.),method='fdr_bh')[1]
        table.loc[indices,'q_main6_BH']=np.where(np.isfinite(p),q,np.nan)
    return table


def adjusted(frame):
    result=[]
    for feature in MAIN:
        data=frame[['clinical_pregnancy',feature]+CORE4].dropna();y=data['clinical_pregnancy'];scale=data[feature].std(ddof=1)
        row=dict(feature=feature,n=len(data),n1=int(y.sum()),n0=int(len(y)-y.sum()),status='not_estimable',aOR=np.nan,CI_low=np.nan,CI_high=np.nan,p=np.nan)
        if len(data) and np.isfinite(scale) and scale>0 and y.nunique()==2:
            x=data[CORE4].copy();x.insert(0,'dynamic_z',(data[feature]-data[feature].mean())/scale)
            try:
                with warnings.catch_warnings(record=True) as noted:
                    warnings.simplefilter('always');fit=sm.Logit(y,sm.add_constant(x,has_constant='add')).fit(disp=False,maxiter=200)
                if fit.mle_retvals.get('converged',False):
                    ci=fit.conf_int().loc['dynamic_z'];row.update(status='estimated',aOR=float(np.exp(fit.params['dynamic_z'])),CI_low=float(np.exp(ci.iloc[0])),CI_high=float(np.exp(ci.iloc[1])),p=float(fit.pvalues['dynamic_z']))
                else:row['status']='nonconverged'
                row['warning_count']=len(noted)
            except (np.linalg.LinAlgError,PerfectSeparationError):row['status']='singular_or_separated'
        result.append(row)
    return pd.DataFrame(result)


def validate_set(columns):
    if set(columns)&set(LEGACY) and set(columns)&set(MAIN[:2]):raise ValueError('V1 and V2 amplitude cannot jointly enter a model')


def make_model(name):
    if name in {'L2_LogReg','L2_LogReg_C0.1'}:
        return Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler()),
            ('model',LogisticRegression(penalty='l2',C=.1 if name.endswith('C0.1') else 1.,class_weight='balanced',max_iter=1000,random_state=SEED))])
    return HistGradientBoostingClassifier(max_depth=2,min_samples_leaf=15,learning_rate=.05,max_iter=100,random_state=SEED)


def fit_predict(name,xtrain,ytrain,xtest):
    if np.isnan(xtrain).all(axis=0).any():raise ValueError('A prescribed feature is entirely missing in training fold')
    model=make_model(name)
    if name=='Shallow_HGB':model.fit(xtrain,ytrain,sample_weight=compute_sample_weight('balanced',ytrain))
    else:model.fit(xtrain,ytrain)
    return model.predict_proba(xtest)[:,1]


def metrics(y,p):
    return np.array([roc_auc_score(y,p),average_precision_score(y,p),brier_score_loss(y,p),balanced_accuracy_score(y,p>=.5)])


def cv_arm(frame,columns,model,policy,cohort,groups=False,bootstrap_ci=False,arm_index=0):
    validate_set(columns);n_full=len(frame)
    complete=frame[columns].notna().all(axis=1)
    data=frame.loc[complete].copy() if policy=='Complete-Case' else frame.copy()
    y=data['clinical_pregnancy'].to_numpy(int);x=data[columns].to_numpy(float);uids=data['patient_uid'].to_numpy()
    row=dict(cohort=cohort,population=policy,feature_set='',model=model,n=len(data),n_complete=int(complete.sum()),N_primary=n_full,n1=int(y.sum()),n0=int(len(y)-y.sum()),status='estimated')
    if len(data)==0 or min(row['n1'],row['n0'])<FOLDS:
        row['status']='insufficient_class_count_for_fixed_5_folds';return row,[]
    if not groups and len(set(uids))!=len(uids):raise ValueError('Primary cohort patient deduplication failed')
    if groups:
        splits=[]
        for repeat in range(REPEATS):
            cv=StratifiedGroupKFold(n_splits=FOLDS,shuffle=True,random_state=SEED+repeat)
            splits.extend((repeat,fold,a,b) for fold,(a,b) in enumerate(cv.split(x,y,uids)))
    else:
        cv=RepeatedStratifiedKFold(n_splits=FOLDS,n_repeats=REPEATS,random_state=SEED)
        splits=[(number//FOLDS,number%FOLDS,a,b) for number,(a,b) in enumerate(cv.split(x,y))]
    values=np.full((REPEATS,FOLDS,4),np.nan);first=[];warning_count=0
    for repeat,fold,a,b in splits:
        if groups and set(uids[a])&set(uids[b]):raise ValueError('Group leakage detected')
        if len(np.unique(y[a]))<2 or len(np.unique(y[b]))<2:
            row['status']='fixed_group_fold_has_one_class';return row,[]
        with warnings.catch_warnings(record=True) as noted:
            warnings.simplefilter('always');p=fit_predict(model,x[a],y[a],x[b])
        warning_count+=len(noted);values[repeat,fold]=metrics(y[b],p)
        if repeat==0 and bootstrap_ci:first.append((y[b].copy(),p.copy()))
    repeat_values=values.mean(axis=1);records=[]
    for i,name in enumerate(METRICS):
        a=repeat_values[:,i]
        row.update({name+'_mean':float(a.mean()),name+'_SD':float(a.std(ddof=1)),name+'_median':float(np.median(a)),name+'_min':float(a.min()),name+'_max':float(a.max())})
        row[name+'_first5fold_point']=float(a[0])
    if bootstrap_ci:
        draws=np.mean([bootstrap_metrics(y0,p0,seed=SEED+1000*arm_index+fold) for fold,(y0,p0) in enumerate(first)],axis=0)
        intervals=np.quantile(draws,[.025,.975],axis=0)
        for i,name in enumerate(METRICS):row[name+'_first5fold_CI_low']=float(intervals[0,i]);row[name+'_first5fold_CI_high']=float(intervals[1,i])
    for repeat,a in enumerate(repeat_values):records.append(dict(cohort=cohort,population=policy,model=model,repeat=repeat+1,**dict(zip(METRICS,map(float,a)))))
    row['fit_warning_count']=warning_count
    return row,records


def run_cv(primary,strict,all_cycles):
    tables=[];repeats=[];arm=0
    settings=[('Primary',primary,list(SETS),['L2_LogReg','L2_LogReg_C0.1','Shallow_HGB'],False),
              ('Strict-First-Cycle',strict,SENSITIVITY_SETS,['L2_LogReg','Shallow_HGB'],False),
              ('All-Eligible-Cycles',all_cycles,SENSITIVITY_SETS,['L2_LogReg','Shallow_HGB'],True)]
    for cohort,data,names,models,group in settings:
        for name in names:
            for policy in ['Complete-Case','Full-Primary']:
                for model in models:
                    row,records=cv_arm(data,SETS[name],model,policy,cohort,group,cohort=='Primary',arm)
                    row['feature_set']=name;tables.append(row)
                    for record in records:record['feature_set']=name
                    repeats.extend(records);arm+=1
                    print(f'CV aggregate arms completed: {arm}/72',flush=True)
    return pd.DataFrame(tables),pd.DataFrame(repeats)


def paired_summary(cycles):
    groups=[part for _,part in cycles.groupby('patient_uid') if part['clinical_pregnancy'].nunique()==2]
    rows=[]
    for name in DYNAMIC:
        differences=[]
        for part in groups:
            one=part.loc[part['clinical_pregnancy'].eq(1),name].dropna();zero=part.loc[part['clinical_pregnancy'].eq(0),name].dropna()
            if len(one) and len(zero):differences.append(float(one.median()-zero.median()))
        p=float(wilcoxon(differences,alternative='two-sided').pvalue) if len(differences)>=2 and np.any(np.asarray(differences)!=0) else 1. if len(differences)>=2 else np.nan
        qs=np.quantile(differences,[.25,.5,.75]) if differences else [np.nan]*3
        rows.append(dict(feature=name,discordant_patients_total=len(groups),paired_feature_n=len(differences),delta_P25=qs[0],delta_P50=qs[1],delta_P75=qs[2],wilcoxon_p=p))
    return pd.DataFrame(rows)


def clean(value):
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [clean(v) for v in value]
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def write_table(path,table):
    if set(table.columns)&{'case_id','patient_uid','patient_name','exam_time','_name','_time','video','video_path'}:raise ValueError('Patient-level output is prohibited')
    text=table.to_csv(index=False)
    if re.search(r'[A-Za-z]:[\\/]',text):raise ValueError('Absolute path in aggregate output')
    with Path(path).open('x',encoding='utf-8-sig',newline='') as stream:stream.write(text)


def number(value,digits=3):
    if value is None or pd.isna(value):return 'NA'
    value=float(value)
    return f'{value:.{digits}g}' if 0<abs(value)<10**(-digits) else f'{value:.{digits}f}'


def md_table(columns,rows):
    return '\n'.join(['| '+' | '.join(columns)+' |','|'+'|'.join(['---']*len(columns))+'|']+['| '+' | '.join(str(x).replace('|','/') for x in row)+' |' for row in rows])


def cv_markdown(table,full=True):
    columns=['特征集','人群','模型','n / 分母','实测完整数']+[name+' Mean±SD；Median[Min,Max]' for name in METRICS]
    if not full:columns=['cohort']+columns
    if full:columns+=['首个5折 mean-fold AUC点估计 [95%CI]']
    rows=[]
    for r in table.to_dict('records'):
        values=[r['feature_set'],r['population'],r['model'],f'{r["n"]}/{r["N_primary"]}',r['n_complete']]
        if not full:values=[r['cohort']]+values
        for metric in METRICS:values.append(f'{number(r.get(metric+"_mean"))}±{number(r.get(metric+"_SD"))}；{number(r.get(metric+"_median"))}[{number(r.get(metric+"_min"))},{number(r.get(metric+"_max"))}]')
        if full:values.append(f'{number(r.get("AUC_first5fold_point"))} [{number(r.get("AUC_first5fold_CI_low"))},{number(r.get("AUC_first5fold_CI_high"))}]')
        if r['status']!='estimated':values[-1]=r['status']
        rows.append(values)
    return md_table(columns,rows)


def make_report(meta,audit,cohort_table,uni,subgroup,reg,cv,paired,secondary,completeness):
    lines=['# 阶段A临床妊娠关联与固定分类器评估','',
        '## 1. 输入、纳排与结局编码','',
        '- 本分析经授权读取临床妊娠结局；特征冻结阶段和后台阶段B未参与本分析的结局读取。',
        '- Inputs are explicit CLI paths; only the frozen feature table, specification and selected clinical columns are read.',
        '- 274条临床记录按检查编号去重为273条；重复项按授权保留第257条数据。视频目录结局、文件夹名及视频胚胎类别不用于主结局编码。',
        '- 临床妊娠明确“是”=1；明确“否”=0；移植且生化“否”、临床为空/“-”/“否”=0；其他保持缺失。非标准文本不强制归类。', '',
        md_table(['初筛状态','手术结局','生化妊娠','临床妊娠','检查数'],[[r[k] if r[k] else '(空)' for k in ['screen','surgery','bio','clinical']]+[r['n']] for r in audit['outcome_combinations']]),'',
        '- 无效主结局原因：'+json.dumps(audit['unresolved_primary_reasons'],ensure_ascii=False)+'。',
        f'- 初筛非保留排除{meta["exclusions"]["screen_not_keep"]}次；明确非移植排除{meta["exclusions"]["nontransfer"]}次；A0非completed共{meta["exclusions"]["a0_not_completed"]}次。排除原因可重叠。','',
        '## 2. 患者归并与变量解析','',
        f'- 标注疑似重复周期{audit["flagged_repeat_rows"]}行；全部273次检查归并为{audit["patient_count_all"]}个匿名患者组。未标注疑似重复的记录独立分组，同名不自动合并。',
        '- 标注记录只在同姓名且年龄/年份差匹配（绝对差≤2）、双方BMI有效时差≤1.5的条件下归并；缺BMI只核对年龄。采用全配对一致检查，避免不兼容记录被传递链误合并。姓名与提示文本在归并后立即销毁，不输出患者行。',
        '- 异常配对统计：'+json.dumps(audit['incompatible_flagged_pair_reasons'],ensure_ascii=False)+f'；多组匹配歧义保留独立记录数={audit["ambiguous_multi_group_links_kept_separate"]}。',
        '- 胚胎情况优先使用核查后的临床列，按逗号/顿号项计数；混合移植在多因素中归“含囊胚”，纯期别亚组排除混合。仅临床胚胎情况为空时允许视频类别回退，未知枚数保持缺失。',
        '- 胚胎解析核验：'+json.dumps(audit['embryo_audit'],ensure_ascii=False)+'。',
        '- 单位/异常解析统计：'+json.dumps(audit['parse_anomalies'],ensure_ascii=False)+'。血流非数值与杂乱/混杂运动保留缺失；总蠕动仅在正反向均为数值时求和。', '',
        md_table(list(cohort_table.columns),cohort_table.values.tolist()),'',
        f'- 主分析与Strict-First-Cycle样本量差：{meta["cohort_sizes"]["Primary"]-meta["cohort_sizes"]["Strict-First-Cycle"]}。前者先筛有效记录再取首周期，后者先取全部记录中的首周期再筛；全周期交叉验证按patient_uid分组。','',
        '## 3. 单变量关联与带方向原始AUC','',
        '- Mann–Whitney U为双侧；BH-FDR仅对预设6项主动态构成的检验族计算。AUC始终使用正向原始数值+x，2000次按结局分层bootstrap，任何一次抽样均不翻转方向。对称AUC仅作方向无关描述。','',
        md_table(['变量','n (成功/失败)','成功 P50[P25,P75]','失败 P50[P25,P75]','p','主6项q','raw AUC [95%CI]','方向','对称AUC'],[
          [r['feature'],f'{r["n"]} ({r["n1"]}/{r["n0"]})',f'{number(r["success_P50"])}[{number(r["success_P25"])},{number(r["success_P75"])}]',f'{number(r["failure_P50"])}[{number(r["failure_P25"])},{number(r["failure_P75"])}]',number(r['p'],4),number(r['q_main6_BH'],4),f'{number(r["raw_AUC"])}[{number(r["raw_AUC_CI_low"])},{number(r["raw_AUC_CI_high"])}]',r['direction'],number(r['direction_free_AUC'])] for r in uni.to_dict('records')]),'',
        '## 4. 纯胚胎期别亚组','',
        md_table(['纯期别','变量','n (成功/失败)','成功中位数','失败中位数','raw AUC','方向'],[[r['embryo_group'],r['feature'],f'{r["n"]} ({r["n1"]}/{r["n0"]})',number(r['success_P50']),number(r['failure_P50']),number(r['raw_AUC']),r['direction']] for r in subgroup.to_dict('records')]),'',
        '## 5. 控制核心临床混杂的Logistic关联','',
        '- 每项动态变量单独进入模型，控制年龄、含囊胚、移植枚数及内膜厚度；完整观测，无插补。动态z值采用该模型完整观测样本的样本SD（ddof=1），OR为每1-SD变化。','',
        md_table(['动态变量','n (成功/失败)','调整OR [95%CI]','Wald p','状态'],[[r['feature'],f'{r["n"]} ({r["n1"]}/{r["n0"]})',f'{number(r["aOR"])}[{number(r["CI_low"])},{number(r["CI_high"])}]',number(r['p'],4),r['status']] for r in reg.to_dict('records')]),'',
        '## 6. 主队列固定分类器交叉验证','',
        '- 所有特征集及超参在运行前锁定，无网格搜索、结局驱动特征筛选或阈值寻优。C_US8保留既定名称，实际包含9项变量。V1与V2幅度禁止共入模。',
        '- 5折×20次RepeatedStratifiedKFold，random_state=20261130。L2_LogReg固定C=1、balanced、max_iter=1000；C=0.1仅预设强正则对照。插补中位数和标准化全部在训练折拟合。',
        '- Shallow_HGB固定depth=2、leaf=15、learning_rate=0.05、max_iter=100，原生NaN、无插补，平衡样本权重仅由训练折计算。分类阈值固定0.5。',
        '- 每次repeat先计算5个测试折指标再取算术均值；以下Mean±SD及Median[Min,Max]描述20次repeat的均值分布。PR-AUC定义为Average Precision。没有拼接重复OOF概率或平均20次预测。',
        '- 首个5折CI：固定各测试折预测，在每折内分结局bootstrap 2000次，每次对5折指标求均值，取双侧百分位CI；这是固定预测条件下的不确定性，不是重训bootstrap或外部验证。完整的4项指标CI见cv_summary.csv。', '',
        cv_markdown(cv.loc[cv['cohort'].eq('Primary')]),'',
        '## 7. 首周期顺序与全周期分组敏感性','',
        '- 敏感性固定比较C_Core4、C_Core4_plus_V2_Core3、C_Core4_plus_V2_Primary6的主L2与HGB，不挑选最高AUC。全周期采用5折×20组分层划分（seed=20261130+repeat），每折严格断言患者组无交集。', '',
        cv_markdown(cv.loc[~cv['cohort'].eq('Primary')],False),'',
        '## 8. 同患者结局不一致自身对照','',
        '- 从全体合格周期中找同时至少一次成功和一次失败的患者；先计算每人成功中位数−失败中位数，再汇总患者差值。','',
        md_table(list(paired.columns),[[number(v,4) if isinstance(v,float) else v for v in row] for row in paired.values.tolist()]),'',
        '## 9. 生化妊娠次要结局附表','',
        '- 次要结局仅按临床生化“是/否”编码，按相同先筛合格后取首周期规则建立次要患者队列；仅作预设6项动态的附表对照，不用于选择主模型。','',
        md_table(['变量','n (成功/失败)','raw AUC [95%CI]','MWU p'],[[r['feature'],f'{r["n"]} ({r["n1"]}/{r["n0"]})',f'{number(r["raw_AUC"])}[{number(r["raw_AUC_CI_low"])},{number(r["raw_AUC_CI_high"])}]',number(r['p'],4)] for r in secondary.to_dict('records')]),'',
        '## 10. 核验、文件及解释边界','',
        f'- 单元测试：{meta["unit_tests"]["tests_run"]}/{meta["unit_tests"]["tests_run"]} PASS。阶段A两个输入文件前后SHA-256完全一致；临床Excel亦未修改。',
        '- 阶段A特征CSV SHA-256：`'+meta['input_sha256']['features']+'`。',
        '- 阶段A SPEC SHA-256：`'+meta['input_sha256']['spec']+'`。',
        '- Git state is unchanged relative to launch; existing source edits are recorded. No commit or push is performed by analysis.',
        '- 输出仅含汇总；没有姓名、拼音、实名路径、逐例特征、patient_uid或逐例OOF预测。训练与bootstrap均未读取R2工作目录。',
        f'- 分析耗时：{meta["elapsed_seconds"]:.3f}秒。',
        '- 这些是观察性关联与内部交叉验证结果，不作因果解释或临床部署结论；不同Complete-Case人群间不能直接当作同人群增益。统一分母Full-Primary结果另行并列。',
        '- 完整缺失率、全部repeat指标、各指标首个5折CI及解析核验见同目录汇总CSV/JSON。','']
    return '\n'.join(lines)


def unit_tests():
    import unittest
    import test_eval_stage_a_classifier as tests
    result=unittest.TextTestRunner(stream=io.StringIO(),verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(tests))
    if not result.wasSuccessful():raise ValueError('Analysis unit tests failed')
    return dict(status='PASS',tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors))


def main():
    args=parse_analysis_arguments(__doc__);started=time.monotonic()
    if args.out_dir.exists():raise FileExistsError('Refusing to overwrite an existing analysis directory')
    git_before=git_gate(FORMAL);before=dict(features=sha(args.features),spec=sha(args.spec))
    before['clinical']=sha(args.clinical_excel)
    unit=unit_tests();raw,origin=read_selected_xlsx(args.clinical_excel);clinical,audit=prepare_clinical(raw,origin,read_dedup_override(args.dedup_override))
    feature_cols=['case_id','a0_status']+DYNAMIC
    features=pd.read_csv(args.features,usecols=feature_cols,dtype={'case_id':str})
    if len(features)!=273 or not features['case_id'].is_unique:raise ValueError('Frozen feature cohort identity gate failed')
    if set(clinical['case_id'])!=set(features['case_id']):raise ValueError('Clinical/feature exact ID sets differ')
    frame=clinical.merge(features,on='case_id',how='left',validate='one_to_one',sort=False)
    primary,strict,all_cycles=cohorts(frame);secondary,_,_=cohorts(frame,'biochemical_pregnancy')
    assert primary['patient_uid'].is_unique
    sizes={'Primary':len(primary),'Strict-First-Cycle':len(strict),'All-Eligible-Cycles':len(all_cycles),'Biochemical-Primary':len(secondary)}
    ctable=pd.DataFrame([dict(cohort=name,records=len(data),patients=data['patient_uid'].nunique(),success=int(data[target].sum()),failure=int(len(data)-data[target].sum())) for name,data,target in [('Primary',primary,'clinical_pregnancy'),('Strict-First-Cycle',strict,'clinical_pregnancy'),('All-Eligible-Cycles',all_cycles,'clinical_pregnancy'),('Biochemical-Primary',secondary,'biochemical_pregnancy')]])
    print(json.dumps({'cohort_counts':ctable.to_dict('records'),'outcomes_read':True}),flush=True)
    uni=univariate(primary,DYNAMIC+CLINICAL);reg=adjusted(primary)
    subs=[]
    for group in ['blastocyst','cleavage']:
        part=univariate(primary.loc[primary['embryo_group'].eq(group)],MAIN,bootstrap=False);part.insert(0,'embryo_group',group);subs.append(part)
    subgroup=pd.concat(subs,ignore_index=True)
    second=univariate(secondary,MAIN,'biochemical_pregnancy');paired=paired_summary(all_cycles)
    cv,repeats=run_cv(primary,strict,all_cycles)
    completeness=pd.DataFrame([dict(feature=name,n_primary=len(primary),observed=int(primary[name].notna().sum()),missing=int(primary[name].isna().sum())) for name in DYNAMIC+CLINICAL])
    after=dict(features=sha(args.features),spec=sha(args.spec),clinical=sha(args.clinical_excel))
    if before!=after or git_gate(FORMAL)!=git_before:raise ValueError('Read-only input/Git integrity failed')
    meta=dict(outcomes_read=True,feature_development_outcomes_read=False,background_R2_inputs_used=False,
              input_sha256=before,unit_tests=unit,cohort_sizes=sizes,clinical_audit=audit,
              exclusions=dict(screen_not_keep=int(frame['screen'].ne('保留').sum()),nontransfer=int(frame['nontransfer'].sum()),a0_not_completed=int(frame['a0_status'].ne('completed').sum())),
              input_hash_unchanged=True,git_before=git_before,git_after=git_before,
              folds=FOLDS,repeats=REPEATS,bootstrap_draws=BOOTSTRAPS,seed=SEED,
              fixed_feature_sets=SETS,
              fixed_model_parameters={'L2_LogReg':dict(penalty='l2',C=1.0,class_weight='balanced',max_iter=1000,random_state=SEED),'L2_LogReg_C0.1':dict(penalty='l2',C=0.1,class_weight='balanced',max_iter=1000,random_state=SEED),'Shallow_HGB':dict(max_depth=2,min_samples_leaf=15,learning_rate=0.05,max_iter=100,random_state=SEED,balanced_training_sample_weight=True)},
              source_sha256={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('test_eval_stage_a_classifier.py')]},
              elapsed_seconds=time.monotonic()-started,
              privacy='aggregate outputs only; no names, paths, identifiers, patient rows or OOF probabilities')
    args.out_dir.mkdir(parents=True,exist_ok=False)
    tables={'cohort_summary.csv':ctable,'outcome_combinations.csv':pd.DataFrame(audit['outcome_combinations']),
            'univariate_primary.csv':uni,'embryo_pure_subgroups.csv':subgroup,'adjusted_logistic.csv':reg,
            'cv_summary.csv':cv,'cv_repeat_metrics.csv':repeats,'discordant_self_control.csv':paired,
            'biochemical_sensitivity.csv':second,'data_completeness.csv':completeness}
    for name,table in tables.items():write_table(args.out_dir/name,table)
    report=make_report(meta,audit,ctable,uni,subgroup,reg,cv,paired,second,completeness)
    if re.search(r'[A-Za-z]:[\\/]',report):raise ValueError('Private path leaked into aggregate report')
    with (args.out_dir/'STAGE_A_CLASSIFIER_AND_ASSOCIATION_REPORT.md').open('x',encoding='utf-8') as stream:stream.write(report)
    meta['output_sha256']={p.name:sha(p) for p in args.out_dir.iterdir() if p.is_file()}
    with (args.out_dir/'STAGE_A_EVALUATION_SUMMARY.json').open('x',encoding='utf-8') as stream:json.dump(clean(meta),stream,ensure_ascii=False,indent=2,allow_nan=False)
    assert before==dict(features=sha(args.features),spec=sha(args.spec),clinical=sha(args.clinical_excel))
    assert git_gate(FORMAL)==git_before
    print(json.dumps(clean(dict(status='PASS',cohorts=sizes,unit_tests=unit,input_hash_unchanged=True,elapsed_seconds=meta['elapsed_seconds'])),ensure_ascii=False),flush=True)


if __name__=='__main__':
    try:main()
    except Exception as error:
        print(json.dumps({'status':'STOPPED','error_class':type(error).__name__,'reason':re.sub(r'[A-Za-z]:[\\/].*','<PATH>',str(error))},ensure_ascii=False),flush=True)
        raise SystemExit(2)
