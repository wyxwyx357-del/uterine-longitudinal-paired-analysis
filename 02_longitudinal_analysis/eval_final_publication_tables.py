"""Prespecified aggregate publication tables; no R2 results are accessed."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS']:
    os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import io,json,re,time,warnings,unittest
from collections import Counter
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import chi2_contingency,norm
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationError
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
import eval_stage_a_classifier as a
import stage_a_hq_embryo as h

OUT = None  # Set exclusively by the explicit command line.
MSE='record_MSE_time_equal'
LABEL='Inter-wall Energy-Ratio Mean Squared Difference (ER-MSD; internal field: record_MSE_time_equal)'
CORE7=h.CORE7
SETS={'C_Core4':a.CORE4,'C_Core4+D6':a.CORE4+a.MAIN,'C_Core7':CORE7,
      'C_Core7+D6':CORE7+a.MAIN,'C_Core7+D6+I2':CORE7+a.MAIN}
MODELS={'L2_LogReg_Unweighted':(1.,None),'L2_LogReg_Unweighted_C0.1':(.1,None),
        'L2_LogReg_Balanced':(1.,'balanced'),'L2_LogReg_Balanced_C0.1':(.1,'balanced')}
TIERS={'Primary':239,'HQ':215,'HQ+NoPathology':133,'PureBlastocyst+HQ':122}
GROUPS=['none','ordinary_fibroid_or_non_cavity','cavity_affecting_lesion','adenomyosis']

def display(value):
    return value.replace(MSE,'ER-MSD') if isinstance(value,str) else value

def public(value):
    if isinstance(value,dict):return {display(k):public(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [public(v) for v in value]
    if isinstance(value,str):return display(value)
    return a.clean(value)

def save_json(path,value):
    text=json.dumps(public(value),ensure_ascii=False,indent=2,allow_nan=False)
    if re.search(r'[A-Za-z]:[\\/]',text):raise ValueError('Absolute path in public JSON')
    path.write_text(text,encoding='utf-8')

def source_exclusion_record():
    """Review only source text, before this run loads clinical outcomes."""
    root=a.FORMAL/'01_feature_extraction/frozen_runtime_20261126'
    files={'extract_longitudinal_frequency.py':root/'r2_frozen/extract_longitudinal_frequency.py',
           'run_final_batch.py':root/'run_final_batch.py',
           'track_and_cache_frequency.py':root/'r2_frozen/track_and_cache_frequency.py'}
    texts={name:path.read_text(encoding='utf-8') for name,path in files.items()}
    longitudinal=texts['extract_longitudinal_frequency.py']
    assert 'paired_deformation_support' not in longitudinal
    assert 'paired_deformation_support' in texts['track_and_cache_frequency.py']
    assert 'data["wall"].eq("posterior")' in texts['run_final_batch.py']
    text='''# R2 主分析退出：源码效度审查记录

- R2_outcomes_read=false：本次未读取任何R2结果、患者级R2值或R2工作目录，未进行R2与妊娠结局关联。
- 本记录在本轮临床表读取之前生成；随后按锁定方案完成非R2临床分析。
- 历史边界：此前阶段A已经开展过该队列的结局分析。因此不能把本记录表述为“全历史从未见过239例结局时的预注册”，也不追溯伪造退出日期。R2专属结果未参与这次退出判断。

## 四项技术依据及准确边界

1. **位移而非局部应变。** extract_longitudinal_frequency.py:549–558 使用 corrected−initial 的位移，沿固定首帧宫颈至宫底局部切向投影，再对选中点取均值；不是相邻组织间长度变化或应变。run_final_batch.py:678–692 仅汇总后壁保留区域。上游最少选2点，点数依区域及固定段选择而变；未查看结果，不能断言全队列一律2–3点，也不是把后壁所有点一次性求均值。
2. **没有生理幅度门槛或0 cpm静止定义。** 频率在0.50–5.00 cpm网格上搜索。源码存在去趋势能量低于1e-12的数值近常量剔除（52–78行）；该数值保护不是经噪声参照验证的生理运动幅度门槛。静止/近常量不输出0 cpm，不能将其缺失编码为生理零。
3. **纵向保留规则未调用早期配对形变支持。** 早期track_and_cache_frequency.py包含paired_deformation_support，并在背景同频且无配对形变支持时判证据不足；纵向版保留依据为usable及coordinated，背景/亮度同频可仅作警告。点间同相位移不能单独证明局部蠕动波，仍可能与整体微晃混淆。此为构造效度限制，不能据此断言所有既有R2值都是伪影。
4. **边界和拟合分数不能单独保证生理频率。** search_boundary被记录但不作为独立硬拒绝；也没有对目标组织拟合score设置绝对最低门槛。仍实际要求连续时长至少15秒、至少1周期、周期模型相对二次趋势改善至少0.05，以及参与率/相位一致性/NCC/FB门禁。因此不能写成“完全无质控”。0.50或5.00边界可在其他条件满足时保留。最终患者字段在run_final_batch.py硬编码仅选posterior，前壁不进入该患者频率。

## 决定

R2_frequency_cpm退出本次主预测模型、森林图及病变敏感性分析；其工程计算与归档可以独立进行。此决定基于测量定义与构造效度，不使用R2的AUC、关联p值、频率分布或病例结局挑选规则。没有修改冻结源码、阈值或算法。
'''
    (OUT/'R2_PRE_OUTCOME_EXCLUSION_RECORD.md').write_text(text,encoding='utf-8')
    return files,{name:a.sha(path) for name,path in files.items()}

def mentions(text,pattern):
    """Preserve the existing negation/uncertainty scope; no clinical prose output."""
    for clause in re.split(r'[，,。;；\n！？!]|但是|但|然而',str(text)):
        for match in re.finditer(pattern,clause):
            before,after=clause[:match.start()],clause[match.end():]
            scopes=list(re.finditer(r'未见|未发现|未提示|未检出|未探及|否认|排除|除外|无(?!回声|血流|包膜)|不除外|不能除外|不排除|不能排除|考虑|提示|可见|伴有|存在',before))
            last=scopes[-1].group() if scopes else ''
            if last in {'未见','未发现','未提示','未检出','未探及','否认','排除','除外','无'} or re.match(r'(?:已)?(?:排除|除外)|(?:阴性|\(-\))',after):continue
            uncertain=last in {'不除外','不能除外','不排除','不能排除','考虑'} or bool(re.match(r'[?？]|待排|可能',after))
            yield 'uncertain' if uncertain else 'confirmed'

def four_pathology(texts):
    modes=[mode for text in texts for mode in mentions(text,r'腺肌病|腺肌症')]
    definite='confirmed' in modes;uncertain='uncertain' in modes
    found=h.pathology(texts)[1]
    cavity=bool(found&{'息肉','宫腔粘连','宫腔积液','憩室','纵隔','子宫畸形'})
    cavity=cavity or any(list(mentions(t,r'[粘黏]膜下[^，,;；。\n]{0,20}肌瘤|肌瘤[（(][粘黏]膜下')) for t in texts)
    ordinary=bool(found&{'肌瘤','巧克力囊肿','输卵管积水','内异症'})
    group='adenomyosis' if definite else 'cavity_affecting_lesion' if cavity else 'ordinary_fibroid_or_non_cavity' if ordinary else 'none'
    return group,uncertain

def load(features,spec,clinical_excel,dedup_override=None):
    paths={'features':Path(features),'spec':Path(spec),'clinical':Path(clinical_excel)}
    before={k:a.sha(v) for k,v in paths.items()}
    if before!=h.EXPECTED:raise ValueError('Stage-A input SHA-256 mismatch')
    old=a.FIELD_MAP.copy()
    try:
        a.FIELD_MAP.update(h.SCAN);rows,origin=a.read_selected_xlsx(paths['clinical'])
    finally:
        a.FIELD_MAP.clear();a.FIELD_MAP.update(old)
    extras=[];seen=set()
    for row in rows:
        if row['case_id'] in seen:continue
        seen.add(row['case_id']);texts=[row[k] for k in h.SCAN.values()]
        group,uncertain=four_pathology(texts)
        extras.append(dict(case_id=row['case_id'],has_high_quality_embryo=h.hq_parse(row['embryo'])[0],
                           has_uterine_organic_pathology=h.pathology(texts)[0],pathology4=group,
                           uncertain_adenomyosis=uncertain,scan_text_empty=not any(t.strip() for t in texts)))
    clinical,_=a.prepare_clinical(rows,origin,dedup_override)
    features=pd.read_csv(paths['features'],usecols=['case_id','a0_status']+a.MAIN,dtype={'case_id':str})
    if len(features)!=273 or not features.case_id.is_unique or set(features.case_id)!=set(clinical.case_id):raise ValueError('Frozen examination identity mismatch')
    frame=clinical.merge(features,on='case_id',validate='one_to_one').merge(pd.DataFrame(extras),on='case_id',validate='one_to_one')
    primary,_,_=a.cohorts(frame)
    if len(primary)!=239 or primary.clinical_pregnancy.sum()!=154 or not primary.patient_uid.is_unique:raise ValueError('Locked primary cohort differs')
    return primary,paths,before

def tier_frames(frame):
    parts={'Primary':frame,'HQ':frame.loc[frame[h.HQ].eq(1)],
           'HQ+NoPathology':frame.loc[frame[h.HQ].eq(1)&frame[h.PATH].eq(0)],
           'PureBlastocyst+HQ':frame.loc[frame[h.HQ].eq(1)&frame.embryo_group.eq('blastocyst')]}
    if {k:len(v) for k,v in parts.items()}!=TIERS:raise ValueError('Four locked tiers differ')
    return parts

def design(train,test,columns,policy,interaction):
    x=train[columns].to_numpy(float);v=test[columns].to_numpy(float)
    if np.isnan(x).all(axis=0).any():raise ValueError('Prespecified predictor entirely absent in training fold')
    if policy=='Full-239':
        imp=SimpleImputer(strategy='median');x=imp.fit_transform(x);v=imp.transform(v)
    elif np.isnan(x).any() or np.isnan(v).any():raise ValueError('Complete-case design contains missingness')
    if interaction:
        stage=columns.index('is_blastocyst');extra=[];extra_test=[]
        for feature in [MSE,'anterior_ER_mean_paired']:
            index=columns.index(feature);mean=x[:,index].mean();sd=x[:,index].std()
            if sd==0:raise ValueError('Constant interaction feature')
            extra.append(x[:,stage]*(x[:,index]-mean)/sd);extra_test.append(v[:,stage]*(v[:,index]-mean)/sd)
        x=np.column_stack([x]+extra);v=np.column_stack([v]+extra_test)
    scaler=StandardScaler();return scaler.fit_transform(x),scaler.transform(v)

def ece_bins(y,p,bins=10):
    labels=np.minimum((p*bins).astype(int),bins-1);rows=[]
    for i in range(bins):
        mask=labels==i;n=int(mask.sum())
        rows.append(dict(bin=i+1,lower=i/bins,upper=(i+1)/bins,n=n,
                         mean_predicted=p[mask].mean() if n else np.nan,observed_rate=y[mask].mean() if n else np.nan))
    ece=sum(r['n']*abs(r['mean_predicted']-r['observed_rate']) for r in rows if r['n'])/len(y)
    return float(ece),rows

def calibration(y,p):
    lp=logit(np.clip(p,1e-8,1-1e-8));fit=sm.GLM(y,sm.add_constant(lp),family=sm.families.Binomial()).fit()
    offset=sm.GLM(y,np.ones((len(y),1)),offset=lp,family=sm.families.Binomial()).fit()
    ece,bins=ece_bins(y,p)
    row=dict(Brier=float(np.mean((p-y)**2)),ECE_10_equal_width=ece,calibration_intercept=fit.params[0],
             calibration_slope=fit.params[1],intercept_slope1=offset.params[0])
    q=pd.qcut(p,q=5,labels=False,duplicates='drop');quantiles=[]
    if np.asarray(pd.isna(q)).all():q=np.zeros(len(p),int)
    for index in sorted(np.unique(q)):
        mask=q==index;quantiles.append(dict(bin=int(index)+1,n=int(mask.sum()),mean_predicted=p[mask].mean(),
                                           observed_rate=y[mask].mean(),min_predicted=p[mask].min(),max_predicted=p[mask].max()))
    return row,bins,quantiles

def dca(y,p,t):
    selected=p>=t;tp=int(((y==1)&selected).sum());fp=int(((y==0)&selected).sum())
    return dict(threshold=t,net_benefit=(tp-fp*t/(1-t))/len(y),treat_all=y.mean()-(1-y.mean())*t/(1-t),treat_none=0.)

def run_cv(frame):
    common=frame[CORE7+a.MAIN].notna().all(axis=1)
    if int(common.sum())!=166:raise ValueError('Locked common complete-case count differs')
    summary=[];repeats=[];cal=[];bins10=[];bins5=[];decisions=[];pairs=[]
    for policy in ['Complete-Case','Full-239']:
        d=frame.loc[common].copy() if policy=='Complete-Case' else frame.copy();y=d.clinical_pregnancy.to_numpy(int)
        splits=list(RepeatedStratifiedKFold(n_splits=5,n_repeats=20,random_state=a.SEED).split(np.zeros(len(d)),y));first={}
        for model,(C,weight) in MODELS.items():
            for name,columns in SETS.items():
                fm=np.empty((20,5,4));p0=np.full(len(d),np.nan);warnings_count=0
                for i,(tr,te) in enumerate(splits):
                    x,v=design(d.iloc[tr],d.iloc[te],columns,policy,name.endswith('I2'))
                    fit=LogisticRegression(C=C,class_weight=weight,penalty='l2',max_iter=1000,random_state=a.SEED)
                    with warnings.catch_warnings(record=True) as notes:
                        warnings.simplefilter('always');fit.fit(x,y[tr])
                    warnings_count+=len(notes);pred=fit.predict_proba(v)[:,1];r,f=divmod(i,5);fm[r,f]=a.metrics(y[te],pred)
                    if r==0:p0[te]=pred
                if not np.isfinite(p0).all():raise ValueError('Incomplete first-repeat OOF predictions')
                first[(model,name)]=p0
                key=dict(population=policy,model=model,feature_set=name,n=len(d),success=int(y.sum()),failure=int((y==0).sum()))
                row={**key,'class_weight':'None' if weight is None else weight,'C':C,'fit_warning_count':warnings_count}
                for j,metric in enumerate(a.METRICS):
                    values=fm[:,:,j].mean(1);row[metric+'_mean']=values.mean();row[metric+'_SD']=values.std(ddof=1)
                summary.append(row)
                for r in range(20):repeats.append({**key,'repeat':r+1,**dict(zip(a.METRICS,fm[r].mean(0)))})
                c,b,q=calibration(y,p0);cal.append({**key,'OOF_AUC':a.roc_auc_score(y,p0),**c})
                bins10.extend({**key,**v} for v in b);bins5.extend({**key,**v} for v in q)
                decisions.extend({**key,**dca(y,p0,t)} for t in [.4,.5,.6,.7,.8])
        for model in MODELS:
            for base,extension in [('C_Core4','C_Core4+D6'),('C_Core7','C_Core7+D6'),('C_Core7','C_Core7+D6+I2')]:
                pairs.append(dict(population=policy,model=model,n=len(d),base=base,extension=extension,**h.delong(y,first[(model,base)],first[(model,extension)])))
    return dict(cv_summary=pd.DataFrame(summary),cv_repeat_metrics=pd.DataFrame(repeats),first_oof_calibration=pd.DataFrame(cal),
                calibration_bins_10=pd.DataFrame(bins10),calibration_bins_5quantile=pd.DataFrame(bins5),first_oof_dca=pd.DataFrame(decisions),paired_delong=pd.DataFrame(pairs))

def independent_covariates(data,columns):
    retained=[];constant=[];collinear=[];x=np.ones((len(data),1));rank=1
    for name in columns:
        if data[name].nunique()<=1:constant.append(name);continue
        proposed=np.column_stack([x,data[name].to_numpy(float)]);newrank=np.linalg.matrix_rank(proposed)
        if newrank==rank:collinear.append(name);continue
        retained.append(name);x=proposed;rank=newrank
    return retained,constant,collinear

def odds(frame,feature,covariates):
    d=frame[['clinical_pregnancy',feature]+covariates].dropna();y=d.clinical_pregnancy
    kept,constant,collinear=independent_covariates(d,covariates);sd=d[feature].std(ddof=1)
    result=dict(n=len(d),success=int(y.sum()),failure=int((y==0).sum()),feature_SD=sd,covariates=';'.join(kept),
                dropped_constant=';'.join(constant),dropped_collinear=';'.join(collinear),OR=np.nan,CI_low=np.nan,CI_high=np.nan,p=np.nan,status='not_estimable')
    if not sd>0 or y.nunique()!=2:return result
    x=d[kept].copy();x['dynamic_z']=(d[feature]-d[feature].mean())/sd;x=sm.add_constant(x,has_constant='add')
    if np.linalg.matrix_rank(x)!=x.shape[1]:result['status']='rank_deficient';return result
    try:
        with warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter('always');fit=sm.Logit(y,x).fit(disp=False,maxiter=200)
        result['warning_count']=len(notes)
        if not fit.mle_retvals['converged']:result['status']='nonconverged';return result
        ci=fit.conf_int().loc['dynamic_z'];result.update(OR=np.exp(fit.params['dynamic_z']),CI_low=np.exp(ci.iloc[0]),CI_high=np.exp(ci.iloc[1]),p=fit.pvalues['dynamic_z'],status='estimated')
    except (np.linalg.LinAlgError,PerfectSeparationError):result['status']='singular_or_separated'
    return result

def forest(frame):
    rows=[];covariates=['age_years','embryo_count','endometrium_thickness_mm','days_before_transfer','is_blastocyst',h.HQ,h.PATH]
    for tier,d in tier_frames(frame).items():
        univ=a.univariate(d,a.MAIN)
        for u in univ.to_dict('records'):
            name=u['feature'];raw=odds(d,name,[]);adjusted=odds(d,name,covariates)
            row=dict(tier=tier,tier_N=len(d),feature=name,n=u['n'],success=u['n1'],failure=u['n0'],raw_AUC=u['raw_AUC'],raw_AUC_CI_low=u['raw_AUC_CI_low'],raw_AUC_CI_high=u['raw_AUC_CI_high'],direction_free_AUC=u['direction_free_AUC'],MW_p=u['p'])
            row.update({'unadjusted_'+k:v for k,v in raw.items()});row.update({'adjusted_'+k:v for k,v in adjusted.items()});rows.append(row)
    return pd.DataFrame(rows)

def pathology_tables(frame):
    rows=[]
    for group in GROUPS:
        d=frame.loc[frame.pathology4.eq(group)];s=int(d.clinical_pregnancy.sum());rows.append(dict(pathology_group=group,n=len(d),success=s,failure=len(d)-s,pregnancy_rate=s/len(d) if len(d) else np.nan))
    counts=np.array([[r['success'],r['failure']] for r in rows]);present=counts.sum(1)>0
    chi,p,dof,expected=chi2_contingency(counts[present],correction=False)
    # Conditional randomization of outcomes; fixed group sizes and 154 successes.
    rng=np.random.default_rng(a.SEED);sizes=counts[present].sum(1);remaining=np.full(20000,int(counts[:,0].sum()));population=np.full(20000,len(frame));samples=[]
    for size in sizes[:-1]:
        draws=rng.hypergeometric(remaining,population-remaining,int(size));samples.append(draws);remaining-=draws;population-=size
    samples.append(remaining);success=np.column_stack(samples);sim=np.stack([success,sizes-success],axis=2)
    simulated=((sim-expected)**2/expected).sum(axis=(1,2));conditional=(1+int((simulated>=chi-1e-12).sum()))/(len(simulated)+1)
    test=dict(test='Pearson chi-square',chi_square=chi,df=dof,p=p,minimum_expected_count=expected.min(),cells_expected_below_5=int((expected<5).sum()),conditional_permutation_p=conditional,permutation_draws=20000)
    d=frame.copy();dummy=[]
    for group in GROUPS[1:]:
        name='pathology_'+group;dummy.append(name);d[name]=d.pathology4.eq(group).astype(float)
    covariates=a.CORE4+[h.HQ,'days_before_transfer']+dummy;result=[]
    for feature in [MSE,'anterior_ER_mean_paired']:
        broad=odds(frame,feature,CORE7);categorical=odds(d,feature,covariates)
        result.extend([dict(feature=feature,pathology_model='locked_binary',**broad),dict(feature=feature,pathology_model='four_categories_reference_none',**categorical)])
    audit=dict(uncertain_adenomyosis_count=int(frame.uncertain_adenomyosis.sum()),uncertain_adenomyosis_assigned_none=int((frame.uncertain_adenomyosis&frame.pathology4.eq('none')).sum()),scan_text_empty=int(frame.scan_text_empty.sum()))
    return pd.DataFrame(rows),pd.DataFrame([test]),pd.DataFrame(result).rename(columns={'OR':'aOR'}),audit

def self_tests():
    import test_eval_final_publication_tables as tests
    result=unittest.TextTestRunner(stream=io.StringIO()).run(unittest.defaultTestLoader.loadTestsFromModule(tests))
    if not result.wasSuccessful():raise ValueError('Publication self-tests failed')
    return dict(status='PASS',tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors))

def md(table,columns=None):
    t=table if columns is None else table[columns]
    def value(v):
        if isinstance(v,(float,np.floating)):return 'NA' if not np.isfinite(v) else f'{v:.4g}'
        return str(v).replace('|','/')
    return a.md_table([display(c) for c in t.columns],[[display(value(v)) for v in row] for row in t.values.tolist()])

def report(meta,tables):
    cv=tables['cv_summary'];main=cv.loc[cv.model.str.contains('Unweighted')].copy();balanced=cv.loc[~cv.model.str.contains('Unweighted')].copy()
    for t in [main,balanced]:
        for k in a.METRICS:t[k]=[f'{m:.3f}±{s:.3f}' for m,s in zip(t[k+'_mean'],t[k+'_SD'])]
    forest=tables['forest_plot_4tier'].copy()
    for t in [forest]:
        t['raw_AUC_CI']=[f'{x:.3f}[{lo:.3f},{hi:.3f}]' for x,lo,hi in zip(t.raw_AUC,t.raw_AUC_CI_low,t.raw_AUC_CI_high)]
        for prefix in ['unadjusted','adjusted']:
            t[prefix+'_OR_CI']=[f'{x:.3f}[{lo:.3f},{hi:.3f}]' for x,lo,hi in zip(t[prefix+'_OR'],t[prefix+'_CI_low'],t[prefix+'_CI_high'])]
    columns=['population','model','feature_set','n']+a.METRICS
    lines=['# 239例主队列论文终稿封库表','',LABEL,'',
        '- 主队列239人，临床妊娠154/85；四个预设层239/215/133/122全部复现。',
        '- 仅使用阶段A冻结特征、SPEC及同一274行临床表；R2_outcomes_read=false。',
        '- 以下为预设内部评估，不按AUC选模型、特征或阈值。class_weight=None取消类别重加权，不代表概率已经校准；校准由OOF结果实测。','',
        '## 1. 主预测：无类别权重','',
        '- 固定C=1.0/0.1；5折×20重复，seed=20261130。每次先求五个测试折指标均值，再报告20次均值±样本SD。分类阈值固定0.5。',
        '- Complete-Case全部模型统一166人；Full-239统一239人，仅训练折拟合中位数、标准化及两项交互。未跨重复拼接或平均预测概率。',
        '- C_Core7为年龄、囊胚、枚数、内膜厚度、优胚、宽泛病变、移植前天数；D6为锁定六项动态；I2为囊胚×训练折标准化ER-MSD及前壁ER。','',md(main,columns),'',
        '## 2. balanced敏感性对照','',md(balanced,columns),'',
        '## 3. 首次5折OOF配对DeLong','',
        '- 使用同一人群和同一五折的首次OOF概率；这是内部、合并OOF的配对检验，不等同外部验证或跨折训练依赖已被消除。p值未作新增多重校正。','',
        md(tables['paired_delong'],['population','model','base','extension','n','base_AUC','extended_AUC','delta_AUC','p']),'',
        '## 4. 首次OOF校准','',
        '- joint intercept/slope来自y~1+logit(p)；intercept_slope1固定斜率1，仅估计截距。ECE为10个等宽概率箱的n加权绝对偏差。',
        '- 五分位校准表见calibration_bins_5quantile.csv，含箱人数、平均预测、实测率及概率范围；并列10箱表核对ECE。没有写出逐例预测。','',
        md(tables['first_oof_calibration'],['population','model','feature_set','n','Brier','ECE_10_equal_width','calibration_intercept','calibration_slope','intercept_slope1']),'',
        '## 5. 决策曲线','',
        '- first_oof_dca.csv列出所有模型在0.40/0.50/0.60/0.70/0.80的Net Benefit及Treat-All/Treat-None；以下固定展示主C=1、Full-239口径，不据结果挑选阈值。','',
        md(tables['first_oof_dca'].loc[lambda x:x.population.eq('Full-239')&x.model.eq('L2_LogReg_Unweighted')],['feature_set','threshold','net_benefit','treat_all','treat_none']),'',
        '## 6. 四层森林图底表','',
        '- 原始AUC始终正向+x；95%CI为2000次结局分层bootstrap，不翻转。每1-SD OR在各模型完整样本内标准化。',
        '- 调整候选为年龄、枚数、内膜厚度、移植前天数、囊胚、优胚、宽泛病变；按固定次序剔除常量/精确线性冗余，逐行记录实际协变量。未按p值删变量。',
        '- n为单变量样本；adjusted_n为调整模型完整样本，二者可能不同。完整协变量、SD、状态与计数见forest_plot_4tier.csv。','',
        '- 四层24项检验作为预设描述；本表p值为名义值，未用某一层p<0.05筛选特征或宣布稳健。','',
        md(forest,['tier','feature','n','success','failure','raw_AUC_CI','direction_free_AUC','MW_p','unadjusted_OR_CI','unadjusted_p','adjusted_n','adjusted_OR_CI','adjusted_p','adjusted_covariates']),'',
        '## 7. 四分类病变描述与敏感性','',
        '- 按明确腺肌病 > 宫腔相关 > 普通肌瘤/非宫腔 > none互斥分配；否定词不算阳性。仅考虑/不除外腺肌病不进入“明确腺肌病”，另列频数；其他已锁定病变关键词沿用原阳性/不确定口径。',
        '- none表示未满足上述病变关键词类别，并非临床已证实无病变；仅不确定腺肌病且无其他病变也可在none。原宽泛病变指标和HQ+NoPathology筛选保持原口径。',
        '- 病变总检验并列Pearson及固定边际随机化检验；仅作描述与敏感性，不用于选择C_Core。','',
        '- 四分类敏感性两项普通Logistic模型均未收敛：宫腔相关类别仅2人且均成功，存在分离问题。aOR/区间/p保持缺失，不能宣称四分类调整后稳健；未合并类别、删病例或替换估计方法。','',
        md(tables['pathology4_description']),'',md(tables['pathology4_overall_test']),'',
        '不确定/空描述备注：'+json.dumps(meta['pathology_audit'],ensure_ascii=False),'',
        md(tables['pathology4_sensitivity'],['feature','pathology_model','n','success','failure','aOR','CI_low','CI_high','p','status','covariates']),'',
        '## 8. 核验及R2退出时点','',
        f'- Self-tests: {meta["self_tests"]["tests_run"]}/{meta["self_tests"]["tests_run"]} PASS; all three input SHA-256 values match stage A; Git state is unchanged relative to launch.',
        '- 特征CSV SHA-256：`'+meta['input_sha256_after']['features']+'`。',
        '- SPEC SHA-256：`'+meta['input_sha256_after']['spec']+'`。',
        '- 临床表 SHA-256：`'+meta['input_sha256_after']['clinical']+'`。',
        '- R2退出记录见R2_PRE_OUTCOME_EXCLUSION_RECORD.md：本轮先完成源码审查，再读取临床表；没有读取R2结果。此前阶段A已有结局分析，不能伪称历史上从未见过结局的预注册。',
        '- 本轮未修改01_feature_extraction或任何既有stage_a_*输出；未commit/push。输出仅含汇总，不含姓名、实名路径、检查编号、患者明细或逐例概率。',
        '- 关联、内部判别、校准和净获益分开解释；未提供外部验证或因果效应证明。','']
    return '\n'.join(lines)

def main():
    global OUT
    args=a.parse_analysis_arguments(__doc__)
    OUT=args.out_dir
    started=time.monotonic()
    if OUT.exists():raise FileExistsError('Refusing to overwrite existing publication directory')
    gate=a.git_gate(a.FORMAL);unit=self_tests()
    OUT.mkdir(parents=True,exist_ok=False)
    source_paths,source_before=source_exclusion_record()
    frame,paths,before=load(args.features,args.spec,args.clinical_excel,a.read_dedup_override(args.dedup_override));parts=tier_frames(frame)
    print(json.dumps(dict(primary_n=239,success=154,failure=85,tiers={k:len(v) for k,v in parts.items()},self_tests=unit,R2_outcomes_read=False)),flush=True)
    tables=run_cv(frame);tables['forest_plot_4tier']=forest(frame)
    desc,test,sensitivity,paudit=pathology_tables(frame)
    tables.update(pathology4_description=desc,pathology4_overall_test=test,pathology4_sensitivity=sensitivity)
    after={k:a.sha(v) for k,v in paths.items()}
    if before!=after or source_before!={k:a.sha(v) for k,v in source_paths.items()}:raise ValueError('Protected inputs/source changed')
    aftergate=a.git_gate(a.FORMAL)
    if gate!=aftergate:raise ValueError('Git state changed')
    meta=dict(overall='COMPLETE_WITH_LIMITATIONS',R2_outcomes_read=False,clinical_outcomes_read=True,input_sha256_before=before,input_sha256_after=after,input_hash_unchanged=True,
              source_review_SHA256=source_before,self_tests=unit,tiers={k:len(v) for k,v in parts.items()},primary_success=154,primary_failure=85,
              fixed_feature_sets=SETS,fixed_models={k:dict(C=v[0],class_weight=v[1],max_iter=1000,penalty='l2') for k,v in MODELS.items()},
              folds=5,repeats=20,seed=a.SEED,bootstrap_draws=2000,pathology_audit=paudit,git_before=gate,git_after=aftergate,
              elapsed_seconds=time.monotonic()-started,source_sha256={p.name:a.sha(p) for p in [Path(__file__),Path(__file__).with_name('test_eval_final_publication_tables.py')]})
    meta['analysis_fit_counts']={'forest_adjusted':dict(Counter(tables['forest_plot_4tier'].adjusted_status)),
                                 'pathology_sensitivity':dict(Counter(tables['pathology4_sensitivity'].status))}
    meta['limitations']=['Four-category pathology maximum-likelihood sensitivity models did not converge; no replacement estimator used.',
                         'R2-specific source review precedes this run, but prior stage A outcomes were already known; no retrospective preregistration claim.']
    document=report(meta,tables)
    if re.search(r'[A-Za-z]:[\\/]|\b[EV]\d{4,}\b',document):raise ValueError('Private path or examination ID in report')
    for name,table in tables.items():
        t=table.rename(columns=display).copy()
        for col in t.select_dtypes(include='object'):t[col]=t[col].map(display)
        if any(c in t for c in ['case_id','exam_id','patient_uid','patient_name']):raise ValueError('Patient-level output column')
        a.write_table(OUT/(name+'.csv'),t)
    (OUT/'FINAL_PUBLICATION_SUMMARY.md').write_text(document,encoding='utf-8')
    meta['output_sha256']={p.name:a.sha(p) for p in OUT.iterdir() if p.is_file()}
    save_json(OUT/'FINAL_PUBLICATION_VERIFICATION.json',meta)
    if before!={k:a.sha(v) for k,v in paths.items()}:raise ValueError('Final input hash check failed')
    print(document,flush=True)

if __name__=='__main__':
    sys.excepthook=lambda kind,value,trace:print('FAILED: '+kind.__name__,file=sys.stderr)
    main()
