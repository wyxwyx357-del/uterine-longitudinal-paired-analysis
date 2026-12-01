"""Aggregate-only prespecified extension; exact frozen inputs, no R2 access."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS']:
    os.environ[key] = '1'
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import json, re, time, warnings, unicodedata
from collections import Counter
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, norm
from scipy.special import logit
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationError
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
import eval_stage_a_classifier as a

OUT = None  # Set exclusively by the explicit command line.
HQ, PATH = 'has_high_quality_embryo', 'has_uterine_organic_pathology'
CORE7 = a.CORE4+[HQ,PATH,'days_before_transfer']
SETS = {'C_Core4':a.CORE4, 'C_Core7':CORE7,
        'C_Core7+D6':CORE7+a.MAIN, 'C_Core7+D6+I2':CORE7+a.MAIN}
MODELS = ['L2_LogReg','L2_LogReg_C0.1','Shallow_HGB']
SCAN = {'临床_诊断':'diagnosis','临床_描述':'description'}
TERMS = {'腺肌病':['腺肌病','腺肌症'], '肌瘤':['子宫肌瘤','肌瘤'],
         '息肉':['内膜息肉','息肉'], '宫腔粘连':['宫腔粘连'], '宫腔积液':['宫腔积液'],
         '憩室':['憩室'], '纵隔':['纵隔'], '子宫畸形':['子宫畸形'],
         '输卵管积水':['输卵管积水'], '内异症':['内异症'], '巧克力囊肿':['巧克力囊肿']}
EXPECTED = {'features':'9516af08d1dfd80fbc57db98aac3a1a9a3979584827dab1faff143c4216d5ffa',
            'spec':'eb3c009a915455b99dc2fe46adf471e7956a00713cdef791e24433aa265874fc',
            'clinical':'e63b3af5913b82a5d3ffacfab64744012077f876b228c2384c406e0fdb6a7d7d'}


def hq_parse(text):
    """Return transfer indicator and anonymous unmatched token shapes.

    One positive establishes any-positive even if a second token is unknown.
    A negative requires every token to be explicitly negative.
    """
    text=unicodedata.normalize('NFKC',str(text)).upper().strip()
    pieces=[p.strip() for p in re.split(r'[,，、;；/+＋\n]',text) if p.strip()]
    values=[];unknown=[]
    for p in pieces:
        p=re.sub(r'\s+','',p)
        p=re.sub(r'^\d+-','',p)  # Explicit embryo ordinal, never cell count.
        if re.fullmatch(r'[3-6][ABC][ABC]',p):
            value=int('C' not in p)
        elif p in {'早囊','早囊胚'}:value=0
        elif p=='CP':value=1
        else:
            m=re.fullmatch(r'(\d+)C(I{1,3}|IV)(?:级)?(CP)?',p)
            value=int(bool(m[3]) or (int(m[1])>=7 and m[2] in {'I','II'})) if m else None
        if value is None:
            # Never retain arbitrary clinical prose in outputs.
            shape=re.sub(r'[^0-9ABCPIV级早囊胚×*().-]','?',p)
            unknown.append(shape if len(shape)<50 else '<long-unmatched-format>')
        values.append(value)
    result=1. if 1 in values else 0. if values and all(v==0 for v in values) else np.nan
    return result,unknown


def pathology(texts):
    found=set();negated=set();uncertain=set()
    for text in texts:
        for clause in re.split(r'[，,。;；\n！？!?]|但是|但|然而',str(text)):
            # Negative scope continues across coordinated entities until a
            # separate affirmative/uncertain predicate starts a new scope.
            for category,terms in TERMS.items():
                pattern='|'.join(map(re.escape,sorted(terms,key=len,reverse=True)))
                for m in re.finditer(pattern,clause):
                    before=clause[:m.start()];after=clause[m.end():]
                    scopes=list(re.finditer(r'未见|未发现|未提示|未检出|未探及|否认|排除|除外|无(?!回声|血流|包膜)|不除外|不能除外|不排除|不能排除|考虑|提示|可见|伴有|存在',before))
                    last=scopes[-1].group() if scopes else ''
                    neg=last in {'未见','未发现','未提示','未检出','未探及','否认','排除','除外','无'}
                    neg=neg or bool(re.match(r'(?:已)?(?:排除|除外)|(?:阴性|\(-\))',after))
                    if neg:negated.add(category)
                    else:
                        found.add(category)
                        if last in {'不除外','不能除外','不排除','不能排除','考虑'} or re.match(r'[?？]|待排|可能',after):uncertain.add(category)
    return float(bool(found)),found,negated,uncertain


def selftest():
    cases={'4BB':1,'4BC':0,'CP':1,'12CⅡ':1,'10CⅢ':0,'6CⅡ':0,
           '8CⅢ':0,'3BC':0,'4CB':0,'3CC':0,'4CC':0,'早囊':0,
           '5BB,6BB':1,'4BC,4BB':1,'6CⅡ,10CⅢ':0,'4BB,unknown':1,
           '1-4BB,2-4BC':1,'1-10CⅡCP':1,'1-8CⅢCP':1}
    count=0
    for text,expected in cases.items():assert hq_parse(text)[0]==expected;count+=1
    assert np.isnan(hq_parse('unknown')[0]);count+=1
    assert np.isnan(hq_parse('4BC,unknown')[0]);count+=1
    for text,expected in [('未见肌瘤及息肉',0),('无宫腔积液',0),('除外子宫肌瘤',0),
                          ('子宫肌瘤已除外',0),('未见肌瘤，但见内膜息肉',1),
                          ('未见肌瘤，腺肌症',1),('不除外腺肌症',1),('无肌瘤及宫腔积液',0),
                          ('子宫肌瘤；未见宫腔积液',1),('肌瘤未见明显增大',1),
                          ('无回声区考虑巧克力囊肿',1)]:
        assert pathology([text])[0]==expected;count+=1
    # DeLong variance and pairing identity.
    y=np.array([0,0,0,1,1,1]);p=np.array([.1,.5,.7,.4,.6,.9])
    assert delong(y,p,p)['p']==1.;count+=1
    assert abs(delong(y,p,p)['base_AUC']-a.roc_auc_score(y,p))<1e-12;count+=1
    return {'status':'PASS','checks':count}


def load(features,spec,clinical_excel,dedup_override=None):
    paths={'features':Path(features),'spec':Path(spec),'clinical':Path(clinical_excel)}
    before={k:a.sha(v) for k,v in paths.items()}
    if before!=EXPECTED:raise ValueError('Frozen stage A hash gate failed')
    spec=json.loads(paths['spec'].read_text(encoding='utf-8-sig'))
    assert set(a.MAIN)<=set(spec['primary_measurements'])
    old=a.FIELD_MAP.copy()
    a.FIELD_MAP.update(SCAN)
    rows,origin=a.read_selected_xlsx(paths['clinical'])
    a.FIELD_MAP.clear();a.FIELD_MAP.update(old)
    extras=[];seen=set();formats=Counter();unknowns=Counter()
    lesions=Counter();negations=Counter();uncertainties=Counter();nonempty=Counter()
    for row in rows:
        if row['case_id'] in seen:continue
        seen.add(row['case_id'])
        hq,unknown=hq_parse(row['embryo']);unknowns.update(unknown)
        # Embryo formats restricted to a literal grade-only alphabet.
        emb=unicodedata.normalize('NFKC',row['embryo']).strip()
        if re.fullmatch(r'[0-9ABCPIV早囊胚级,，、/;；+＋\s-]*',emb,re.I):formats[emb or '<blank>']+=1
        else:formats['<unmatched-redacted>']+=1
        texts=[row[v] for v in SCAN.values()]
        indicator,found,neg,uncertain=pathology(texts)
        lesions.update(found);negations.update(neg);uncertainties.update(uncertain)
        for k,v in SCAN.items():nonempty[k]+=bool(row[v].strip())
        extras.append({'case_id':row['case_id'],HQ:hq,PATH:indicator,
                       '_lesions':found,'_negations':neg,'_uncertain':uncertain,
                       '_scan_empty':not any(t.strip() for t in texts)})
    clinical,audit=a.prepare_clinical(rows,origin,dedup_override)
    features=pd.read_csv(paths['features'],usecols=['case_id','a0_status']+a.MAIN,dtype={'case_id':str})
    assert len(features)==273 and features['case_id'].is_unique
    assert set(clinical.case_id)==set(features.case_id)
    frame=clinical.merge(features,on='case_id',validate='one_to_one').merge(pd.DataFrame(extras),on='case_id',validate='one_to_one')
    primary,_,_=a.cohorts(frame)
    assert len(primary)==239 and primary.clinical_pregnancy.sum()==154 and primary.patient_uid.is_unique
    audit_new={'unique_exams':273,'raw_rows':audit['raw_rows'],'primary_n':239,'success':154,'failure':85,
               'scanned_columns':list(SCAN),'nonempty_text_unique_exams':dict(nonempty),
               'embryo_formats_unique_exams':dict(formats),'unmatched_token_shapes_unique_exams':dict(unknowns),
               'hq_observed_unique_exams':int(frame[HQ].notna().sum()),'hq_missing_unique_exams':int(frame[HQ].isna().sum()),
               'hq_observed_primary':int(primary[HQ].notna().sum()),'hq_missing_primary':int(primary[HQ].isna().sum()),
               'lesions_unique_exams':dict(lesions),'negated_unique_exams':dict(negations),'uncertain_unique_exams':dict(uncertainties),
               'lesions_primary':dict(Counter(t for v in primary['_lesions'] for t in v)),
               'negated_primary':dict(Counter(t for v in primary['_negations'] for t in v)),
               'uncertain_primary':dict(Counter(t for v in primary['_uncertain'] for t in v)),
               'all_scan_text_empty_primary':int(primary['_scan_empty'].sum())}
    # Empty text is no documented keyword, never a clinically verified absence.
    return primary,paths,before,audit_new


def clinical_univariate(frame):
    uni=a.univariate(frame,[HQ,PATH]);groups=[]
    for col in [HQ,PATH]:
        d=frame[[col,'clinical_pregnancy']].dropna()
        table=np.array([[sum((d[col]==v)&(d.clinical_pregnancy==y)) for y in [1,0]] for v in [1,0]])
        uni.loc[uni.feature==col,'Fisher_p']=fisher_exact(table).pvalue
        for v in [0,1]:
            part=d.loc[d[col].eq(v)];s=int(part.clinical_pregnancy.sum())
            groups.append(dict(feature=col,value=v,n=len(part),success=s,failure=len(part)-s,pregnancy_rate=s/len(part) if len(part) else np.nan))
    return uni,pd.DataFrame(groups)


def subgroup(frame):
    masks={'Primary':np.ones(len(frame),bool),'HQ':frame[HQ].eq(1),
           'HQ+NoPathology':frame[HQ].eq(1)&frame[PATH].eq(0),
           'PureBlastocyst+HQ':frame[HQ].eq(1)&frame.embryo_group.eq('blastocyst')}
    tables=[];counts=[]
    for name,mask in masks.items():
        d=frame.loc[mask];t=a.univariate(d,a.MAIN);t.insert(0,'subgroup',name);tables.append(t)
        counts.append(dict(subgroup=name,n=len(d),success=int(d.clinical_pregnancy.sum()),failure=int(len(d)-d.clinical_pregnancy.sum())))
    return pd.concat(tables,ignore_index=True),pd.DataFrame(counts)


def regression(frame):
    rows=[]
    for feat in a.MAIN:
        for interaction in [False,True]:
            adjust=a.CORE4+[HQ,PATH]+([] if interaction else ['days_before_transfer'])
            d=frame[['clinical_pregnancy',feat]+adjust].dropna();y=d.clinical_pregnancy
            scale=d[feat].std(ddof=1);x=d[adjust].copy();x['z']=(d[feat]-d[feat].mean())/scale
            if interaction:x['z_stage']=x.z*x.is_blastocyst
            x=sm.add_constant(x,has_constant='add')
            row=dict(feature=feat,model='interaction' if interaction else 'adjusted',n=len(d),success=int(y.sum()),failure=int(len(d)-y.sum()),feature_SD=scale,status='not_estimable')
            if not scale>0 or np.linalg.matrix_rank(x)!=x.shape[1]:
                row['status']='rank_deficient_or_constant';rows.append(row);continue
            try:
                with warnings.catch_warnings(record=True) as noted:
                    warnings.simplefilter('always');fit=sm.Logit(y,x).fit(disp=False,maxiter=200)
                row['warning_count']=len(noted)
                if not fit.mle_retvals['converged']:row['status']='nonconverged'
                else:
                    row['status']='estimated'
                    for label,stage in [('cleavage',0),('blastocyst',1)] if interaction else [('dynamic',0)]:
                        contrast=np.zeros(len(fit.params));contrast[fit.params.index.get_loc('z')]=1
                        if stage:contrast[fit.params.index.get_loc('z_stage')]=1
                        beta=float(contrast@fit.params);se=float(np.sqrt(contrast@fit.cov_params()@contrast))
                        row.update({label+'_aOR':np.exp(beta),label+'_low':np.exp(beta-1.96*se),label+'_high':np.exp(beta+1.96*se),label+'_p':2*norm.sf(abs(beta/se))})
                    if interaction:row['interaction_p']=float(fit.pvalues['z_stage'])
            except (np.linalg.LinAlgError,PerfectSeparationError):row['status']='singular_or_separated'
            rows.append(row)
    return pd.DataFrame(rows)


def delong(y,p,q):
    """Paired DeLong covariance from tie-aware positive/negative placements."""
    placements=[];aucs=[]
    for score in [p,q]:
        pos=score[y==1];neg=score[y==0]
        kernel=(pos[:,None]>neg).astype(float)+.5*(pos[:,None]==neg)
        placements.append((kernel.mean(1),kernel.mean(0)));aucs.append(kernel.mean())
    cov=np.cov(np.array([v[0] for v in placements]),ddof=1)/sum(y==1)+np.cov(np.array([v[1] for v in placements]),ddof=1)/sum(y==0)
    variance=cov[0,0]+cov[1,1]-2*cov[0,1];diff=aucs[1]-aucs[0]
    pvalue=2*norm.sf(abs(diff)/np.sqrt(variance)) if variance>1e-15 else 1. if abs(diff)<1e-12 else np.nan
    return dict(base_AUC=aucs[0],extended_AUC=aucs[1],delta_AUC=diff,p=pvalue,variance=variance)


def predict(train,test,cols,model,policy,interaction):
    x=train[cols].to_numpy(float);v=test[cols].to_numpy(float);y=train.clinical_pregnancy.to_numpy(int)
    if np.isnan(x).all(axis=0).any():raise ValueError('Entire prescribed column absent in training fold')
    if policy=='Full-239' and model!='Shallow_HGB':
        imputer=SimpleImputer(strategy='median');x=imputer.fit_transform(x);v=imputer.transform(v)
    if interaction:
        stage=cols.index('is_blastocyst');extra=[];extra_test=[]
        for feature in ['record_MSE_time_equal','anterior_ER_mean_paired']:
            j=cols.index(feature);mean=np.nanmean(x[:,j]);sd=np.nanstd(x[:,j])
            if not sd>0:raise ValueError('Constant prescribed interaction feature')
            extra.append(x[:,stage]*(x[:,j]-mean)/sd);extra_test.append(v[:,stage]*(v[:,j]-mean)/sd)
        x=np.column_stack([x]+extra);v=np.column_stack([v]+extra_test)
    if model=='Shallow_HGB':
        fitted=HistGradientBoostingClassifier(max_depth=2,min_samples_leaf=15,learning_rate=.05,max_iter=100,random_state=a.SEED)
        fitted.fit(x,y,sample_weight=compute_sample_weight('balanced',y))
    else:
        scaler=StandardScaler();x=scaler.fit_transform(x);v=scaler.transform(v)
        fitted=LogisticRegression(C=.1 if model.endswith('C0.1') else 1.,class_weight='balanced',max_iter=1000,random_state=a.SEED)
        fitted.fit(x,y)
    return fitted.predict_proba(v)[:,1]


def run_cv(frame):
    common=frame[CORE7+a.MAIN].notna().all(axis=1)
    summaries=[];repeated=[];calibration=[];comparisons=[];dca=[]
    for policy in ['Complete-Case','Full-239']:
        d=frame.loc[common].copy() if policy=='Complete-Case' else frame.copy()
        y=d.clinical_pregnancy.to_numpy(int)
        assert min(sum(y==0),sum(y==1))>=5
        splits=list(RepeatedStratifiedKFold(n_splits=5,n_repeats=20,random_state=a.SEED).split(np.zeros(len(d)),y))
        first={}
        for model in MODELS:
            for name,cols in SETS.items():
                probs=np.full((20,len(d)),np.nan);fold_metrics=np.empty((20,5,4));warns=0
                for number,(tr,te) in enumerate(splits):
                    with warnings.catch_warnings(record=True) as noted:
                        warnings.simplefilter('always')
                        p=predict(d.iloc[tr],d.iloc[te],cols,model,policy,name.endswith('I2'))
                    warns+=len(noted);r,f=divmod(number,5);probs[r,te]=p;fold_metrics[r,f]=a.metrics(y[te],p)
                assert np.isfinite(probs).all()
                first[(model,name)]=probs[0].copy()
                row=dict(population=policy,model=model,feature_set=name,n=len(d),success=int(y.sum()),failure=int(len(d)-y.sum()),own_set_complete_n=int(frame[cols].notna().all(axis=1).sum()),fit_warning_count=warns)
                for i,metric in enumerate(a.METRICS):
                    vals=fold_metrics[:,:,i].mean(1)
                    row.update({metric+'_mean':vals.mean(),metric+'_SD':vals.std(ddof=1),metric+'_median':np.median(vals),metric+'_min':vals.min(),metric+'_max':vals.max()})
                for r in range(20):
                    repeated.append(dict(population=policy,model=model,feature_set=name,repeat=r+1,**dict(zip(a.METRICS,a.metrics(y,probs[r]))),**{'fold_mean_'+k:v for k,v in zip(a.METRICS,fold_metrics[r].mean(0))}))
                summaries.append(row)
                p=probs[0];lp=logit(np.clip(p,1e-8,1-1e-8))
                fit=sm.GLM(y,sm.add_constant(lp),family=sm.families.Binomial()).fit()
                offset_fit=sm.GLM(y,np.ones((len(y),1)),offset=lp,family=sm.families.Binomial()).fit()
                calibration.append(dict(population=policy,model=model,feature_set=name,n=len(d),OOF_AUC=a.roc_auc_score(y,p),Brier=a.brier_score_loss(y,p),calibration_intercept=fit.params[0],calibration_slope=fit.params[1],intercept_slope1=offset_fit.params[0]))
                for threshold in [.5,.6,.7]:
                    predicted=p>=threshold;tp=sum(predicted&(y==1));fp=sum(predicted&(y==0));prev=y.mean()
                    dca.append(dict(population=policy,model=model,feature_set=name,threshold=threshold,n=len(d),net_benefit=(tp-fp*threshold/(1-threshold))/len(d),treat_all=prev-(1-prev)*threshold/(1-threshold),treat_none=0.))
                print(f'CV {policy} {model} {name}: completed',flush=True)
            for extension in ['C_Core7+D6','C_Core7+D6+I2']:
                comparisons.append(dict(population=policy,model=model,base='C_Core7',extension=extension,n=len(d),**delong(y,first[(model,'C_Core7')],first[(model,extension)])))
    return [pd.DataFrame(t) for t in [summaries,repeated,calibration,comparisons,dca]]


def table(df,columns=None):
    d=df if columns is None else df[columns]
    return a.md_table(list(d.columns),[[a.number(v) if isinstance(v,(int,float,np.number)) else str(v) for v in row] for row in d.itertuples(index=False,name=None)])


def report(meta,tables):
    audit=meta['clinical_audit'];lines=['# 阶段 A：优质胚胎、器质性病变与胚胎期别交互分析','',
      '固定主队列：239 人，154 成功 / 85 失败。直接复用阶段 A 的原周期临床妊娠口径、指定重复检查去重、显式重复患者合并及最早合格周期选择；新增变量缺失不删除主队列。',
      '', '## 输入隔离与核验','',
      '仅精确打开指定冻结 CSV、SPEC 与阶段 A 同一桌面临床工作簿；未扫描特征提取目录或任何 R2 目录，未读取 R2 数据/频率，未调用 Git 扫描。未改既有阶段 A 输出，未 commit/push。新增脚本和汇总产物仅在独立 02 目录。',
      '', '以下 SHA-256 在分析前后完全一致（并与阶段 A 已记录哈希一致）：','']
    lines+=['- '+k+': `'+v+'`' for k,v in meta['input_sha256_before'].items()]
    lines+=['','## 临床变量解析与文献边界','',
      '优胚按本次预设编码：3–6 期且 ICM/TE 均 A/B（包括 4BB）；含 C 或早囊为 0；CP 或 ≥7 细胞且 I/II 级为 1，III 级或 <7 细胞为 0。多胚至少一枚阳性为 1；全已知阴性才为 0；否则 NaN。Unicode 罗马数字先规范化。',
      '', '文献：[Gardner 分级说明（ASRM）](https://www.asrm.org/asrm-academy/asrm-academy-on-the-go/embryo-data-grading--evaluation/grading-scales/)；[2022 中国专家共识原文](https://basecare.cn/assets/literature/embryology/人类卵裂期胚胎及囊胚形态学评价中国专家共识.pdf)；[共识英文版](https://pmc.ncbi.nlm.nih.gov/articles/PMC10228470/)。这是基于现有简写的预设代理变量；临床表无完整碎片率、时间点及细胞形态，CP=1 与笼统 I/II 编码不能视为重新完成全部共识形态学评价。',
      '',f'273 个去重检查：优胚可判定 {audit["hq_observed_unique_exams"]}，缺失 {audit["hq_missing_unique_exams"]}；主队列可判定 {audit["hq_observed_primary"]}，缺失 {audit["hq_missing_primary"]}。',
      '', '胚胎格式汇总（只显示等级格式，无身份）：','',table(pd.DataFrame([{'format':k,'n':v} for k,v in audit['embryo_formats_unique_exams'].items()])),
      '', '未匹配 token 脱敏形状：`'+json.dumps(audit['unmatched_token_shapes_unique_exams'],ensure_ascii=False)+'`。',
      '', '病变扫描列：'+ '、'.join(audit['scanned_columns'])+'。扫描所有指定关键词，按同子句否定范围过滤；“不除外/考虑”保留命中并另计不确定性。0 表示无肯定关键词记录，并不保证临床排除病变；病史及已治疗状态仍可能命中。本预设复合指标包含输卵管积水、内异症等子宫外病变。',
      '', '仅去除胚胎序号前缀；带 CP 后缀的细胞等级按显式 CP 记录应用 CP=1 规则。CPC 不擅自扩展为 CP：共 3 个未匹配 token，其中另有明确优胚者仍可判为 1，其余保留 NaN。两条空胚胎记录也保留 NaN。',
      '', '病变分项（可重叠；否定及不确定命中另列）：','']
    lesion_table=pd.DataFrame([dict(category=k,unique_exam_positive=audit['lesions_unique_exams'].get(k,0),primary_positive=audit['lesions_primary'].get(k,0),primary_negated=audit['negated_primary'].get(k,0),primary_uncertain=audit['uncertain_primary'].get(k,0)) for k in TERMS])
    lines += [table(lesion_table),'','## 新增临床变量单变量关联','',table(tables['clinical_group_rates.csv']), '',
      table(tables['clinical_univariate.csv'],['feature','n','n1','n0','Fisher_p','p','raw_AUC','raw_AUC_CI_low','raw_AUC_CI_high','direction']),
      '', 'p 列为双侧 Mann–Whitney；Fisher_p 为双侧 Fisher。raw AUC 不翻转：>0.5 表示值越大越倾向成功，<0.5 表示反向；95% CI 为按结局分层的 2000 次 bootstrap。',
      '', '## 四个固定人群的六项主动态','',table(tables['subgroup_counts.csv']),'',
      table(tables['subgroup_dynamic.csv'],['subgroup','feature','n','n1','n0','success_P50','failure_P50','p','raw_AUC','raw_AUC_CI_low','raw_AUC_CI_high','direction']),
      '', '各特征仅用自身有观测者，未补零；中位数分别为成功/失败。各人群并非独立检验；六项 BH q 值与四分位数另见 CSV。',
      '', '## 扩展调整与期别交互','',
      '逐特征完整观测，按该模型样本 SD（ddof=1）标准化。扩展模型调整年龄、囊胚、枚数、内膜厚度、优胚、病变、移植前天数。交互模型按预设不含移植前天数，使用 z×is_blastocyst，囊胚效应为 z 与交互系数之和，CI 使用完整协方差。阶段 A 的 is_blastocyst=1 含混合移植，因此交互模型“囊胚”是含囊胚移植，纯囊胚亚组另按 embryo_group 限定。','']
    reg=tables['adjusted_and_interaction.csv']
    lines += [table(reg.loc[reg.model.eq('adjusted')],['feature','n','success','failure','status','dynamic_aOR','dynamic_low','dynamic_high','dynamic_p']), '',
      table(reg.loc[reg.model.eq('interaction')],['feature','n','success','failure','status','interaction_p','cleavage_aOR','cleavage_low','cleavage_high','blastocyst_aOR','blastocyst_low','blastocyst_high']),
      '', '均为 Wald 双侧 p 和 95% CI；未挑特征、调参数、筛除异常值或使用惩罚模型替代失败推断；不可估计模型明确记录状态。',
      '', '## 固定分类器：5 折 × 20 次重复','',
      '沿用阶段 A 种子 20261130、分层重复切分与参数。LogReg L2 C=1.0/0.1，class_weight=balanced，max_iter=1000；HGB depth=2、leaf=15、learning_rate=0.05、100 iterations，训练样本按类别平衡加权。无调参。',
      '', 'C_Core4=年龄/囊胚/枚数/内膜厚度；C_Core7 再加优胚/病变/移植前天数；D6 为冻结六项；I2 仅含囊胚×MSE、囊胚×anterior_ER。交互在训练折完成缺失处理及动态标准化后构建，测试折仅应用训练折参数；所有尺度/中位数均不接触测试折。',
      '', 'Complete-Case 为 Core7+D6 共同完整病例，四组使用同一人群同一折，完全不插补。Full-239 保留全部 239：LogReg 仅训练折中位数插补，HGB 原生处理 NaN；均无缺失补 0。own_set_complete_n 提供各组自身实测完整数。',
      '', '下表为各重复内五折指标均值的 Mean±SD；完整 median/min/max 和每次重复的 pooled OOF 指标见 CSV。重复间相关，SD 不是独立重复实验或置信区间。','']
    cv=tables['cv_summary.csv'].copy()
    for metric in a.METRICS:cv[metric]=[a.number(m)+' ± '+a.number(s) for m,s in zip(cv[metric+'_mean'],cv[metric+'_SD'])]
    lines += [table(cv,['population','model','feature_set','n','success','failure','own_set_complete_n']+a.METRICS),
      '', '## 第一次标准五折的配对 OOF 评估','',
      '将第一次五折的 held-out 预测按原行位拼接；不平均 20 次预测、不取最佳重复。各对照具有相同患者与相同折。DeLong 对并列值计 0.5，使用配对正/负 placement 协方差。CV 训练集重叠使 DeLong p 仅为内部探索性近似，不能等同独立验证集检验。', '',table(tables['paired_delong.csv']),
      '', '校准截距/斜率：联合拟合 y~1+logit(p)，理想值为 0/1；intercept_slope1 为固定斜率 1 的校准整体偏移。校准拟合仅评估，未用于重校准预测。类别平衡训练可能影响绝对风险。','',table(tables['first_oof_calibration.csv']),
      '', 'DCA：NB=TP/N−FP/N×t/(1−t)，结局为临床妊娠成功；t=0.5/0.6/0.7 的阈值固定。缺少明确干预及收益/代价定义，以下仅为数学上的探索性净获益，不能直接转作临床决策建议。','',table(tables['first_oof_dca.csv']),
      '', '## 验收与解释限制','',
      f'最小自检：{meta["selftest"]["status"]}，{meta["selftest"]["checks"]} 项（含 4BB=1、4BC=0、CP=1、12CⅡ=1、10CⅢ=0、多胚及病变否定过滤）。输入前后 SHA-256 不变：PASS。',
      '', '主队列无删减；完整病例及亚组分析分母明确。推断检验数量较多，新增临床、亚组、扩展调整与交互 p 为未校正探索性 p；不以单个 p 值判有效/无效。缺失机制、文本病变误分类、优胚代理定义、分层小样本及完全病例选择均影响解释；所有结果属于同一开发队列的观察性内部分析，未进行独立临床验证。',
      '', '未输出姓名、拼音、实名路径、检查编号、逐例数据或 OOF 概率。输出仅汇总 CSV、审计 JSON 和本报告。', '',f'分析耗时 {meta["elapsed_seconds"]:.1f} 秒。','']
    return '\n'.join(lines)


def main():
    global OUT
    args=a.parse_analysis_arguments(__doc__)
    OUT=args.out_dir
    started=time.monotonic()
    if OUT.exists():raise FileExistsError('Refusing to overwrite existing output directory')
    tests=selftest();frame,paths,before,audit=load(args.features,args.spec,args.clinical_excel,a.read_dedup_override(args.dedup_override))
    print(json.dumps({'cohort_n':len(frame),'success':int(frame.clinical_pregnancy.sum()),'selftest':tests,'parse_audit':audit},ensure_ascii=False),flush=True)
    uni,rates=clinical_univariate(frame);sub,counts=subgroup(frame);reg=regression(frame)
    cv,rep,cal,pair,dca=run_cv(frame)
    after={k:a.sha(v) for k,v in paths.items()}
    assert before==after
    meta=dict(input_sha256_before=before,input_sha256_after=after,input_hash_unchanged=True,clinical_audit=audit,selftest=tests,
              seed=a.SEED,folds=5,repeats=20,bootstraps=2000,background_R2_inputs_used=False,
              fixed_feature_sets=SETS,
              fixed_model_parameters={'L2_LogReg':{'C':1.,'class_weight':'balanced','max_iter':1000},
                                      'L2_LogReg_C0.1':{'C':.1,'class_weight':'balanced','max_iter':1000},
                                      'Shallow_HGB':{'max_depth':2,'min_samples_leaf':15,'learning_rate':.05,'max_iter':100,'sample_weight':'balanced'}},
              preprocessing={'complete_case':'common Core7+D6 observed rows; no imputation',
                             'full_logistic':'training median imputation then training scale',
                             'full_hgb':'native NaN',
                             'interaction':'stage times training-standardized MSE/anterior_ER; after imputation if applicable'},
              elapsed_seconds=time.monotonic()-started,source_sha256=a.sha(Path(__file__)))
    completeness=pd.DataFrame([dict(feature=c,n=239,observed=int(frame[c].notna().sum()),missing=int(frame[c].isna().sum())) for c in CORE7+a.MAIN])
    tables={'clinical_univariate.csv':uni,'clinical_group_rates.csv':rates,'subgroup_dynamic.csv':sub,
            'subgroup_counts.csv':counts,'adjusted_and_interaction.csv':reg,'cv_summary.csv':cv,
            'cv_repeat_metrics.csv':rep,'first_oof_calibration.csv':cal,'paired_delong.csv':pair,
            'first_oof_dca.csv':dca,'data_completeness.csv':completeness}
    document=report(meta,tables)
    assert not re.search(r'(?<![A-Za-z])[A-Za-z]:[\\/]',document)
    OUT.mkdir(parents=True,exist_ok=False)
    for name,t in tables.items():a.write_table(OUT/name,t)
    with (OUT/'STAGE_A_HQ_EMBRYO_REPORT.md').open('x',encoding='utf-8') as f:f.write(document)
    meta['output_sha256']={name:a.sha(OUT/name) for name in list(tables)+['STAGE_A_HQ_EMBRYO_REPORT.md']}
    with (OUT/'ANALYSIS_AUDIT.json').open('x',encoding='utf-8') as f:json.dump(a.clean(meta),f,ensure_ascii=False,indent=2,allow_nan=False)
    assert before=={k:a.sha(v) for k,v in paths.items()}
    print(document,flush=True)


if __name__=='__main__':
    # Preserve failure exit status while preventing traceback filenames or
    # exception values from exposing absolute paths or private input content.
    sys.excepthook=lambda kind,value,trace:print('FAILED: '+kind.__name__,file=sys.stderr)
    main()
