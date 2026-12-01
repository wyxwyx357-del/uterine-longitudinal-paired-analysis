"""Uniformly verify unchanged feature values and retain zero-activity support.

Pearson can be undefined on a static signal while its common observation time
and measured activity remain defined. This repair only refreshes diagnostics;
it never rewrites feature values, thresholds, original NPZs or V1 results.
"""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from v2_shadow.common import ROOT,save,load_npz,compute_spacetime
from v2_shadow.features import evaluate
from v2_shadow.synthetic_runner import unpack
from v2_shadow.perturbations import crop,jitter,dropped_sections,drop_maps
OUT=ROOT/'01_feature_extraction/outputs/v2_shadow_20261130'

def verify(values,stored):
    maximum=0.
    for key,value in values.items():
        old=stored[key];old=np.nan if old is None else old
        assert (np.isnan(value) and np.isnan(old)) or np.isclose(value,old,rtol=1e-12,atol=1e-14),'Feature value changed while refreshing support diagnostics'
        if np.isfinite([old,value]).all():maximum=max(maximum,abs(old-value))
    return maximum

def real_job(record,thresholds):
    if record['status']!='evaluable':return 0.
    path=OUT/'real_metrics'/f'{record["ordinal"]:03d}.json';stored=json.loads(path.read_text(encoding='utf-8'))
    if stored.get('support_revision')==2:return stored['support_refresh_max_value_difference']
    maps=load_npz(record['maps']);tracks=load_npz(record['tracks']);grid=load_npz(record['grid'])
    values,support=evaluate(maps,tracks,grid,thresholds);maximum=verify(values,stored['values']);stored['support']=support
    for row in stored['perturbations']:
        kind=row['kind'];seed=row['seed'];drop=()
        if kind.startswith('jitter_'):
            level=float(kind.split('_')[1].removesuffix('px'));tr=jitter(tracks,level,seed,record['ordinal']);mp=compute_spacetime(tr,grid,interval_s=2.)
        elif kind.startswith('drop_'):
            _,end,count=kind.split('_');drop=dropped_sections(maps,int(count),end,seed,record['ordinal']);tr=tracks;mp=drop_maps(maps,drop)
        else:tr,mp=crop(tracks,maps,kind)
        values,support=evaluate(mp,tr,grid,thresholds,dropped=drop);maximum=max(maximum,verify(values,row['values']));row['support']=support
    stored['support_revision']=2;stored['support_refresh_max_value_difference']=maximum;save(path,stored)
    return maximum

def synthetic_job(path,thresholds):
    stored=json.loads(path.read_text(encoding='utf-8'))
    if stored['spec']['bank']=='calibration':return 0.
    if stored.get('support_revision')==2:return stored['support_refresh_max_value_difference']
    tracks,maps,grid,truth,ref=unpack(OUT/'synthetic_cache'/(path.stem+'.npz'))
    values,support=evaluate(maps,tracks,grid,thresholds);maximum=verify(values,stored['values']);stored['support']=support
    values,support=evaluate(ref,truth,grid,thresholds);maximum=max(maximum,verify(values,stored['reference']));stored['reference_support']=support
    stored['support_revision']=2;stored['support_refresh_max_value_difference']=maximum;save(path,stored)
    return maximum

def null_job(path,thresholds):
    stored=json.loads(path.read_text(encoding='utf-8'))
    if stored.get('support_revision')==2:return stored['support_refresh_max_value_difference']
    index=int(path.stem);tracks,maps,grid,truth,ref=unpack(OUT/'synthetic_cache'/(path.stem+'.npz'));maximum=0.
    for row in stored['perturbations']:
        tr=jitter(tracks,row['jitter_px'],row['seed'],index);mp=compute_spacetime(tr,grid,interval_s=2.)
        values,support=evaluate(mp,tr,grid,thresholds);maximum=max(maximum,verify(values,row['values']));row['support']=support
    stored['support_revision']=2;stored['support_refresh_max_value_difference']=maximum;save(path,stored)
    return maximum

def main():
    assert all((OUT/name).is_file() for name in ['real_complete.json','synthetic_complete.json','null_jitter_complete.json'])
    thresholds=json.loads((OUT/'fixed_thresholds.json').read_text(encoding='utf-8'))['thresholds']
    records=json.loads((OUT/'records_local.json').read_text(encoding='utf-8'));maximum=0.;done=0
    with ProcessPoolExecutor(max_workers=2) as executor:
        futures=[executor.submit(real_job,r,thresholds) for r in records]
        futures += [executor.submit(synthetic_job,p,thresholds) for p in sorted((OUT/'synthetic_metrics').glob('*.json'))]
        futures += [executor.submit(null_job,p,thresholds) for p in sorted((OUT/'null_jitter_metrics').glob('*.json'))]
        for f in as_completed(futures):
            maximum=max(maximum,f.result());done+=1
            if done%20==0:print(f'SUPPORT_DIAGNOSTICS {done}/{len(futures)}',flush=True)
    save(OUT/'support_refresh_complete.json',dict(support_revision=2,all_feature_values_preserved=True,maximum_recomputed_value_difference=maximum,
                                                 continuous_activity_retained_when_Pearson_undefined=True,thresholds_changed=False,V1_modified=False))
    print('SUPPORT_DIAGNOSTICS_COMPLETE',flush=True)

if __name__=='__main__':main()
