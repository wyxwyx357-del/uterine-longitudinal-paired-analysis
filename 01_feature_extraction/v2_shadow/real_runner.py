"""26-cache perturbation study. Workers never open or track real video frames."""
import sys,json,time,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from v2_shadow.common import ROOT,load_npz,save,digest,v1_features,compute_spacetime
from v2_shadow.features import evaluate
from v2_shadow.perturbations import jitter,dropped_sections,drop_maps,crop
from v2_shadow.protocol import SEEDS,JITTER_PX
OUT=ROOT/'01_feature_extraction/outputs/v2_shadow_20261130'

def process(record,thresholds,expected):
    destination=OUT/'real_metrics'/f'{record["ordinal"]:03d}.json'
    if destination.is_file():return record['ordinal']
    if record['status']!='evaluable':
        save(destination,dict(ordinal=record['ordinal'],status='missing_upstream_input',values={},perturbations=[]))
        return record['ordinal']
    before={record[k]:digest(record[k]) for k in ('maps','tracks','grid')}
    assert all(value==expected[path] for path,value in before.items()),'Original NPZ changed before study'
    maps=load_npz(record['maps']);tracks=load_npz(record['tracks']);grid=load_npz(record['grid'])
    # Also check that cached spacetime belongs to this same-directory track/layout pair.
    rebuilt=compute_spacetime(tracks,grid,interval_s=2.)
    for key in ('A','epsilon','s','interval_center_s'):
        np.testing.assert_allclose(rebuilt[key],maps[key],rtol=1e-10,atol=1e-12,equal_nan=True)
    np.testing.assert_array_equal(rebuilt['valid_mask'],maps['valid_mask'])
    values,support=evaluate(maps,tracks,grid,thresholds);values.update(v1_features(maps))
    for key,ref in record['baseline'].items():
        ref=np.nan if ref is None else float(ref)
        assert (np.isnan(ref) and np.isnan(values[key])) or np.isclose(ref,values[key],rtol=1e-9,atol=1e-12),'Frozen V1 baseline does not reproduce'
    perturb=[]
    def observe(kind,seed,tr,mp,drop=(),unique=True):
        val,sup=evaluate(mp,tr,grid,thresholds,dropped=drop);val.update(v1_features(mp))
        perturb.append(dict(kind=kind,seed=seed,unique_realization=unique,values=val,support=sup))
    for kind in ('trim_both_10pct','start_plus_5s','end_minus_5s','truncate_30s_aux'):
        tr,mp=crop(tracks,maps,kind);observe(kind,SEEDS[0],tr,mp)
    if record['stress_complete']:
        for count in (1,2,3):
            for seed in SEEDS:
                ids=dropped_sections(maps,count,'random',seed,record['ordinal']);mp=drop_maps(maps,ids)
                observe(f'drop_random_{count}',seed,tracks,mp,drop=ids)
            for end in ('cervix','fundus'):
                ids=dropped_sections(maps,count,end,SEEDS[0],record['ordinal']);mp=drop_maps(maps,ids)
                observe(f'drop_{end}_{count}',SEEDS[0],tracks,mp,drop=ids)
    for level in JITTER_PX:
        for seed in SEEDS:
            tr=jitter(tracks,level,seed,record['ordinal']);mp=compute_spacetime(tr,grid,interval_s=2.)
            observe(f'jitter_{level:g}px',seed,tr,mp)
    assert all(digest(path)==sha for path,sha in before.items()),'Original NPZ changed during study'
    save(destination,dict(ordinal=record['ordinal'],status='evaluable',values=values,support=support,
                          effective_observation_seconds=record['effective_observation_seconds'],
                          mean_v1_amplitude=record['mean_v1_amplitude'],stress_complete=record['stress_complete'],
                          baseline_V1_reproduced=True,original_NPZ_SHA256_unchanged=True,perturbations=perturb))
    return record['ordinal']

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=2);args=parser.parse_args()
    records=json.loads((OUT/'records_local.json').read_text(encoding='utf-8'))
    thresholds=json.loads((OUT/'fixed_thresholds.json').read_text(encoding='utf-8'))['thresholds']
    expected=json.loads((OUT/'integrity_before_local.json').read_text(encoding='utf-8'))['input_npz_sha256']
    begin=time.monotonic();done=0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        pending=[executor.submit(process,r,thresholds,expected) for r in records]
        for future in as_completed(pending):
            future.result();done+=1
            print(f'REAL_CACHE {done}/40 elapsed_s={time.monotonic()-begin:.1f}',flush=True)
            save(OUT/'real_progress.json',dict(completed=done,total=40,evaluable=26,elapsed_seconds=time.monotonic()-begin))
    save(OUT/'real_complete.json',dict(total=40,evaluable=26,missing_upstream_input=14,elapsed_seconds=time.monotonic()-begin,outcomes_read=False,real_video_frames_read=0))

if __name__=='__main__':main()
