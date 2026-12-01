"""Measured synthetic-negative jitter: here, unlike real ATF changes, FPR is known."""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from concurrent.futures import ProcessPoolExecutor,as_completed
from v2_shadow.common import ROOT,save,compute_spacetime,v1_features
from v2_shadow.controls import specifications
from v2_shadow.synthetic_runner import unpack
from v2_shadow.features import evaluate
from v2_shadow.perturbations import jitter
from v2_shadow.protocol import NEGATIVES,JITTER_PX,SEEDS
OUT=ROOT/'01_feature_extraction/outputs/v2_shadow_20261130'

def process(index,spec,thresholds):
    destination=OUT/'null_jitter_metrics'/f'{index:04d}.json'
    if destination.is_file():return index
    tracks,maps,grid,truth,reference=unpack(OUT/'synthetic_cache'/f'{index:04d}.npz')
    rows=[]
    for level in JITTER_PX:
        for seed in SEEDS:
            tr=jitter(tracks,level,seed,index);mp=compute_spacetime(tr,grid,interval_s=2.)
            values,support=evaluate(mp,tr,grid,thresholds);diagnostics={}
            values.update(v1_features(mp,diagnostics=diagnostics))
            rows.append(dict(jitter_px=level,seed=seed,values=values,support=support,v1_diagnostics=diagnostics))
    save(destination,dict(spec=spec,perturbations=rows,negative_truth_geometric_strain=0,
                          jitter='Gaussian corrected-coordinate noise only; all support and segment fields unchanged'))
    return index

def main():
    thresholds=json.loads((OUT/'fixed_thresholds.json').read_text(encoding='utf-8'))['thresholds']
    jobs=[(i,s) for i,s in enumerate(specifications()) if s['bank']=='validation' and s['kind'] in NEGATIVES]
    begin=time.monotonic();done=0
    with ProcessPoolExecutor(max_workers=2) as executor:
        futures=[]
        for index,spec in jobs:
            while not (OUT/'synthetic_metrics'/f'{index:04d}.json').is_file():time.sleep(3)
            futures.append(executor.submit(process,index,spec,thresholds))
        for future in as_completed(futures):
            future.result();done+=1
            print(f'NULL_JITTER {done}/{len(jobs)} elapsed_s={time.monotonic()-begin:.1f}',flush=True)
    save(OUT/'null_jitter_complete.json',dict(negative_datasets=len(jobs),realizations=len(jobs)*30,
                                            elapsed_seconds=time.monotonic()-begin,outcomes_read=False))

if __name__=='__main__':main()
