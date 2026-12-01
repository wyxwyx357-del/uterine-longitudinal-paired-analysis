"""GPU image-warp experiment, then measured-only fixed threshold calibration."""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import cv2
from v2_shadow.common import ROOT,save,load_npz,v1_features,filtered_runs
from v2_shadow.controls import specifications,run_control
from v2_shadow.features import evaluate
from v2_shadow.protocol import THRESHOLD_RULES,S_RANGE

OUT=ROOT/'01_feature_extraction/outputs/v2_shadow_20261130'

def thresholds_from_measured(banks):
    result={};details=[]
    for kind in ('rigid_motion_perfect','rigid_motion_0p25px'):
        selected=[bank for bank in banks if bank['kind']==kind]
        if not selected or any(bank['origin']!='frozen_cuda_measured' for bank in selected):
            raise ValueError('Noise calibration requires measured frozen-CUDA banks, never truth tracks')
        x=np.concatenate([bank['samples'] for bank in selected]);x=x[np.isfinite(x)]
        if not len(x):raise ValueError('No finite tracked rigid calibration samples')
        mad=1.4826*np.median(abs(x-np.median(x)));rms=np.sqrt(np.mean(x*x))
        vals=[np.quantile(abs(x),.95),np.quantile(abs(x),.99),np.quantile(abs(x),.995),3*mad,4*mad,3*rms]
        short='rigid_perfect_pose' if kind=='rigid_motion_perfect' else 'rigid_0p25px_residual'
        for rule,value in zip(THRESHOLD_RULES,vals):
            label=short+'__'+rule.replace('.','p');result[label]=float(value)
            details.append(dict(source=short,rule=rule,threshold_s_inverse=float(value),sample_count=len(x),calibration_origin='frozen_cuda_measured',MAD_definition='1.4826 * median absolute deviation of signed A_filt',selected=False))
    return result,details

def pack(path,tracks,maps,grid,truth,reference):
    arrays={}
    for prefix,source in [('tr',tracks),('mp',maps),('gd',grid),('tt',truth),('tp',reference)]:
        for key,value in source.items():arrays[prefix+'__'+key]=np.asarray(value)
    path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**arrays)

def unpack(path):
    a=load_npz(path)
    return tuple({k.split('__',1)[1]:v for k,v in a.items() if k.startswith(prefix+'__')} for prefix in ['tr','mp','gd','tt','tp'])

def main():
    cv2.setNumThreads(2)
    assert cv2.cuda.getCudaEnabledDeviceCount()>=1
    specs=specifications();banks=[];thresholds=None;began=time.monotonic()
    for index,spec in enumerate(specs):
        path=OUT/'synthetic_cache'/f'{index:04d}.npz'
        meta=OUT/'synthetic_metrics'/f'{index:04d}.json'
        if path.is_file():tracks,maps,grid,truth,reference=unpack(path)
        else:
            tracks,maps,grid,truth,reference=run_control(spec)
            pack(path,tracks,maps,grid,truth,reference)
        if spec['bank']=='calibration':
            af=filtered_runs(maps['A'],maps['valid_mask'],maps['interval_center_s'])
            ids=(maps['s']>=S_RANGE[0])&(maps['s']<=S_RANGE[1])
            banks.append(dict(kind=spec['kind'],origin='frozen_cuda_measured',samples=af[:,:,ids].ravel()))
            save(meta,dict(spec=spec,origin='frozen_cuda_measured',target_valid_fraction=float(tracks['target_valid'].mean())))
        else:
            if thresholds is None:
                thresholds,details=thresholds_from_measured(banks)
                save(OUT/'fixed_thresholds.json',dict(thresholds=thresholds,details=details,automatically_selected=False,calibration_validation_textures_disjoint=True))
            if not meta.is_file():
                value,support=evaluate(maps,tracks,grid,thresholds)
                ref,reference_support=evaluate(reference,truth,grid,thresholds)
                value.update(v1_features(maps));ref.update(v1_features(reference,include_m1=False))
                good=tracks['target_valid']&np.isfinite(tracks['corrected']).all(2)
                error=np.linalg.norm(tracks['corrected']-truth['corrected'],axis=2)
                save(meta,dict(spec=spec,values=value,reference=ref,support=support,reference_support=reference_support,
                               origin='frozen_cuda_measured',target_valid_fraction=float(good.mean()),
                               point_error_p95_px=float(np.quantile(error[good],.95)) if good.any() else np.nan))
        print(f'SYNTHETIC {index+1}/{len(specs)} {spec["bank"]} {spec["kind"]} elapsed_s={time.monotonic()-began:.1f}',flush=True)
        save(OUT/'synthetic_progress.json',dict(completed=index+1,total=len(specs),elapsed_seconds=time.monotonic()-began))
    save(OUT/'synthetic_complete.json',dict(completed=len(specs),elapsed_seconds=time.monotonic()-began,outcomes_read=False))

if __name__=='__main__':main()
