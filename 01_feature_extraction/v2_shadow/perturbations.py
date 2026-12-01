"""Deterministic in-memory perturbations; no original artifact is writable."""
import numpy as np
from .features import S_RANGE

def jitter(tracks,sd,seed,ordinal):
    rng=np.random.default_rng(np.random.SeedSequence([seed,ordinal]))
    result=dict(tracks);result['corrected']=np.array(tracks['corrected'],dtype=float,copy=True)
    result['corrected']+=rng.normal(0,sd,result['corrected'].shape)
    return result

def dropped_sections(maps,count,kind,seed,ordinal):
    ids=np.flatnonzero((maps['s']>=S_RANGE[0])&(maps['s']<=S_RANGE[1]))
    if count>=len(ids):raise ValueError('Cannot drop the full requested region')
    if kind=='cervix':return ids[:count]
    if kind=='fundus':return ids[-count:]
    rng=np.random.default_rng(np.random.SeedSequence([seed,ordinal]))
    return np.sort(rng.choice(ids,count,replace=False))

def drop_maps(maps,indices):
    result=dict(maps)
    for key in ('A','epsilon','valid_mask'):
        result[key]=np.array(maps[key],copy=True)
        result[key][:,:,indices]=False if key=='valid_mask' else np.nan
    return result

def crop(tracks,maps,kind):
    t=tracks['time_s'];lo=float(t[0]);hi=float(t[-1]);length=hi-lo
    if kind=='trim_both_10pct':lo+=.1*length;hi-=.1*length
    elif kind=='start_plus_5s':lo+=5
    elif kind=='end_minus_5s':hi-=5
    elif kind=='truncate_30s_aux':hi=min(hi,lo+30)
    else:raise ValueError('Unknown temporal perturbation')
    select=(t>=lo)&(t<=hi)
    time_keys={'corrected','positions','target_valid','step_valid','segment_id','pose_epoch','pose_valid','time_s','frame_indices','poses','target_ncc','target_fb','reject_reason','reanchor','recovery_attempted'}
    tr={k:(np.asarray(v)[select].copy() if k in time_keys else v) for k,v in tracks.items()}
    selectmap=(maps['interval_start_s']>=lo)&(maps['interval_end_s']<=hi)
    map_keys={'A','epsilon','valid_mask','interval_start_s','interval_end_s','interval_center_s','interval_dt_s'}
    mp={k:(np.asarray(v)[selectmap].copy() if k in map_keys else v) for k,v in maps.items()}
    return tr,mp
