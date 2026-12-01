"""Three primary measurements and fixed-noise ATF on immutable V1 arrays."""
import numpy as np
from .common import band_limited_signal, filtered_runs
from .protocol import COVERAGES, SPANS, STATS, POOLS, S_RANGE

def runs(mask):
    return [(int(a),int(b)) for a,b in np.flatnonzero(np.diff(np.r_[False,np.asarray(mask,bool),False])).reshape(-1,2)]

def pooled_statistics(blocks):
    """RMS pooling of within-block SD; MAD/P90 of the full sample collection."""
    if not blocks:return np.full(3,np.nan)
    samples=np.concatenate(blocks)
    sd=np.sqrt(sum(len(b)*np.std(b)**2 for b in blocks)/len(samples))
    mad=1.4826*np.median(abs(samples-np.median(samples)))
    return np.array([sd,mad,np.quantile(abs(samples),.9)],float)

def epsilon_filtered(maps):
    y=np.asarray(maps['epsilon'],float);t=np.asarray(maps['interval_center_s'],float)
    good=np.asarray(maps['valid_mask'],bool)&np.isfinite(y)&np.isfinite(maps['A'])
    if y.shape!=good.shape or len(t)<3:raise ValueError('Invalid native epsilon map')
    dt=float(np.median(np.diff(t)));minimum=max(3,int(np.ceil(12/dt)))
    out=np.full_like(y,np.nan)
    for col in np.ndindex(y.shape[1:]):
        key=(slice(None),)+col
        for a,b in runs(good[key]):
            if b-a<minimum:continue
            hz=np.fft.rfftfreq(b-a,dt)
            if not ((hz>=.5/60)&(hz<=5/60)).any():continue
            out[(slice(a,b),)+col]=band_limited_signal(y[(slice(a,b),)+col],t[a:b])
    return out

def per_section(filtered):
    result=np.full(filtered.shape[1:]+(3,),np.nan)
    for col in np.ndindex(filtered.shape[1:]):
        x=filtered[(slice(None),)+col]
        result[col]=pooled_statistics([x[a:b] for a,b in runs(np.isfinite(x))])
    return result

def span_fraction(s,valid):
    ids=np.flatnonzero(valid)
    return float((s[ids[-1]]-s[ids[0]])/(s[-1]-s[0])) if len(ids)>=2 else np.nan

def aggregate(values,s,threshold,span,pool):
    valid=np.isfinite(values);coverage=float(valid.mean());extent=span_fraction(s,valid)
    if valid.sum()<3 or coverage+1e-12<threshold or (span and extent+1e-12<span):return np.nan
    # Every available section participates, including interior islands.
    return float(np.mean(values[valid]) if pool=='mean' else np.median(values[valid]))

def correlation_pairs(filtered,maps):
    t=np.asarray(maps['interval_center_s'],float)
    n=filtered.shape[2];r=np.full(n,np.nan);duration=np.full(n,np.nan);activity=np.full(n,np.nan)
    for j in range(n):
        common=np.isfinite(filtered[:,0,j])&np.isfinite(filtered[:,1,j])
        z=[];weights=[];samples=[[],[]];intervals=[]
        for a,b in runs(common):
            if b-a<4 or t[b-1]-t[a]<15-1e-9:continue
            x,y=filtered[a:b,0,j],filtered[a:b,1,j]
            # Continuous activity and duration remain measurable when Pearson
            # is undefined (for example, a perfectly static negative control).
            samples[0].append(x);samples[1].append(y)
            intervals.append((float(maps['interval_start_s'][a]),float(maps['interval_end_s'][b-1])))
            if min(np.var(x),np.var(y))<=1e-12:continue
            corr=float(np.corrcoef(x,y)[0,1])
            if not np.isfinite(corr):continue
            z.append(np.arctanh(np.clip(corr,-(1-1e-7),1-1e-7)));weights.append(b-a-3)
        if weights:r[j]=np.tanh(np.average(z,weights=weights))
        if not intervals:continue
        # Union is computed within this fixed pair, never by changing sections per frame.
        total=0.;left,right=intervals[0]
        for a,b in intervals[1:]:
            if a<=right:right=max(right,b)
            else:total+=right-left;left,right=a,b
        duration[j]=total+right-left
        activity[j]=min(pooled_statistics(blocks)[1] for blocks in samples)
    return r,duration,activity

def pair_length_statistics(tracks,grid):
    p=np.asarray(tracks['corrected'],float);t=np.asarray(tracks['time_s'],float)
    valid=np.asarray(tracks['target_valid'],bool)&np.isfinite(p).all(2)
    step=np.asarray(tracks['step_valid'],bool);seg=np.asarray(tracks['segment_id'])
    epoch=np.asarray(tracks.get('pose_epoch',np.zeros(len(t),int)))
    if 'pose_valid' in tracks:valid=valid & np.asarray(tracks['pose_valid'],bool)[:,None]
    pairs=np.asarray(grid['A_pair_ids'],int)
    result=np.full((2,)+pairs.shape[:2]+(3,),np.nan)
    counts=np.zeros(pairs.shape[:2],int)
    for wall in range(2):
        for j,(inner,outer) in enumerate(pairs[wall]):
            good=valid[:,inner]&valid[:,outer]
            continuous=np.zeros(len(t),bool)
            continuous[1:]=step[1:,inner]&step[1:,outer]&(seg[1:,inner]==seg[:-1,inner])&(seg[1:,outer]==seg[:-1,outer])&(epoch[1:]==epoch[:-1])
            blocks=[[],[]];a=None
            for i in range(len(t)+1):
                supported=i<len(t) and good[i]
                if a is not None and (not supported or not continuous[i]):
                    if t[i-1]-t[a]>=15-1e-9:
                        length=np.linalg.norm(p[a:i,outer]-p[a:i,inner],axis=1);base=float(np.median(length))
                        if base>0 and np.isfinite(length).all():
                            raw=(length-base)/base
                            design=np.column_stack((t[a:i]-t[a:i].mean(),np.ones(i-a)))
                            detrend=raw-design@np.linalg.lstsq(design,raw,rcond=None)[0]
                            blocks[0].append(raw);blocks[1].append(detrend)
                    a=None
                if supported and a is None:a=i
            counts[wall,j]=len(blocks[0])
            for version in range(2):result[version,wall,j]=pooled_statistics(blocks[version])
    return result,counts

def active_time(filtered,threshold):
    if not np.isfinite(threshold) or threshold<0:raise ValueError('Fixed threshold must be nonnegative')
    good=np.isfinite(filtered);active=good&(abs(filtered)>threshold)
    count=good.sum(0);fractions=np.full(count.shape,np.nan)
    np.divide(active.sum(0),count,out=fractions,where=count>0)
    wall=[float(np.nanmean(fractions[w])) if np.isfinite(fractions[w]).any() else np.nan for w in range(2)]
    common=good.all(1);den=common.sum(0);both=(active.all(1)&common).sum(0);either=(active.any(1)&common).sum(0)
    overlap=np.full(len(den),np.nan);jaccard=np.full(len(den),np.nan)
    np.divide(both,den,out=overlap,where=den>0)
    np.divide(both,either,out=jaccard,where=either>0)
    return dict(ant=wall[0],post=wall[1],overlap=float(np.nanmean(overlap)) if np.isfinite(overlap).any() else np.nan,
                jaccard=float(np.nanmean(jaccard)) if np.isfinite(jaccard).any() else np.nan)

def evaluate(maps,tracks,grid,thresholds=None,dropped=()):
    ids=np.flatnonzero((maps['s']>=S_RANGE[0])&(maps['s']<=S_RANGE[1]));s=np.asarray(maps['s'])[ids]
    if len(ids)<3:raise ValueError('At least three requested sections are required')
    eps=epsilon_filtered(maps)[:,:,ids]
    af=filtered_runs(maps['A'],np.asarray(maps['valid_mask'],bool)&np.isfinite(maps['A']),maps['interval_center_s'])[:,:,ids]
    length,block_counts=pair_length_statistics(tracks,grid);length=length[:,:,ids]
    for index in dropped:
        where=np.flatnonzero(ids==index)
        eps[:,:,where]=np.nan;af[:,:,where]=np.nan;length[:,:,where]=np.nan
    amplitude=per_section(eps);corr,duration,activity=correlation_pairs(af,maps)
    out={}
    for threshold in COVERAGES:
        for span in SPANS:
            suffix=f'cov{round(threshold*100)}_span{round(span*100)}'
            for wall,name in enumerate(('ant','post')):
                for k,stat in enumerate(STATS):
                    for pool in POOLS:
                        out[f'interval_{stat}_{pool}_{name}_{suffix}']=aggregate(amplitude[wall,:,k],s,threshold,span,pool)
                        for version,label in enumerate(('3A','3B')):
                            out[f'pairlength_{label}_{stat}_{pool}_{name}_{suffix}']=aggregate(length[version,wall,:,k],s,threshold,span,pool)
            good=np.isfinite(corr);available=good.sum()>=3 and good.mean()+1e-12>=threshold and (not span or span_fraction(s,good)+1e-12>=span)
            out[f'bilateral_corr_zero_fisher_{suffix}']=float(np.tanh(np.mean(np.arctanh(corr[good])))) if available else np.nan
            out[f'bilateral_corr_zero_median_{suffix}']=float(np.median(corr[good])) if available else np.nan
    if thresholds:
        for label,threshold in thresholds.items():
            for key,value in active_time(af,threshold).items():out[f'ATF_{label}_{key}']=value
    good=np.isfinite(corr);common_supported=np.isfinite(duration)
    support=dict(requested_sections=len(ids),bilateral_valid_pair_count=int(good.sum()),
                 bilateral_valid_pair_fraction=float(good.mean()),bilateral_retained_span_fraction=span_fraction(s,good),
                 bilateral_common_supported_pair_count=int(common_supported.sum()),
                 bilateral_common_duration_s=float(np.mean(duration[common_supported])) if common_supported.any() else np.nan,
                 bilateral_pair_seconds=float(np.sum(duration[common_supported])) if common_supported.any() else np.nan,
                 bilateral_min_wall_activity=float(np.median(activity[common_supported])) if common_supported.any() else np.nan,
                 amplitude_available_sections=[int(np.isfinite(amplitude[w,:,0]).sum()) for w in range(2)],
                 pairlength_available_sections=[int(np.isfinite(length[0,w,:,0]).sum()) for w in range(2)])
    return out,support
