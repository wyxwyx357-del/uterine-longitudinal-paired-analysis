"""Read-only frozen imports, persistence and absolute-agreement diagnostics."""
from pathlib import Path
import hashlib, json, sys
sys.dont_write_bytecode = True
import numpy as np
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / '01_feature_extraction/frozen_runtime_20261126'
sys.path.insert(0, str(RUNTIME))
from analysis.mse_pregnancy_association.code.measurement.amplitude import band_limited_signal
from analysis.mse_pregnancy_association.code.activity_strength import filtered_runs
from analysis.mse_pregnancy_association.code.measurement.deformation import compute_spacetime
from analysis.mse_pregnancy_association.code.measurement.tracking import track_segments
from analysis.mse_pregnancy_association.code.measurement.patient import summarize_patient
from analysis.mse_pregnancy_association.code.record_mse_core import summarize_paired_windows
from analysis.mse_pregnancy_association.code.batch_wave_counts import count_map
from experiments.step2_salience_sandbox.mechanism_2x2.mechanisms import intervention
M1_NOISE_FLOOR = .0007509593468916695

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def clean(value):
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,np.ndarray):return clean(value.tolist())
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    return value

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def load_npz(path):
    with np.load(path,allow_pickle=False) as z:out={k:z[k] for k in z.files}
    for v in out.values():v.setflags(write=False)
    return out

def rho(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);v=np.isfinite(a)&np.isfinite(b)
    return float(spearmanr(a[v],b[v]).statistic) if v.sum()>=2 and np.ptp(a[v])>0 and np.ptp(b[v])>0 else np.nan

def icc_a1(a,b):
    x=np.column_stack((a,b)).astype(float);x=x[np.isfinite(x).all(1)]
    n,k=x.shape
    if n<2:return np.nan
    grand=x.mean();rows=x.mean(1,keepdims=True);cols=x.mean(0,keepdims=True)
    msr=k*np.sum((rows-grand)**2)/(n-1)
    msc=n*np.sum((cols-grand)**2)/(k-1)
    mse=np.sum((x-rows-cols+grand)**2)/((n-1)*(k-1))
    den=msr+(k-1)*mse+k*(msc-mse)/n
    return float((msr-mse)/den) if den>0 else np.nan

def compare(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);v=np.isfinite(a)&np.isfinite(b);x=a[v];y=b[v];nz=np.abs(x)>0
    return dict(paired_n=int(v.sum()),baseline_available=int(np.isfinite(a).sum()),
                perturbed_available=int(np.isfinite(b).sum()),ICC_A1=icc_a1(a,b),Spearman=rho(a,b),
                median_absolute_error=float(np.median(abs(y-x))) if len(x) else np.nan,
                median_relative_error=float(np.median(abs((y[nz]-x[nz])/x[nz]))) if nz.any() else np.nan,
                relative_error_n=int(nz.sum()),median_signed_change=float(np.median(y-x)) if len(x) else np.nan)

def distribution(values):
    a=np.asarray(values,float);a=a[np.isfinite(a)]
    return dict(n=len(a),p10=float(np.quantile(a,.1)) if len(a) else np.nan,
                median=float(np.median(a)) if len(a) else np.nan,
                p90=float(np.quantile(a,.9)) if len(a) else np.nan,
                min=float(a.min()) if len(a) else np.nan,max=float(a.max()) if len(a) else np.nan)

def v1_features(maps,include_m1=True,diagnostics=None):
    f=summarize_patient(maps,s_range=(.2,.8),include_mode_velocity=False)
    m=summarize_paired_windows(f['modes']['paired_ER_windows'])
    count={}
    if include_m1:
        with intervention('M1'):
            try:
                count=count_map(maps,M1_NOISE_FLOOR)
            except ValueError as error:
                # Exact frozen-M1 boundary observed in synthetic jitter only.
                # Opt-in failure isolation records a missing result, never a
                # replacement algorithm, changed smoothing span or zero count.
                if diagnostics is None or str(error)!='Smoothing span exceeds the continuous input run':raise
                diagnostics['M1_status']='failed_frozen_smoothing_boundary'
                diagnostics['M1_failure_reason']='ValueError: Smoothing span exceeds the continuous input run'
    rows=f['modes']['paired_ER_windows']
    def mean(key):
        vals=[r[key] for r in rows if r[key] is not None]
        return float(np.mean(vals)) if vals else np.nan
    out={'V1_amplitude_ant':f['walls'][0]['radial_stretch_activity_amplitude'],
         'V1_amplitude_post':f['walls'][1]['radial_stretch_activity_amplitude'],
         'V1_ER_ant':mean('anterior_ER'),'V1_ER_post':mean('posterior_ER'),
         'V1_MSE':m.get('record_MSE_time_equal'),
         'V1_M1_rate':count.get('significant_propagation_activity_frequency_cpm_min'),
         'V1_M1_count':count.get('significant_propagation_activity_count_min')}
    return {k:float(v) if v is not None else np.nan for k,v in out.items()}
