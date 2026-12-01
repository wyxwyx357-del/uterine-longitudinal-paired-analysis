"""Create a new ignored run and hash all 78 original NPZ inputs before use."""
import sys,csv,subprocess,json,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from v2_shadow.common import ROOT,digest,save
from v2_shadow.protocol import PRELOCKED

def git(*args):
    return subprocess.check_output(['git','-c','safe.directory=*',*args],cwd=ROOT,stderr=subprocess.PIPE).decode('utf-8').strip()

def main():
    out=ROOT/'01_feature_extraction/outputs/v2_shadow_20261130'
    if out.exists():raise FileExistsError('Refusing to reuse an existing shadow output')
    assert git('branch','--show-current')=='v2-shadow-features-20261130'
    assert git('rev-parse','HEAD')=='95fa3b233329b4b258e3fc84db2b0bc8b213c13f'
    assert git('rev-parse','main')=='d2406aaa602755bd291bce33eefa31fb83b3eaf4'
    assert subprocess.run(['git','-c','safe.directory=*','check-ignore','-q',str(out.relative_to(ROOT))],cwd=ROOT,capture_output=True).returncode==0
    tests=subprocess.run([sys.executable,'-B','-X','utf8',str(ROOT/'01_feature_extraction/v2_shadow/test_shadow.py')],capture_output=True,text=True,encoding='utf-8')
    assert tests.returncode==0,'Shadow unit tests failed; no cohort processing permitted'
    match=re.search(r'Ran (\d+) tests',tests.stderr)
    assert match is not None,'Unable to verify executed unit-test count'
    test_count=int(match.group(1))
    top=ROOT.parents[1];manifest=top/'outputs/strict20_v1_production_20261129/manifest.csv';work=top/'outputs/p29/f'
    with manifest.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    with (work/'FINAL_DYNAMIC_FEATURES.csv').open(encoding='utf-8-sig',newline='') as f:final={r['case_id']:r for r in csv.DictReader(f)}
    assert len(rows)==len(final)==40 and {r['case_id'] for r in rows}==set(final)
    records=[];hashes={}
    mapping={'V1_amplitude_ant':'anterior_amplitude','V1_amplitude_post':'posterior_amplitude','V1_ER_ant':'anterior_ER_mean_paired','V1_ER_post':'posterior_ER_mean_paired','V1_MSE':'record_MSE_time_equal','V1_M1_rate':'m1_prop_rate_min_per_min','V1_M1_count':'m1_prop_count_min'}
    def number(value):return float(value) if value else np.nan
    for ordinal,row in enumerate(rows):
        f=final[row['case_id']]
        if f['a0_status']!='completed':
            records.append(dict(ordinal=ordinal,status='missing_upstream_input',baseline={k:np.nan for k in mapping}));continue
        cache=Path(row['a0_spacetime_cache']);cache=cache if cache.is_absolute() else manifest.parent/cache
        paths=dict(maps=cache,tracks=cache.parent/'tracks.npz',grid=cache.parent/'layout.npz')
        assert all(p.is_file() for p in paths.values()),'A0 cache siblings incomplete'
        for p in paths.values():hashes[str(p.resolve())]=digest(p)
        baseline={key:number(f.get(col,'')) for key,col in mapping.items()}
        mean=(baseline['V1_amplitude_ant']+baseline['V1_amplitude_post'])/2
        records.append(dict(ordinal=ordinal,status='evaluable',**{k:str(p.resolve()) for k,p in paths.items()},baseline=baseline,
                            effective_observation_seconds=number(f.get('effective_observation_seconds','')),mean_v1_amplitude=mean,
                            stress_complete=all(np.isfinite(baseline[k]) for k in ['V1_amplitude_ant','V1_amplitude_post','V1_MSE'])))
    assert sum(r['status']=='evaluable' for r in records)==26
    tracked=git('ls-files','-z').strip('\0').split('\0')
    snapshot=dict(main=git('rev-parse','main'),HEAD=git('rev-parse','HEAD'),
                  source_sha256={p:digest(ROOT/p) for p in tracked if (ROOT/p).is_file()},
                  input_npz_sha256=hashes,
                  technical_input_sha256={str(p):digest(p) for p in [manifest,work/'FINAL_DYNAMIC_FEATURES.csv',work/'FINAL_RUN_SUMMARY.json']},
                  work=str(work),work_stats={str(p.relative_to(work)):[p.stat().st_size,p.stat().st_mtime_ns] for p in work.rglob('*') if p.is_file()})
    out.mkdir(parents=True)
    save(out/'PRESPECIFIED_PROTOCOL.json',PRELOCKED)
    save(out/'records_local.json',records);save(out/'integrity_before_local.json',snapshot)
    save(out/'unit_tests.json',dict(passed=test_count,total=test_count,exit_code=0,real_cases_not_opened_by_tests=True))
    (out/'unit_tests.log').write_text((tests.stdout+tests.stderr).replace(str(ROOT),'<REPO>'),encoding='utf-8')
    print('PREPARED: manifest=40 evaluable=26 missing_upstream=14 original_npz_hashed='+str(len(hashes)))

if __name__=='__main__':main()
