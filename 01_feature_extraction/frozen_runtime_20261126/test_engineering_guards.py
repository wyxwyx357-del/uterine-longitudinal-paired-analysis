"""Synthetic engineering guards; never opens patient inputs."""
from pathlib import Path
import contextlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
from unittest.mock import patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import run_final_batch as batch
from analysis.mse_pregnancy_association.code.measurement.geometry import layout


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


sys.path.insert(0, str(ROOT.parents[1] / '02_longitudinal_analysis'))
master = module('engineering_master', ROOT.parents[1] / '02_longitudinal_analysis/01_build_master_table.py')
export = module('engineering_export', ROOT.parent / 'export_auto_features.py')
feature_entry = module('engineering_feature_entry', ROOT.parent / 'run_feature_extraction.py')
comovement = module('engineering_comovement', ROOT.parents[1] / '02_longitudinal_analysis/03_module_comovement.py')


def rejects(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('Expected ValueError')


def invoke(fn, argv):
    with patch.object(sys, 'argv', ['synthetic'] + list(map(str, argv))):
        return fn()


def test_environment():
    r = subprocess.run([sys.executable, str(ROOT/'verify_environment.py')], capture_output=True, text=True)
    data = json.loads(r.stdout)
    print('verify_environment stdout:')
    print(r.stdout.strip())
    for k in ['source_lock_git_mismatch','source_lock_r2_mismatch','source_lock_orchestration_mismatch']:
        assert data[k] == [], (k, data[k])
    assert data['core_imports']=='ok' and data['r2_source_present'] is True
    assert data['orchestration_lock_mismatch']==[]
    if data.get('cuda_devices',0)>0 and data.get('cuda_sparse_pyr_lk_available'):
        assert r.returncode==0
    print('verify exit:',r.returncode,'CUDA:',data.get('cuda_devices'),data.get('cuda_sparse_pyr_lk_available'))


def test_preflight():
    r = subprocess.run([sys.executable, str(ROOT/'preflight_tests.py')],capture_output=True,text=True)
    print('preflight stdout:')
    print(r.stdout.strip())
    assert r.returncode == 0
    values=json.loads(r.stdout)
    assert len(values)==4 and all(x['status']=='PASS' for x in values)


def clinical_file(path, ids):
    pd.DataFrame({'检查ID':pd.Series(ids,dtype='string'), '患者分组':['00042']*len(ids),
                  '检查时间':['2020-01-01']*len(ids),'匹配视频预计时长（秒）':[65.5]*len(ids),
                  '女方年龄':[30]*len(ids)}).to_excel(path,sheet_name='临床数据',index=False)


def master_run(folder, clinical_ids, feature_ids):
    folder.mkdir(exist_ok=True)
    clinical=folder/'clinical.xlsx';features=folder/'features.csv'
    clinical_file(clinical,clinical_ids)
    pd.DataFrame({'case_id':pd.Series(feature_ids,dtype='string'),'anterior_amplitude':[.5]*len(feature_ids)}).to_csv(features,index=False)
    with contextlib.ExitStack() as stack:
        for key,value in {'CLINICAL_EXCEL':clinical,'TABLES':folder,'FINAL_DYNAMIC_FEATURES_CSV':features}.items():
            stack.enter_context(patch.object(master.cfg,key,value))
        master.main()
    return folder/'master_long.csv'


def test_ids():
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);src=p/'src.csv';dest=p/'auto.csv'
        pd.DataFrame({'case_id':['00123'],'record_MSE_time_equal':[.25]}).to_csv(src,index=False)
        invoke(export.main,['--input',src,'--output',dest])
        assert pd.read_csv(dest,dtype={'exam_id':str}).exam_id.tolist()==['00123']
        m=master_run(p/'master',['00123'],['00123'])
        assert pd.read_csv(m,dtype={'exam_id':str}).exam_id.tolist()==['00123']
        raw=pd.read_excel(p/'master/clinical.xlsx',dtype={'检查ID':str})
        assert raw['检查ID'].tolist()==['00123'] and pd.api.types.is_numeric_dtype(raw['女方年龄'])
        observed=[]
        original_excel=pd.read_excel
        def inspect_excel(*args,**kwargs):
            frame=original_excel(*args,**kwargs)
            if kwargs.get('nrows')!=0:
                group=next(k for k in ['患者分组','patient_id'] if k in frame)
                assert frame[group].tolist()==['00042']
                assert pd.api.types.is_numeric_dtype(frame['女方年龄'])
                observed.append(kwargs.get('dtype'))
            return frame
        with patch.object(master.pd,'read_excel',inspect_excel):
            master_run(p/'group',['00123'],['00123'])
        assert observed==[{'检查ID':str,'患者分组':str}]
        alias=p/'alias';alias.mkdir()
        clinical_file(alias/'clinical.xlsx',['00123'])
        sheet=pd.read_excel(alias/'clinical.xlsx',dtype={'检查ID':str,'患者分组':str})
        sheet.rename(columns={'检查ID':'exam_id','患者分组':'patient_id'}).to_excel(alias/'clinical.xlsx',sheet_name='临床数据',index=False)
        with patch.object(master.cfg,'CLINICAL_EXCEL',alias/'clinical.xlsx'), patch.object(master.cfg,'TABLES',alias), patch.object(master.cfg,'FINAL_DYNAMIC_FEATURES_CSV',src):
            master.main()
        assert pd.read_csv(alias/'master_long.csv',dtype={'exam_id':str}).exam_id.tolist()==['00123']
        for ids in [['00123','00123 '],[''],[None]]:
            pd.DataFrame({'case_id':pd.Series(ids,dtype='string')}).to_csv(src,index=False)
            rejects(lambda:batch.load_manifest(src))
            rejects(lambda:invoke(export.main,['--input',src,'--output',dest]))
            rejects(lambda:master._load_auto_features(src))
            rejects(lambda:master_run(p/'bad',ids,['00123']))


def test_merge_audit():
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);out=io.StringIO()
        with contextlib.redirect_stdout(out):
            master_run(p,['00123','clinical_only'],['00123','feature_only'])
        audit=pd.read_csv(p/'merge_id_audit.csv',dtype={'exam_id':str})
        assert set(audit.merge_status)=={'matched','clinical_only','feature_only'}
        assert '[WARNING]' in out.getvalue() and 'feature_only_exam_n=1' in out.getvalue()


def test_isolation():
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);inp=p/'input';inp.write_text('synthetic')
        rows=[dict(case_id=k,video=str(inp),r2_tracking=str(inp),r2_nodes=str(inp)) for k in ['bad','missing_validation','good']]
        def fake(cmd,cwd,log,**kwargs):
            if 'verify_tracking_inputs.py' in cmd[1]:
                pd.DataFrame([{'case_id':'bad','status':'ready','width':640,'height':480},
                              {'case_id':'good','status':'ready','width':1260,'height':910}]).to_csv(Path(cmd[cmd.index('--report')+1]),index=False)
                return 2
            if 'run_tracking_batch.py' in cmd[1]:
                run=Path(cmd[cmd.index('--run-dir')+1]);run.mkdir()
                batch.save_json(run/'resumable_status.json',{'cases':{'good':{'state':'failed','return_code':2}}})
                return 2
            raise AssertionError('No downstream for zero complete cases')
        with patch.object(batch,'run_command',fake):
            got,failed=batch.run_r2(rows,p,1,False)
            assert got=={} and len(failed)==3
            assert failed['missing_validation']['reason']=='missing_input_validation_row'
            assert failed['bad']['status']=='failed_input_validation'
            assert failed['good']['status']=='failed_tracking'
            manifest=p/'manifest.csv';pd.DataFrame(rows).to_csv(manifest,index=False)
            invoke(batch.main,['--manifest',manifest,'--output',p/'all'])
        data=pd.read_csv(p/'all/FINAL_DYNAMIC_FEATURES.csv')
        assert len(data)==3
        assert 'a0_input_fingerprint' not in data.columns
        for key in ['anterior_amplitude','posterior_amplitude','record_MSE_time_equal','m1_prop_rate_min_per_min','R2_frequency_cpm']:
            assert data[key].isna().all()
        assert data.a0_failure_reason.notna().all() and data.R2_failure_reason.notna().all()

        # Produce real-shaped attempt outputs and sibling caches, but NO merged
        # tables. Only the batch orchestrator may build its completed snapshot.
        runner=module('runner_contract',ROOT/'r2_frozen/run_tracking_batch.py')
        longitudinal=module('longitudinal_contract',ROOT/'r2_frozen/extract_longitudinal_frequency.py')
        recovered=False
        stages=[]
        def partial(cmd,cwd,log,**kwargs):
            script=Path(cmd[1]).name
            if script=='verify_tracking_inputs.py':
                pd.DataFrame([dict(case_id=x['case_id'],status='ready',width='1260',height='910')
                              for x in rows]).to_csv(Path(cmd[cmd.index('--report')+1]),index=False)
                return 0
            if script=='run_tracking_batch.py':
                run=Path(cmd[cmd.index('--run-dir')+1]);run.mkdir(exist_ok=True)
                records={}
                for index,row in enumerate(rows,1):
                    case=row['case_id'];folder=run/'cases'/f'case_{index:03d}'
                    attempt=folder/'attempt_001';attempt.mkdir(parents=True,exist_ok=True)
                    cache=folder/'trajectory_cache';cache.mkdir(exist_ok=True)
                    np.savez(cache/'cache.npz',case_id=np.array([case]))
                    complete=case=='good' or (recovered and case=='bad')
                    for table in runner.NATIVE_TABLES:
                        runner.write_csv(attempt/table,['case_id','status'],[{'case_id':case,'status':'complete' if complete else 'failed'}])
                    records[case]={'state':'complete' if complete else 'failed','output':str(attempt),'return_code':0 if complete else 2}
                batch.save_json(run/'resumable_status.json',{'cases':records})
                assert not (run/'merged_results').exists()
                return 2
            dest=Path(cmd[cmd.index('--output')+1]);dest.mkdir()
            stages.append((script,str(dest)))
            source=None
            if '--source-run' in cmd:
                source=Path(cmd[cmd.index('--source-run')+1])
                expected={'good','bad'} if recovered else {'good'}
                assert set(longitudinal.cache_map(source))==expected
                assert set(pd.read_csv(source/'merged_results/optimized_region_frequency.csv').case_id)==expected
                assert len(list(source.glob('cases/case_*')))==len(expected)
            files={'extract_longitudinal_frequency.py':'longitudinal_region_frequency.csv',
                   'validate_reproducibility.py':'region_reproducibility_details.csv',
                   'build_medium_consensus.py':'medium_consensus_details.csv'}
            if script in files:
                pd.DataFrame({'case_id':['good']}).to_csv(dest/files[script],index=False)
            if script=='prepare_frozen_inputs.py':
                ids=['good','bad'] if recovered else ['good']
                pd.DataFrame([dict(case_id=case,retained_for_patient_model=True,wall='posterior',
                                   optimized_candidate_frequency_cpm=2.5) for case in ids]).to_csv(dest/'main.csv',index=False)
            return 0
        with patch.object(batch,'run_command',partial):
            good,failed=batch.run_r2(rows,p/'partial',1,False)
            assert set(good)=={'good'} and failed['bad']['status']=='failed_tracking'
            recovered=True
            good,failed=batch.run_r2(rows,p/'partial',1,True)
            assert set(good)=={'good','bad'} and len(stages)==8
            assert stages[0][1]!=stages[4][1]  # fresh downstream outputs after recovery
            original_lock=(p/'partial/r2/r2_input_manifest.sha256').read_bytes()
            rejects(lambda:batch.run_r2(rows+[dict(rows[0],case_id='new_case')],p/'partial',1,True))
            assert (p/'partial/r2/r2_input_manifest.sha256').read_bytes()==original_lock
        print('partial exit2 + failed cache exclusion + resume recovery refresh: PASS')
        print('resume added R2 case rejected before validation reuse: PASS')

        # Run the ACTUAL frozen runner's merge/control flow. Mock only its
        # per-case subprocess, not the merged_results products or status writer.
        def child(cmd,**kwargs):
            own=Path(cmd[cmd.index('--case-manifest')+1]);case=runner.read_csv(own)[1][0]['case_id']
            dest=Path(cmd[cmd.index('--out')+1]);dest.mkdir()
            complete=case=='good'
            for table in runner.NATIVE_TABLES:
                runner.write_csv(dest/table,['case_id','status'],[{'case_id':case,'status':'complete' if complete else 'failed'}])
            cache=Path(cmd[cmd.index('--cache-dir')+1]);cache.mkdir(exist_ok=True)
            np.savez(cache/(case+'.npz'),case_id=np.array([case]))
            return subprocess.CompletedProcess(cmd,0 if complete else 2)
        native_manifest=p/'runner.csv'
        pd.DataFrame([dict(case_id=case,video='synthetic',tracking='synthetic',nodes='synthetic',mm_per_processed_pixel='') for case in ['good','bad']]).to_csv(native_manifest,index=False)
        with patch.object(runner.subprocess,'run',child):
            code=invoke(runner.main,['--manifest',native_manifest,'--run-dir',p/'native','--workers',1])
        native_status=json.loads((p/'native/resumable_status.json').read_text())
        assert code==0 and native_status['state']=='partial_complete'
        assert set(pd.read_csv(p/'native/merged_results/optimized_region_frequency.csv').case_id)=={'good'}
        print('actual frozen runner partial behavior: exit=0, partial_complete, merged successful rows: PASS')


def synthetic_tracks():
    grid=layout({'ant_wall':np.array([[0.,0.],[200.,0.]]),'post_wall':np.array([[0.,80.],[200.,80.]]),
                 'cervix_point':np.array([[0.,40.]]),'fundus_point':np.array([[200.,40.]])})
    points=np.vstack([grid['A_points'],grid['B_points']]);t=np.arange(60)*.1
    corrected=np.broadcast_to(points,(len(t),*points.shape)).copy()
    corrected[:,:,1]*=(1+.01*np.sin(t))[:,None]
    valid=np.ones(corrected.shape[:2],bool)
    tracks=dict(corrected=corrected,time_s=t,target_valid=valid,step_valid=valid,
                segment_id=np.zeros_like(valid,int),pose_epoch=np.zeros(len(t),int))
    return tracks,grid


def test_resume_and_cache():
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);tracks,grid=synthetic_tracks()
        ref=batch.compute_spacetime(tracks,grid,interval_s=2.0)
        np.savez(p/'reference.npz',**ref);np.savez(p/'tracks.npz',**tracks);np.savez(p/'layout.npz',**grid)
        row={'case_id':'00123','a0_tracks_cache':str(p/'tracks.npz'),'a0_layout_cache':str(p/'layout.npz')}
        maps,meta=batch.run_or_load_a0(row,p/'case')
        assert meta['a0_source']=='external_tracks_layout_cache'
        assert maps.keys()==ref.keys()
        for k in ref:np.testing.assert_array_equal(maps[k],ref[k])
        saved=p/'saved.json';batch.save_json(saved,{'a0_input_fingerprint':batch.a0_input_fingerprint(row)})
        batch.checked_saved_row(saved,row)
        rejects(lambda:batch.checked_saved_row(saved,{**row,'time_factor':'2'}))
        row_folder=p/'resume/cases/00123';row_folder.mkdir(parents=True)
        batch.save_json(row_folder/'final_dynamic_row.json',{'a0_input_fingerprint':batch.a0_input_fingerprint(row)})
        rejects(lambda:batch.run_a0_m1_mse([{**row,'time_factor':'3'}],p/'resume',True))
        (p/'tracks.npz').write_bytes(b'changed')
        rejects(lambda:batch.checked_saved_row(saved,row))
        rejects(lambda:batch.run_or_load_a0({'a0_tracks_cache':row['a0_tracks_cache']},p/'other'))



def test_nonempty_output_guard():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        manifest = p / "manifest.csv"
        manifest.write_text("case_id\n00123\n", encoding="utf-8")
        out = p / "out"
        out.mkdir()
        (out / "existing.txt").write_text("x", encoding="utf-8")
        try:
            invoke(batch.main, ["--manifest", manifest, "--output", out, "--skip-r2"])
        except FileExistsError:
            return
        raise AssertionError("Expected FileExistsError for non-empty output without --resume")


def test_published_output_guard():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        manifest = p / "manifest.csv"
        manifest.write_text("case_id\n00123\n", encoding="utf-8")
        published = p / "FINAL_DYNAMIC_FEATURES.csv"
        published.write_text("case_id\n00123\n", encoding="utf-8")
        try:
            invoke(feature_entry.main, [
                "--manifest", manifest,
                "--work-dir", p / "work",
                "--final-features", published,
                "--no-compat-auto-features",
            ])
        except FileExistsError:
            return
        raise AssertionError("Expected published-output protection before computation")


def test_a0_failure_null_schema():
    with tempfile.TemporaryDirectory() as tmp:
        row = batch.run_a0_m1_mse([{"case_id": "00123"}], Path(tmp), False)[0]
        for field in batch.A0_FAILURE_NULL_FIELDS:
            assert field in row and row[field] is None, (field, row.get(field))
        assert row["case_id"] == "00123"
        assert row["a0_status"] == "failed"
        assert row["a0_failure_reason"]
        assert row["pipeline_version"] == batch.PIPELINE_VERSION


def test_rmcorr_ci_compatibility():
    old_pairs = list(comovement.cfg.KEY_PAIRS)
    old_min = comovement.cfg.MIN_RMCORR_PATIENTS
    comovement.cfg.KEY_PAIRS = [("x", "y")]
    comovement.cfg.MIN_RMCORR_PATIENTS = 2
    df = pd.DataFrame({
        "patient_id": ["p1", "p1", "p2", "p2"],
        "x": [1.0, 2.0, 2.0, 3.0],
        "y": [1.5, 2.5, 2.0, 3.5],
    })
    try:
        native = pd.DataFrame({
            "r": [0.5], "dof": [2.0], "pval": [0.1], "CI95": [[-0.2, 0.8]]
        })
        with patch.object(comovement.pg, "rm_corr", return_value=native):
            out = comovement.run_rm_corr(df).iloc[0]
        assert out["rmcorr_r"] == 0.5 and out["rmcorr_dof"] == 2.0 and out["rmcorr_p"] == 0.1
        assert out["rmcorr_ci95"] != "nan" and out["rmcorr_ci95_status"] == "ok"
        no_ci = pd.DataFrame({"r": [0.5], "dof": [2.0], "pval": [0.1]})
        with patch.object(comovement.pg, "rm_corr", return_value=no_ci):
            out2 = comovement.run_rm_corr(df).iloc[0]
        assert pd.isna(out2["rmcorr_ci95"])
        assert str(out2["rmcorr_ci95_status"]).startswith("missing_from_pingouin:")
    finally:
        comovement.cfg.KEY_PAIRS = old_pairs
        comovement.cfg.MIN_RMCORR_PATIENTS = old_min

def main():
    for test in [test_environment,test_preflight,test_ids,test_merge_audit,test_isolation,test_resume_and_cache,test_nonempty_output_guard,test_published_output_guard,test_a0_failure_null_schema,test_rmcorr_ci_compatibility]:
        test()
        print(test.__name__+': PASS',flush=True)
    print('ENGINEERING GUARDS: 10/10 PASS')


if __name__=='__main__':
    main()
