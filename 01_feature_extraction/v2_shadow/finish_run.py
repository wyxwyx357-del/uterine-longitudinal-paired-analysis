"""Wait for every experiment, then verify diagnostics, source and final reports."""
import sys,json,time,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v2_shadow.common import ROOT,save,digest
OUT=ROOT/'01_feature_extraction/outputs/v2_shadow_20261130'

def main():
    for marker in ['synthetic_complete.json','real_complete.json','null_jitter_complete.json']:
        while not (OUT/marker).is_file():time.sleep(3)
    for module in ['refresh_support.py','test_shadow.py','aggregate.py']:
        begin=time.monotonic()
        r=subprocess.run([sys.executable,'-B','-X','utf8',str(ROOT/'01_feature_extraction/v2_shadow'/module)],capture_output=True,text=True,encoding='utf-8')
        (OUT/(module.removesuffix('.py')+'_final.log')).write_text((r.stdout+r.stderr).replace(str(ROOT),'<REPO>'),encoding='utf-8')
        save(OUT/(module.removesuffix('.py')+'_exit.json'),dict(exit_code=r.returncode,elapsed_seconds=time.monotonic()-begin))
        print('FINAL_STAGE',module,'exit',r.returncode,flush=True)
        if r.returncode:raise RuntimeError('Final validation stage failed; inspect its local log')
    save(OUT/'SHADOW_CODE_VERSION.json',dict(base_commit='95fa3b233329b4b258e3fc84db2b0bc8b213c13f',
         shadow_source_sha256={p.name:digest(p) for p in (ROOT/'01_feature_extraction/v2_shadow').glob('*') if p.is_file()},
         protocol_sha256=digest(OUT/'PRESPECIFIED_PROTOCOL.json'),threshold_candidates_sha256=digest(OUT/'fixed_thresholds.json'),outcomes_read=False))
    print('ALL_SHADOW_EXPERIMENTS_AND_REPORTS_FINISHED',flush=True)

if __name__=='__main__':main()
