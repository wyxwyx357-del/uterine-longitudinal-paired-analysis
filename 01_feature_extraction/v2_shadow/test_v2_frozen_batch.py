"""In-memory interface/contract tests. No patient reads, video or tracking."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
from unittest.mock import patch,MagicMock
import numpy as np
from v2_shadow import run_v2_frozen_batch as batch
from v2_shadow import export_v2_frozen as old
from v2_shadow import features as f


def fixture():
    t=np.arange(201)*.2;s=np.linspace(.2,.8,10);wave=np.sin(2*np.pi*t/20)
    y=np.tile(wave[:,None,None],(1,2,10))*.02
    maps=dict(s=s,A=y/2,epsilon=y,valid_mask=np.ones_like(y,bool),
              interval_center_s=t,interval_start_s=t-1,interval_end_s=t+1)
    points=np.zeros((len(t),40,2));pairs=np.arange(40).reshape(2,10,2)
    for wall in range(2):
        for inner,outer in pairs[wall]:points[:,outer,0]=10*(1+.03*wave)
    tracks=dict(corrected=points,time_s=t,target_valid=np.ones((len(t),40),bool),
                step_valid=np.ones((len(t),40),bool),segment_id=np.zeros((len(t),40),int),
                pose_epoch=np.zeros(len(t),int),pose_valid=np.ones(len(t),bool))
    return maps,tracks,dict(A_pair_ids=pairs)


class BatchTests(unittest.TestCase):
    def test_exact_33_column_frozen_contract(self):
        self.assertEqual(batch.COLUMNS,old.COLUMNS)
        self.assertEqual(len(batch.COLUMNS),33)
        self.assertEqual(batch.VERSION,'v2-frozen-20261130-cov70-span70')

    def test_core_equals_verified_shadow_values(self):
        maps,tracks,layout=fixture()
        got=batch.compute_row('00123',maps,tracks,layout)
        expected,support=f.evaluate(maps,tracks,layout)
        for name,key in old.MAPPING.items():
            self.assertAlmostEqual(got[name],expected[key],places=14)
        self.assertEqual(got['v2_bilateral_valid_pair_count'],support['bilateral_valid_pair_count'])
        self.assertEqual(got['v2_bilateral_common_duration_s'],support['bilateral_common_duration_s'])
        self.assertEqual(got['v2_bilateral_min_wall_activity'],support['bilateral_min_wall_activity'])

    def test_cov_and_span_cannot_select_subset(self):
        s=np.linspace(0,1,10);x=np.array([1.,2.,100.,4.,5.,6.,np.nan,np.nan,np.nan,9.])
        self.assertAlmostEqual(f.aggregate(x,s,.7,.7,'mean'),127/7)
        self.assertTrue(np.isnan(f.aggregate(np.r_[np.ones(7),[np.nan]*3],s,.7,.7,'mean')))

    def test_missing_input_is_blank_and_real_zero_stays_zero(self):
        row=old.missing_row('00123')
        self.assertTrue(all(old.cell(row[k])=='' for k in old.NUMERIC))
        self.assertEqual(old.cell(0.),'0.0')
        self.assertEqual(row['case_id'],'00123')

    def test_join_exact_ID_order_and_no_V1_overwrite(self):
        src=[dict(case_id='00123',value='-0.000'),dict(case_id='123',value='')]
        extra=[dict(case_id='00123',v2='1'),dict(case_id='123',v2='')]
        cols,joined=old.exact_join(['case_id','value'],src,['case_id','v2'],extra)
        self.assertEqual([r['value'] for r in joined],['-0.000',''])
        with self.assertRaises(ValueError):old.exact_join(['case_id','value'],src,['case_id','value'],src)
        with self.assertRaises(ValueError):old.exact_join(['case_id','value'],src,['case_id','v2'],extra[::-1])

    def test_pilot_ID_alias_needs_exact_cache_path_and_SHA(self):
        common=dict(a0_status='completed',a0_cache_path='virtual/cache/spacetime_2s.npz',a0_cache_sha256='abc',anterior_amplitude='0.1',R2_status='completed')
        oldrow=dict(case_id='SYNTH_CASE_01',**common)
        new=dict(case_id='SYNTH_CASE_02',**dict(common,R2_status='skipped'))
        result=batch.compare_pilot([new],[oldrow],1)
        self.assertEqual(result['matched_cases'],1)
        self.assertEqual(result['max_abs_diff'],0.)
        with self.assertRaises(ValueError):batch.compare_pilot([dict(new,a0_cache_sha256='changed')],[oldrow],1)
        with self.assertRaises(ValueError):batch.compare_pilot([dict(new,anterior_amplitude='0.2')],[oldrow],1)

    def test_missingness_mismatch_is_detected(self):
        base=dict(case_id='V1',a0_status='completed',a0_cache_path='virtual/a.npz',a0_cache_sha256='x',metric='')
        with self.assertRaises(ValueError):batch.compare_pilot([dict(base,metric='0')],[base],1)

    def test_distribution_is_dynamic_not_26_or_40(self):
        d=batch.distribution(['','1','2','3','4'])
        self.assertEqual(d['n'],4)
        self.assertEqual(d['P25'],1.75)
        self.assertEqual(d['P50'],2.5)

    def test_empty_support_has_no_division_by_zero(self):
        self.assertEqual(batch.coverage(0,0),'0/0 (NA)')
        self.assertEqual(batch.distribution(['',''])['n'],0)

    def test_first_R2_resume_requires_explicit_initialization(self):
        frozen=MagicMock();frozen.load_manifest.return_value=[dict(case_id='00123')]
        with patch.object(batch,'load_frozen_entry',return_value=frozen),patch.object(Path,'is_file',return_value=False):
            batch.stage_b_r2(Path('virtual/manifest.csv'),Path('virtual/FINAL_DYNAMIC_FEATURES.csv'))
        frozen.run_r2.assert_called_once_with([dict(case_id='00123')],Path('virtual'),1,False)
        frozen.main.assert_called_once()


if __name__=='__main__':
    unittest.main(verbosity=2)
