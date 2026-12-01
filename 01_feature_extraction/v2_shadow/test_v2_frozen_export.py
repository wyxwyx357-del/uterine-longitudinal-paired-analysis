"""Small in-memory contract tests only; no video, cohort or perturbation runs."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
from v2_shadow import export_v2_frozen as e
from v2_shadow.features import aggregate, pair_length_statistics


class FrozenExportTests(unittest.TestCase):
    def test_cov70_span70_exact_boundary(self):
        s = np.array([0,.1,.2,.3,.4,.5,.7,.8,.9,1.])
        x = np.r_[np.arange(7.), [np.nan]*3]
        self.assertEqual(e.spatial_qc(x,s)['status'], 'completed')
        self.assertAlmostEqual(e.spatial_qc(x,s)['retained_span_fraction'], .7)
        self.assertEqual(aggregate(x,s,.7,.7,'mean'), 3.)
        x[6] = np.nan
        self.assertTrue(np.isnan(aggregate(x,s,.7,.7,'mean')))

    def test_count_and_span_are_independent_gates(self):
        self.assertTrue(np.isnan(aggregate(np.array([1.,2.]),np.array([0.,1.]),.7,.7,'mean')))
        s = np.arange(10)/9
        x = np.r_[np.ones(7),[np.nan]*3]
        self.assertTrue(np.isnan(aggregate(x,s,.7,.7,'mean')))

    def test_all_available_sections_no_subset_selection(self):
        s = np.arange(10)/9
        x = np.array([1.,2.,100.,4.,5.,6.,np.nan,np.nan,np.nan,9.])
        self.assertAlmostEqual(aggregate(x,s,.7,.7,'mean'), 127/7)
        self.assertEqual(e.spatial_qc(x,s)['valid_section_count'],7)
        self.assertEqual(e.spatial_qc(x,s)['retained_span_fraction'],1.)

    def test_pairlength_exact_block_median_and_separate_blocks(self):
        # Two legal 20s blocks with different lengths/segment identities.
        n = 42; t = np.arange(n,dtype=float)
        a = np.r_[np.full(11,2.),np.full(10,5.)]
        b = np.r_[np.full(11,10.),np.full(10,12.)]
        length = np.r_[a,b]
        p = np.zeros((n,4,2)); p[:,1,0]=length; p[:,3,0]=length
        segment = np.zeros((n,4),int);segment[21:]=1
        tracks = dict(corrected=p,time_s=t,target_valid=np.ones((n,4),bool),
                      step_valid=np.ones((n,4),bool),segment_id=segment,
                      pose_epoch=np.zeros(n,int),pose_valid=np.ones(n,bool))
        grid = dict(A_pair_ids=np.array([[[0,1]],[[2,3]]]))
        actual, counts = pair_length_statistics(tracks,grid)
        expected = np.sqrt((len(a)*np.std((a-np.median(a))/np.median(a))**2+
                            len(b)*np.std((b-np.median(b))/np.median(b))**2)/n)
        self.assertEqual(counts[0,0],2)
        self.assertAlmostEqual(actual[0,0,0,0],expected,places=15)
        global_center = np.std((length-np.median(length))/np.median(length))
        self.assertNotAlmostEqual(expected,global_center,places=8)

    def test_missing_input_all_numeric_blank_not_zero(self):
        row=e.missing_row('00123')
        self.assertTrue(all(np.isnan(row[k]) for k in e.NUMERIC))
        self.assertTrue(all(e.cell(row[k])=='' for k in e.NUMERIC))
        self.assertTrue(all(row[k]=='missing_upstream_input' for k in e.STATUSES))
        self.assertEqual(e.cell(0.),'0.0')

    def test_case_ids_exact_strings_and_order(self):
        cols, rows=e.exact_join(['case_id','original'],
            [{'case_id':'00123','original':'0.000'},{'case_id':'123','original':''}],
            ['case_id','v2_value'],[{'case_id':'00123','v2_value':'1'},
                                  {'case_id':'123','v2_value':''}])
        self.assertEqual([r['case_id'] for r in rows],['00123','123'])
        self.assertEqual([r['original'] for r in rows],['0.000',''])
        with self.assertRaises(ValueError):
            e.exact_join(['case_id'],[{'case_id':'00123'}],['case_id','v2'],[{'case_id':'123','v2':1}])
        with self.assertRaises(ValueError):
            e.validate_ids([{'case_id':'1'},{'case_id':'1'}])

    def test_additional_cannot_overwrite_V1(self):
        with self.assertRaises(ValueError):
            e.exact_join(['case_id','anterior_amplitude'],
                [{'case_id':'001','anterior_amplitude':'0.02'}],
                ['case_id','anterior_amplitude'],
                [{'case_id':'001','anterior_amplitude':'99'}])

    def test_join_leaves_every_V1_cell_untouched(self):
        original=[{'case_id':'001','value':'NaN','path':'relative/cache.npz','status':'failed'},
                  {'case_id':'002','value':'-0.000','path':'','status':'completed'}]
        columns=['case_id','value','path','status']
        _, merged=e.exact_join(columns,original,['case_id','v2'],
                              [{'case_id':'001','v2':''},{'case_id':'002','v2':'2'}])
        self.assertEqual([{k:r[k] for k in columns} for r in merged],original)


if __name__=='__main__':
    unittest.main(verbosity=2)
