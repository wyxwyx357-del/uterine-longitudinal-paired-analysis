"""In-memory tests; no patient input, files, R2 or feature extraction calls."""
import sys
sys.dont_write_bytecode=True
import io,json,unittest
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,balanced_accuracy_score
import eval_stage_a_classifier as e


class EvaluationTests(unittest.TestCase):
    def test_primary_outcome_rules(self):
        self.assertEqual(e.outcomes('移植','是','是')[0],1)
        self.assertEqual(e.outcomes('移植','是','否')[0],0)
        self.assertEqual(e.outcomes('移植','否','-')[0],0)
        self.assertTrue(np.isnan(e.outcomes('移植','是','-')[0]))
        self.assertTrue(np.isnan(e.outcomes('','','')[0]))

    def test_nonstandard_outcome_never_forced(self):
        self.assertTrue(np.isnan(e.outcomes('移植','是','异位妊娠')[0]))
        self.assertTrue(np.isnan(e.outcomes('移植','1','-')[0]))
        self.assertTrue(np.isnan(e.outcomes('移植','其他','是')[1]))

    def test_checked_embryo_overrides_video_label(self):
        self.assertEqual(e.embryo('1-4BB','细胞胚')['is_blastocyst'],1)
        self.assertEqual(e.embryo('1-CP，2-12CⅡ','囊胚')['is_blastocyst'],0)
        self.assertEqual(e.embryo('1-CP，2-12CⅡ','囊胚')['embryo_count'],2)

    def test_mixed_and_count_by_entries(self):
        r=e.embryo('1-早囊，2-12CⅡ','细胞胚')
        self.assertEqual(r['embryo_group'],'mixed');self.assertEqual(r['is_blastocyst'],1)
        self.assertEqual(e.embryo('2-4BB')['embryo_count'],1)
        self.assertEqual(e.embryo('1-4CⅢ')['embryo_group'],'cleavage')

    def test_video_fallback_only_if_clinical_empty(self):
        self.assertEqual(e.embryo('','囊胚')['is_blastocyst'],1)
        self.assertTrue(np.isnan(e.embryo('未知','囊胚')['is_blastocyst']))
        self.assertTrue(np.isnan(e.embryo('','囊胚')['embryo_count']))

    def test_units_and_irregular_motion(self):
        self.assertEqual(e.numeric('31岁'),31)
        self.assertEqual(e.numeric('12.4mm'),12.4)
        self.assertEqual(e.numeric('3.2ml'),3.2)
        self.assertEqual(e.numeric('正向运动2次/分','motion'),2)
        self.assertEqual(e.numeric('2次/分','motion'),2)
        self.assertTrue(np.isnan(e.numeric('混杂运动','motion')))
        self.assertTrue(np.isnan(e.numeric('未检出动脉频谱')))
        self.assertTrue(np.isnan(e.numeric('271.8','bmi')))

    def test_same_name_unflagged_never_merge(self):
        frame=pd.DataFrame([dict(_name='synthetic_A',_repeat_flag=False,_time=pd.Timestamp('2024-01-01'),_order=1,age_years=30,bmi=22),dict(_name='synthetic_A',_repeat_flag=False,_time=pd.Timestamp('2025-01-01'),_order=2,age_years=31,bmi=22)])
        out,_=e.assign_uids(frame);self.assertEqual(out['patient_uid'].nunique(),2)
        self.assertNotIn('_name',out)

    def test_flagged_BMI_microchange_merges(self):
        frame=pd.DataFrame([dict(_name='synthetic_A',_repeat_flag=True,_time=pd.Timestamp('2024-01-01'),_order=1,age_years=30,bmi=22),dict(_name='synthetic_A',_repeat_flag=True,_time=pd.Timestamp('2025-01-01'),_order=2,age_years=31,bmi=22.8)])
        out,_=e.assign_uids(frame);self.assertEqual(out['patient_uid'].nunique(),1)
        frame.loc[1,'bmi']=26;out,audit=e.assign_uids(frame)
        self.assertEqual(out['patient_uid'].nunique(),2);self.assertEqual(audit['incompatible_flagged_pair_reasons']['BMI_mismatch'],1)

    def test_age_year_and_missing_BMI(self):
        a=dict(age_years=30,bmi=np.nan,_time=pd.Timestamp('2024-01-01'))
        b=dict(age_years=31,bmi=30,_time=pd.Timestamp('2025-01-01'))
        self.assertTrue(e.compatible(a,b)[0]);b['age_years']=40;self.assertFalse(e.compatible(a,b)[0])

    def test_bootstrap_does_not_flip_low_AUC(self):
        y=np.array([0,0,0,0,1,1,1,1]);score=np.array([4,5,6,7,0,1,2,3])
        draws=e.bootstrap_metrics(y,score,bootstraps=200,probability=False)
        self.assertTrue((draws[:,0]==0).all())

    def test_tied_score_bin_metrics_match_sklearn(self):
        y=np.array([0,1,0,1,1,0]);p=np.array([.2,.2,.8,.8,.8,.4])
        levels=np.unique(p)[::-1]
        pos=np.array([(p[y==1]==v).sum() for v in levels]);neg=np.array([(p[y==0]==v).sum() for v in levels])
        actual=e.count_metrics(pos,neg,levels)[0]
        expected=[roc_auc_score(y,p),average_precision_score(y,p),brier_score_loss(y,p),balanced_accuracy_score(y,p>=.5)]
        np.testing.assert_allclose(actual,expected,atol=1e-14,rtol=0)

    def test_V1_V2_amplitude_collinearity_guard(self):
        with self.assertRaises(ValueError):e.validate_set(['anterior_amplitude','v2_posterior_robust_amplitude'])
        for features in e.SETS.values():e.validate_set(features)

    def test_fold_only_preprocessing(self):
        pipeline=e.make_model('L2_LogReg')
        train=np.array([[1.],[3.],[np.nan],[2.]]);y=np.array([0,1,0,1])
        pipeline.fit(train,y)
        self.assertEqual(pipeline.named_steps['imputer'].statistics_[0],2)
        self.assertEqual(pipeline.named_steps['scaler'].mean_[0],2)
        pipeline.predict_proba(np.array([[999.]]))
        self.assertEqual(pipeline.named_steps['imputer'].statistics_[0],2)

    def test_HGB_keeps_native_missing_values(self):
        model=e.make_model('Shallow_HGB')
        self.assertFalse(hasattr(model,'named_steps'))
        x=np.arange(60,dtype=float).reshape(-1,1);x[::4]=np.nan;y=np.tile([0,1],30)
        p=e.fit_predict('Shallow_HGB',x,y,np.array([[np.nan],[12.]]))
        self.assertTrue(np.isfinite(p).all())

    def test_first_eligible_vs_first_all(self):
        frame=pd.DataFrame([dict(patient_uid=0,_time=pd.Timestamp('2024-01-01'),_order=1,screen='保留',nontransfer=False,clinical_pregnancy=np.nan,a0_status='completed'),dict(patient_uid=0,_time=pd.Timestamp('2025-01-01'),_order=2,screen='保留',nontransfer=False,clinical_pregnancy=1.,a0_status='completed')])
        primary,strict,all_cycles=e.cohorts(frame)
        self.assertEqual(len(primary),1);self.assertEqual(len(strict),0);self.assertEqual(len(all_cycles),1)

    def test_group_split_has_no_patient_overlap(self):
        groups=np.repeat(np.arange(20),2);y=np.tile([0,1],20);x=np.zeros((40,1))
        splitter=e.StratifiedGroupKFold(5,shuffle=True,random_state=e.SEED)
        for a,b in splitter.split(x,y,groups):self.assertFalse(set(groups[a])&set(groups[b]))

    def test_forbidden_clinical_columns_not_selected(self):
        for name in ['视频目录妊娠结局','临床_描述','临床_诊断','视频完整路径','视频原姓名字段']:
            self.assertNotIn(name,e.FIELD_MAP)



class ExplicitDedupTests(unittest.TestCase):
    def test_duplicate_without_override_is_rejected(self):
        rows=[dict(case_id='SYNTH_CASE_01'),dict(case_id='SYNTH_CASE_01')]
        with self.assertRaises(ValueError):
            e.deduplicate_records(rows)

    def test_synthetic_override_selects_exact_row(self):
        rows=[dict(case_id='SYNTH_CASE_01',value='first'),dict(case_id='SYNTH_CASE_02'),dict(case_id='SYNTH_CASE_01',value='last')]
        rule={'expected_raw_rows':3,'expected_unique_exams':2,'duplicates':[{'case_id':'SYNTH_CASE_01','data_row_positions':[1,3],'keep_data_row':3}]}
        selected=e.deduplicate_records(rows,rule)
        self.assertEqual([i for i,row in selected],[2,3])
        self.assertEqual(selected[-1][1]['value'],'last')

    def test_wrong_synthetic_positions_are_rejected(self):
        rows=[dict(case_id='SYNTH_CASE_01'),dict(case_id='SYNTH_CASE_01')]
        rule={'duplicates':[{'case_id':'SYNTH_CASE_01','data_row_positions':[1,3],'keep_data_row':1}]}
        with self.assertRaises(ValueError):
            e.deduplicate_records(rows,rule)

if __name__=='__main__':
    stream=io.StringIO();result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    print(json.dumps({'status':'PASS' if result.wasSuccessful() else 'FAIL','tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors)}))
    if not result.wasSuccessful():
        print(__import__('re').sub(r'[A-Za-z]:[\\/][^\n]*','<PATH>',stream.getvalue()))
        raise SystemExit(1)
