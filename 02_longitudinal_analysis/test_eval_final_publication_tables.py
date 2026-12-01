import unittest
import numpy as np
import pandas as pd
import eval_final_publication_tables as p

class PublicationChecks(unittest.TestCase):
    def test_class_weight_presets(self):
        self.assertEqual(p.MODELS['L2_LogReg_Unweighted'],(1.,None))
        self.assertEqual(p.MODELS['L2_LogReg_Unweighted_C0.1'],(.1,None))
        self.assertEqual(p.MODELS['L2_LogReg_Balanced'],(1.,'balanced'))

    def test_ece_boundaries_and_empty_bins(self):
        y=np.array([0,1]);score=np.array([0.,1.]);ece,b=p.ece_bins(y,score)
        self.assertEqual(ece,0);self.assertEqual(sum(r['n'] for r in b),2)
        self.assertEqual(b[0]['n'],1);self.assertEqual(b[-1]['n'],1)

    def test_ece_known_value(self):
        ece,_=p.ece_bins(np.array([0,1]),np.array([.2,.8]))
        self.assertAlmostEqual(ece,.2)

    def test_dca_controls(self):
        y=np.array([0,0,1,1]);q=np.array([.1,.2,.8,.9]);r=p.dca(y,q,.5)
        self.assertEqual(r['net_benefit'],.5);self.assertEqual(r['treat_all'],0);self.assertEqual(r['treat_none'],0)

    def test_calibration_identity_on_fractional_expected_outcomes(self):
        # The binomial calibration equations also accept expected event rates.
        q=np.linspace(.05,.95,100);r,b,f=p.calibration(q,q)
        self.assertAlmostEqual(r['calibration_intercept'],0,places=6)
        self.assertAlmostEqual(r['calibration_slope'],1,places=6)
        self.assertAlmostEqual(r['intercept_slope1'],0,places=6)
        self.assertEqual(sum(x['n'] for x in f),100)

    def test_covariate_rank_and_constants(self):
        d=pd.DataFrame({'a':[1,2,3,4],'twice':[2,4,6,8],'constant':[1]*4})
        k,c,r=p.independent_covariates(d,['a','twice','constant'])
        self.assertEqual(k,['a']);self.assertEqual(c,['constant']);self.assertEqual(r,['twice'])

    def test_pathology_mutual_exclusive_priority(self):
        self.assertEqual(p.four_pathology(['腺肌症，宫腔积液，子宫肌瘤'])[0],'adenomyosis')
        self.assertEqual(p.four_pathology(['宫腔积液，子宫肌瘤'])[0],'cavity_affecting_lesion')
        self.assertEqual(p.four_pathology(['子宫肌瘤'])[0],'ordinary_fibroid_or_non_cavity')
        self.assertEqual(p.four_pathology(['未见肌瘤及息肉'])[0],'none')

    def test_uncertain_adenomyosis_not_definite(self):
        self.assertEqual(p.four_pathology(['不除外腺肌症']),('none',True))
        self.assertEqual(p.four_pathology(['考虑腺肌病，宫腔积液']),('cavity_affecting_lesion',True))
        self.assertEqual(p.four_pathology(['考虑腺肌病，但存在腺肌症']),('adenomyosis',True))

    def test_submucosal_qualifier_and_negation(self):
        self.assertEqual(p.four_pathology(['黏膜下肌瘤'])[0],'cavity_affecting_lesion')
        self.assertEqual(p.four_pathology(['未见粘膜下肌瘤'])[0],'none')

    def test_training_only_interaction_preprocessing(self):
        cols=['is_blastocyst',p.MSE,'anterior_ER_mean_paired']
        train=pd.DataFrame([[0,1,2],[1,2,4],[0,3,6],[1,4,8]],columns=cols)
        low=pd.DataFrame([[1,np.nan,5]],columns=cols);high=pd.DataFrame([[1,99999,99999]],columns=cols)
        x,_=p.design(train,low,cols,'Full-239',True);other,_=p.design(train,high,cols,'Full-239',True)
        np.testing.assert_array_equal(x,other)

    def test_delong_pair_identity(self):
        y=np.array([0,0,0,1,1,1]);q=np.array([.1,.5,.7,.4,.6,.9])
        self.assertEqual(p.h.delong(y,q,q)['p'],1)

    def test_public_feature_label(self):
        self.assertEqual(p.public({'feature':p.MSE}),{'feature':'ER-MSD'})

if __name__=='__main__':unittest.main(verbosity=2)
