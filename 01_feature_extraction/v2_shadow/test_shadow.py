"""Synthetic numeric invariants; no real patient cache is opened by these tests."""
import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from unittest.mock import patch
from v2_shadow import features as f
from v2_shadow.common import filtered_runs,band_limited_signal,icc_a1,digest,load_npz,compute_spacetime
from v2_shadow.controls import geometry_texture,image_sequence
from v2_shadow.perturbations import jitter,dropped_sections
from v2_shadow.protocol import SEEDS

def fixture():
    _,grid,_=geometry_texture(33);p=np.vstack((grid['A_points'],grid['B_points']));t=np.arange(201)*.2
    corrected=np.repeat(p[None],len(t),axis=0).astype(float)
    corrected[:,:,1]=170+(corrected[:,:,1]-170)*(1+.02*np.sin(2*np.pi*t[:,None]/30))
    n,k=corrected.shape[:2]
    tracks=dict(corrected=corrected,time_s=t,target_valid=np.ones((n,k),bool),step_valid=np.ones((n,k),bool),segment_id=np.zeros((n,k),int),pose_epoch=np.zeros(n,int),pose_valid=np.ones(n,bool))
    tracks['step_valid'][0]=False
    return tracks,grid,compute_spacetime(tracks,grid,interval_s=2.)

class ShadowTests(unittest.TestCase):
    def test_exact_frozen_M1_failure_is_missing_not_zero(self):
        from v2_shadow import common
        tracks,grid,maps=fixture();diagnostics={}
        with patch.object(common,'count_map',side_effect=ValueError('Smoothing span exceeds the continuous input run')):
            result=common.v1_features(maps,diagnostics=diagnostics)
            self.assertTrue(np.isnan(result['V1_M1_rate']))
            self.assertEqual(diagnostics['M1_status'],'failed_frozen_smoothing_boundary')
        with patch.object(common,'count_map',side_effect=ValueError('unrecognized failure')):
            with self.assertRaises(ValueError):common.v1_features(maps,diagnostics={})

    def test_truth_cannot_calibrate_noise(self):
        from v2_shadow.synthetic_runner import thresholds_from_measured
        with self.assertRaises(ValueError):thresholds_from_measured([dict(kind='rigid_motion_perfect',origin='ground_truth',samples=np.zeros(5))])

    def test_filter_runs_and_pooling(self):
        t=np.arange(300)*.2;x=np.sin(2*np.pi*t/30);valid=np.ones(300,bool);valid[100:110]=False
        maps={'epsilon':x[:,None,None],'A':(x/2)[:,None,None],'valid_mask':valid[:,None,None],'interval_center_s':t}
        with patch.object(f,'band_limited_signal',wraps=band_limited_signal) as call:out=f.epsilon_filtered(maps)[:,0,0]
        self.assertEqual(call.call_count,2);self.assertTrue(np.isnan(out[100:110]).all())
        blocks=[band_limited_signal(x[:100],t[:100]),band_limited_signal(x[110:],t[110:])]
        pooled=f.pooled_statistics(blocks);allx=np.concatenate(blocks)
        self.assertAlmostEqual(pooled[0],np.sqrt(sum(len(b)*np.std(b)**2 for b in blocks)/len(allx)))
        self.assertAlmostEqual(pooled[1],1.4826*np.median(abs(allx-np.median(allx))))
        self.assertAlmostEqual(pooled[2],np.quantile(abs(allx),.9))

    def test_all_survivors_and_span(self):
        s=np.arange(5)/4;values=np.array([1.,100.,2.,np.nan,3.])
        self.assertEqual(f.aggregate(values,s,.8,0,'mean'),26.5)
        self.assertEqual(f.aggregate(values,s,.8,.7,'median'),2.5)
        short=np.array([1.,2.,3.,np.nan,np.nan])
        self.assertTrue(np.isfinite(f.aggregate(short,s,.6,0,'mean')))
        self.assertTrue(np.isnan(f.aggregate(short,s,.6,.7,'mean')))

    def test_fisher_weight_clip(self):
        t=np.arange(281)*.2;af=np.full((281,2,1),np.nan);weights=[];z=[]
        for a,b,r in [(0,100,1.),(110,281,-.4)]:
            u=np.linspace(-1,1,b-a);u-=u.mean();u/=np.linalg.norm(u)
            v=np.cos(np.arange(b-a)*.7);v-=v.mean();v-=u*np.dot(u,v);v/=np.linalg.norm(v)
            af[a:b,0,0]=u;af[a:b,1,0]=r*u+np.sqrt(max(0,1-r*r))*v
            weights.append(b-a-3);z.append(np.arctanh(np.clip(r,-1+1e-7,1-1e-7)))
        maps=dict(interval_center_s=t,interval_start_s=t-1,interval_end_s=t+1)
        got,_,_=f.correlation_pairs(af,maps)
        self.assertAlmostEqual(got[0],np.tanh(np.average(z,weights=weights)),places=10)

    def test_exact_filtered_runs_reuse(self):
        tracks,grid,maps=fixture()
        self.assertIs(f.filtered_runs,filtered_runs)
        with patch.object(f,'filtered_runs',wraps=filtered_runs) as fn:
            f.evaluate(maps,tracks,grid)
        self.assertEqual(fn.call_count,1)

    def test_pair_segment_ids_may_differ(self):
        tracks,grid,_=fixture();pair=grid['A_pair_ids'][0,5];tracks['segment_id'][:,pair[1]]=7
        values,counts=f.pair_length_statistics(tracks,grid)
        self.assertEqual(counts[0,5],1);self.assertTrue(np.isfinite(values[:,0,5]).all())
        tracks['segment_id'][100:,pair[1]]=8
        _,counts=f.pair_length_statistics(tracks,grid);self.assertEqual(counts[0,5],2)
        tracks['pose_epoch'][50:150]=1
        _,counts=f.pair_length_statistics(tracks,grid);self.assertEqual(counts[0,5],0)

    def test_no_invalid_step_or_pose_bridge(self):
        tracks,grid,_=fixture();pair=grid['A_pair_ids'][0,5]
        tracks['step_valid'][::25,pair[0]]=False
        _,counts=f.pair_length_statistics(tracks,grid);self.assertEqual(counts[0,5],0)
        tracks,grid,_=fixture();tracks['pose_valid'][::25]=False
        _,counts=f.pair_length_statistics(tracks,grid);self.assertFalse(counts.any())

    def test_ten_seed_determinism_and_original_hash(self):
        tracks,grid,maps=fixture()
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'tracks.npz';np.savez_compressed(p,**tracks);before=digest(p);original=load_npz(p)
            different=[]
            for seed in SEEDS:
                a=jitter(original,.25,seed,1);b=jitter(original,.25,seed,1)
                np.testing.assert_array_equal(a['corrected'],b['corrected']);different.append(a['corrected'][1,0,0])
                for key in ['target_valid','step_valid','segment_id','pose_epoch']:np.testing.assert_array_equal(a[key],original[key])
                np.testing.assert_array_equal(dropped_sections(maps,2,'random',seed,1),dropped_sections(maps,2,'random',seed,1))
            self.assertEqual(len(set(different)),10);self.assertEqual(digest(p),before)

    def test_icc_absolute_not_consistency(self):
        x=np.arange(10,dtype=float);self.assertAlmostEqual(icc_a1(x,x),1.)
        self.assertLess(icc_a1(x,x+5),.8)
        self.assertAlmostEqual(icc_a1([1,2,3],[2,2,4]),.75)
        self.assertAlmostEqual(icc_a1([1,2],[2,3]),.5)

    def test_static_undefined_correlation_not_zero_filled(self):
        t=np.arange(200)*.2;maps=dict(interval_center_s=t,interval_start_s=t-1,interval_end_s=t+1)
        r,duration,activity=f.correlation_pairs(np.zeros((200,2,4)),maps)
        self.assertTrue(np.isnan(r).all())
        self.assertTrue((duration>0).all());np.testing.assert_array_equal(activity,np.zeros(4))
        atf=f.active_time(np.zeros((200,2,4)),0.)
        self.assertEqual(atf['ant'],0.);self.assertEqual(atf['overlap'],0.)

    def test_warp_initial_frame_truth(self):
        spec=dict(texture=8101,duration=1,kind='travelling_wave',frequency=1.5,amplitude=.02,direction='C2F',coupling='independent')
        frames,t,poses,grid,points,truth=image_sequence(spec)
        _,_,texture=geometry_texture(8101)
        np.testing.assert_array_equal(frames[0],texture)
        np.testing.assert_allclose(truth['corrected'][0],points,rtol=0,atol=1e-10)

if __name__=='__main__':unittest.main(verbosity=2)
