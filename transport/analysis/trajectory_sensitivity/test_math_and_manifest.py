#!/usr/bin/env python3
import importlib.util
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('raw',HERE/'reanalyze_45_raw_traj.py')
raw=importlib.util.module_from_spec(spec); spec.loader.exec_module(raw)

class TrajectoryAuditTest(unittest.TestCase):
    def test_unwrap_and_drift(self):
        n=15
        t=np.arange(n)
        cells=np.broadcast_to(np.diag([10.,10.,10.]),(n,3,3)).copy()
        symbols=np.array(['Na','Na','O','P'])
        masses=np.array([23.,23.,16.,31.])
        unwrapped=np.zeros((n,4,3),float)
        # Na crosses PBC, independent framework translation occurs
        unwrapped[:,0,0]=8.+.6*t
        unwrapped[:,1,0]=3.+.3*t
        unwrapped[:,2,0]=4.+.03*t
        unwrapped[:,3,0]=6.+.03*t
        p=unwrapped%10.
        corr,dc,max_after,max_before,drift=raw.unwrap_with_framework_drift(p,cells,np.array([True]*3),masses,symbols)
        self.assertAlmostEqual(dc,0.)
        self.assertLess(max_after,.1)
        self.assertGreater(max_before,.9)
        self.assertTrue(np.allclose(corr[:,0,0]-corr[0,0,0],.57*t,atol=1e-10))
        self.assertTrue(np.allclose(corr[:,1,0]-corr[0,1,0],.27*t,atol=1e-10))
        self.assertTrue(np.allclose(drift[:,0],.03*t,atol=1e-10))
    def test_time_origin_msd(self):
        n=101
        x=np.zeros((n,2,3),float)
        x[:,0,0]=np.arange(n)*.1
        x[:,1,0]=np.arange(n)*.2
        d=raw.ta_msd(x,.02)
        self.assertEqual(int(d.iloc[0].lag_frames),5)
        self.assertAlmostEqual(float(d.iloc[0].lag_ps),.1)
        self.assertAlmostEqual(float(d.iloc[0].msd_A2),(.5**2+1.**2)/2)
        self.assertEqual(int(d.iloc[0].n_time_origins),n-5)
    def test_geometry_and_conversion(self):
        x=np.arange(0,15.1,.1)
        msd=x*6*.05 # D=0.05 A^2/ps = 5e-6 cm2/s
        result=raw.regression(x,msd)
        self.assertAlmostEqual(result['D_cm2_s'],5e-6,places=12)
        self.assertAlmostEqual(result['R2'],1.)
    def test_manifests_have_45_runs(self):
        aug=pd.read_csv(HERE.parents[2]/'transport/raw_trajectory_manifest/frozen_provenance/AUGUST_TRAJECTORIES_SHA256.tsv',sep='\t')
        octo=pd.read_csv(HERE.parents[2]/'transport/raw_trajectory_manifest/frozen_provenance/OCTOBER_TRAJECTORIES_SHA256.tsv',sep='\t')
        self.assertEqual((aug.role=='original_finalist').sum(),15)
        self.assertEqual(len(octo),30)
        ids={(r.finalist,int(r.temperature_K),int(r.seed_label)) for r in octo.itertuples(index=False)}
        ids.update((r.finalist,int(r.temperature_K),20260810) for r in aug.loc[aug.role=='original_finalist'].itertuples(index=False))
        self.assertEqual(len(ids),45)
        ref=pd.read_csv(HERE/'reference_tamsd_paths.csv')
        self.assertEqual(len(ref),15)
        for r in ref.itertuples(index=False):
            p=HERE.parents[2]/r.repository_relative_path
            self.assertTrue(p.is_file(),str(p))

if __name__=='__main__': unittest.main()
