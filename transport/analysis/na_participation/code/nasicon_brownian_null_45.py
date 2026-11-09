#!/usr/bin/env python3
"""Exploratory homogeneous Wiener-process reference; does NOT model NASICON hopping or host lattices.
Time-origin averaging on 1001 production frames with 0.02 ps timestep, lags 4,8,12 ps.
Number of Na atoms matched (66, 68, 69), top 7 atoms (ceil 10%).
"""
import argparse, csv, numpy as np
from pathlib import Path
rng=np.random.default_rng(20261026)
SIMS=1800
LAGS={4:200,8:400,12:600}
N=[66,68,69]
all_null={(lag,n):[] for lag in LAGS for n in N}
all_eff={(lag,n):[] for lag in LAGS for n in N}
for start in range(0,SIMS,12):
 batch=min(12,SIMS-start)
 steps=rng.standard_normal((batch,1000,69,3),dtype=np.float32)
 traj=np.concatenate([np.zeros((batch,1,69,3),dtype=np.float32),np.cumsum(steps,axis=1)],axis=1)
 for lag,frames in LAGS.items():
  diff=traj[:,frames:,:,:]-traj[:,:-frames,:,:]
  msd=np.mean(np.sum(diff*diff,axis=-1),axis=1,dtype=np.float64)
  for n in N:
   v=msd[:,:n];k=int(np.ceil(n*0.10));sortedv=np.sort(v,axis=1)
   shares=(sortedv[:,-k:].sum(axis=1)/v.sum(axis=1))
   ef=((v.sum(axis=1)**2)/(np.sum(v*v,axis=1)*n))
   all_null[lag,n].extend(shares.tolist());all_eff[lag,n].extend(ef.tolist())
p=argparse.ArgumentParser(description='Generate Brownian reference in a separate output directory')
p.add_argument('--output-dir',type=Path,required=True)
a=p.parse_args()
a.output_dir.expanduser().resolve().mkdir(parents=True,exist_ok=True)
output=a.output_dir.expanduser().resolve()/'NASICON_45_BROWNIAN_REFERENCE.csv'
with output.open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['lag_ps','n_na','top_k','n_simulations','mean_share','median_share','run_025','run_975','three_seed_median_025','three_seed_median_975','median_effective_ion_fraction'])
 print('Brownian model reference: independent 3D Gaussian increments; 1001 frames; 1800 trajectories each group')
 for lag in LAGS:
  for n in N:
   a=np.asarray(all_null[lag,n]); k=int(np.ceil(n*0.1));b=rng.choice(a,size=(150000,3),replace=True);bm=np.median(b,axis=1);
   rec=[lag,n,k,len(a),float(a.mean()),float(np.median(a)),*np.quantile(a,[.025,.975]).tolist(),*np.quantile(bm,[.025,.975]).tolist(),float(np.median(all_eff[lag,n]))]
   w.writerow(rec)
   print('lag=%2d n=%2d k=%d mean=%.4f median=%.4f interval[%.4f, %.4f] 3-seed median interval[%.4f,%.4f] eff=%.3f'%(rec[0],rec[1],rec[2],rec[4],rec[5],rec[6],rec[7],rec[8],rec[9],rec[10]))
