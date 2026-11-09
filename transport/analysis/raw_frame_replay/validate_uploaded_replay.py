#!/usr/bin/env python3
"""Read-only scientific consistency audit of the 45-run raw-frame replay output.

This verifies the already-generated replay tables against frozen repository manifests,
fixed-window MSD fits, and complete condition-grid integrity. It does not read raw
ASE binaries or run molecular dynamics.
"""
from pathlib import Path
import argparse,hashlib,json,math
import numpy as np
import pandas as pd
KB = 8.617333262145e-5

def run(data:Path,repo:Path):
    data=Path(data);repo=Path(repo)
    master=pd.read_csv(repo/'transport/results/replicate_md_45_run_combined.csv')
    raw=pd.read_csv(data/'RAW_FRAME_45_RECOMPUTED_DIFFUSIVITY.csv')
    integrity=pd.read_csv(data/'RAW_FRAME_INTEGRITY_45.csv')
    arr=pd.read_csv(data/'RAW_FRAME_15_SEED_ARRHENIUS.csv')
    metadata=json.loads((data/'RAW_FRAME_AUDIT_STATUS.json').read_text())
    expected={(f,t,s) for f in ['F1','F2','F3','F4','F5'] for t in [600,800,1000] for s in [20260810,20260811,20260812]}
    def check_grid(df,temp='temperature_K'):
        k=[(str(x.finalist),int(getattr(x,temp)),int(x.seed)) for x in df.itertuples(index=False)]
        assert len(k)==45 and len(set(k))==45 and set(k)==expected,(len(k),len(set(k)),set(k)^expected)
    check_grid(raw)
    check_grid(integrity)
    check_grid(master,temp='target_temperature_K')
    assert len(arr)==15 and len({(r.finalist,int(r.seed)) for r in arr.itertuples(index=False)})==15
    assert metadata['archive_count']==6 and metadata['verified_45_members']==45
    assert bool(metadata['raw_frame_passes_completed'])
    assert all(integrity.sha256_pass.astype(str).str.lower()=='true')
    assert set(integrity.archive)==set(raw.source_archive) and len(set(integrity.archive))==6
    aug=pd.read_csv(repo/'transport/raw_trajectory_manifest/frozen_provenance/AUGUST_TRAJECTORIES_SHA256.tsv',sep='\t')
    aug=aug.query('role == "original_finalist"').copy();aug['seed_label']=20260810
    octo=pd.read_csv(repo/'transport/raw_trajectory_manifest/frozen_provenance/OCTOBER_TRAJECTORIES_SHA256.tsv',sep='\t')
    expected_manifest=pd.concat([aug,octo],ignore_index=True)
    source_map=pd.read_csv(repo/'transport/analysis/trajectory_sensitivity/reference_tamsd_paths.csv')
    original_tamsd={(r.finalist,int(r.temperature_K),int(r.seed)): repo/r.repository_relative_path for r in source_map.itertuples(index=False)}
    assert len(expected_manifest)==45
    for r in raw.itertuples(index=False):
        m=master.query('finalist==@r.finalist and target_temperature_K==@r.temperature_K and seed==@r.seed')
        assert len(m)==1
        m=m.iloc[0]
        assert np.isclose(r.primary_D_cm2_s,m.D_Na_cm2_s,rtol=1e-12,atol=0)
        assert np.isclose(r.primary_R2,m.D_fit_R2,rtol=1e-12,atol=0)
        assert np.isclose(r.D_window_CV,m.D_window_CV,rtol=1e-12,atol=0)
        assert r.sampling_assessment==m.sampling_assessment
        assert np.isclose(r.mean_temperature_production_K,m.production_temperature_mean_K,rtol=1e-12,atol=1e-9)
        member=expected_manifest.query('finalist==@r.finalist and temperature_K==@r.temperature_K and seed_label==@r.seed')
        assert len(member)==1
        member=member.iloc[0]
        assert r.member_path==member.member_path and r.verified_member_sha256==member.member_sha256
        assert r.source_archive==member.archive
        assert int(r.n_frames)==1251 and int(r.n_Na)>0 and int(r.n_framework)>0
        assert int(r.n_Na)+int(r.n_framework)==int(r.n_atoms)
        assert r.campaign==('August' if r.seed==20260810 else 'October')
        assert r.cell_max_change_A<=.01 and r.Na_max_fractional_step_after_mic <.5
        assert np.isclose(r.primary_D_cm2_s,r.primary_slope_A2_ps/6*1e-4,rtol=1e-14,atol=0)
        stem=f'{r.finalist}_{r.temperature_K}K_seed{r.seed}'
        tamsd=pd.read_csv(data/'TAMSD'/f'{stem}.csv')
        timeseries=pd.read_csv(data/'FRAME_TIMESERIES'/f'{stem}.csv')
        fitwindow=pd.read_csv(data/'FIT_WINDOWS'/f'{stem}.csv')
        assert len(timeseries)==1251
        assert abs(timeseries.time_ps.iloc[0])<1e-10 and np.isclose(timeseries.time_ps.iloc[-1],25,atol=1e-9)
        assert np.isclose(float(timeseries.time_ps.diff().iloc[1:].mean()),.02,atol=1e-10)
        assert int(timeseries.production.astype(str).str.lower().eq('true').sum())==1001
        assert (tamsd.msd_A2>0).all() and (tamsd.n_time_origins>0).all()
        assert list(fitwindow.window.astype(str))==['2-6','4-8','6-10','8-12','10-14']
        subset=tamsd[(tamsd.lag_ps>=4)&(tamsd.lag_ps<=14)]
        slope,intercept=np.polyfit(subset.lag_ps,subset.msd_A2,1)
        assert np.isclose(slope,r.primary_slope_A2_ps,atol=1e-9,rtol=1e-9)
        assert np.isclose(intercept,r.primary_intercept_A2,atol=1e-8,rtol=1e-9)
        for w in fitwindow.itertuples(index=False):
            lo,hi=map(float,w.window.split('-'))
            sel=tamsd[(tamsd.lag_ps>=lo)&(tamsd.lag_ps<=hi)]
            a,b=np.polyfit(sel.lag_ps,sel.msd_A2,1)
            assert np.isclose(a,w.slope_A2_ps,rtol=1e-9,atol=1e-9)
            assert np.isclose(a/6*1e-4,w.D_cm2_s,rtol=1e-9,atol=1e-14)
        if r.seed==20260810:
            assert r.august_stored_TAMSD_match=='yes'
            known=pd.read_csv(original_tamsd[(str(r.finalist),int(r.temperature_K),int(r.seed))])
            assert len(known)==len(tamsd) and np.allclose(known.msd_A2,tamsd.msd_A2,rtol=1e-5,atol=1e-6)
    assert all(raw.reference_D_within_1pct.astype(str).str.lower()=='true')
    assert all(raw.reference_assessment_matches.astype(str).str.lower()=='true')
    for r in arr.itertuples(index=False):
        sub=raw.query('finalist==@r.finalist and seed==@r.seed').sort_values('temperature_K')
        xx=1/sub.mean_temperature_production_K.to_numpy(float)
        yy=np.log(sub.primary_D_cm2_s.to_numpy(float))
        sl,inter=np.polyfit(xx,yy,1)
        Ea=-sl*KB
        r2=1-np.sum((yy-(sl*xx+inter))**2)/np.sum((yy-yy.mean())**2)
        assert np.isclose(Ea,r.Ea_eV,rtol=1e-10,atol=1e-12)
        assert np.isclose(r2,r.R2,rtol=1e-10,atol=1e-10)
        assert bool(r.reportable)==bool(Ea>0 and r2>=.90)
        assert bool(r.all_D_preliminary_qc_pass)
    assert len(raw)==45 and (raw.sampling_assessment=='PRELIMINARY_DIFFUSION_SIGNAL_USABLE').all()
    assert int(arr.reportable.sum())==7
    assert raw.august_stored_TAMSD_match.eq('yes').sum()==15
    relative=np.abs((raw.primary_D_cm2_s-raw.original_D_cm2_s)/raw.original_D_cm2_s)
    assert np.max(relative)<1e-12 and np.isclose(np.max(relative),metadata['max_absolute_relative_D_diff'],rtol=1e-9,atol=1e-15)
    nonmon=[]
    for (f,seed),g in raw.groupby(['finalist','seed']):
        if np.any(np.diff(g.sort_values('temperature_K').primary_D_cm2_s.to_numpy())<=0):nonmon.append([f,int(seed)])
    assert len(nonmon)==4
    by800=[]
    for f,g in raw.query('temperature_K == 800').groupby('finalist'):
        vals=g.primary_D_cm2_s.to_numpy()
        by800.append({'finalist':f,'mean_D800_cm2_s':float(vals.mean()),'sd_population':float(vals.std(ddof=0)),'sd_sample':float(vals.std(ddof=1)),
            'cv_population':float(vals.std(ddof=0)/vals.mean()),'cv_sample':float(vals.std(ddof=1)/vals.mean()),
            'min_D800_cm2_s':float(vals.min()),'max_D800_cm2_s':float(vals.max())})
    max_diff=float(np.max(relative));med_diff=float(np.median(relative))
    stats={
        'status':'PASS', 'audit_kind':'independent arithmetic and manifest cross-check of uploaded outputs, not new raw ASE archive decoding',
        'real_archive_replay_reported_by_Mac':bool(metadata['raw_frame_passes_completed']),
        'uploaded_file_count':int(sum(1 for p in data.rglob('*') if p.is_file())),
        'trajectory_count':len(raw),'archived_members_sha256_matched_against_frozen_manifest':45,
        'seed_fits':len(arr),'seed_fits_accepted':int(arr.reportable.sum()),
        'nonmonotonic_seed_series':nonmon,'august_tamsd_reproduced':15,
        'max_absolute_rel_D_diff':max_diff,'median_absolute_rel_D_diff':med_diff,
        'grid_fully_reconciled':True,'sampling_qc_pass':int((raw.sampling_assessment=='PRELIMINARY_DIFFUSION_SIGNAL_USABLE').sum()),
        'simulation_frame_count_each':1251,'fit_window_count_each':5,
        'D800':by800,
        'source_zip_sha256_recorded': 'bfd67d8d13aa9ee34443f253d0f1fa98d1d478cef5bcf3b51df59a5773ece386',
    }
    print(json.dumps(stats,indent=2))
    return stats

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--output',type=Path)
 args=p.parse_args();x=run(args.data,args.repo)
 if args.output: args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(x,indent=2)+'\n')
