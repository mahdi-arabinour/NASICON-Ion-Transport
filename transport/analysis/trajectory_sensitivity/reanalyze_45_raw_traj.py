#!/usr/bin/env python3
"""Independent, read-only Na transport analysis of 45 recovered ASE .traj files.

Uses the exact six previously checksum-verified August/October archives in place.
NO model inference, dynamics, CHGNet or Quantum ESPRESSO calculation occurs.
Maintains original frozen data and writes all new results to --out.

Requirements: Python 3.9+, numpy, pandas, ASE (pip install ase numpy pandas).
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

K_B = 8.617333262145e-5
WINDOWS = ((2.0,6.0),(4.0,8.0),(6.0,10.0),(8.0,12.0),(10.0,14.0))
EXPECTED_T = (600,800,1000)
EXPECTED_SEEDS = (20260810,20260811,20260812)


def file_sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for buf in iter(lambda:f.read(4*1024*1024),b''):
            h.update(buf)
    return h.hexdigest()


def regression(t, msd):
    t,msd=np.asarray(t,float),np.asarray(msd,float)
    if len(t)<3 or not np.all(np.isfinite(msd)):
        raise ValueError('Insufficient finite MSD points for requested fit')
    a,b=np.polyfit(t,msd,1)
    pred=a*t+b
    ss=np.sum((msd-msd.mean())**2)
    r2=1-np.sum((msd-pred)**2)/ss if ss>0 else np.nan
    return dict(slope_A2_ps=float(a),intercept_A2=float(b),R2=float(r2),D_cm2_s=float(a/6*1e-4))


def unwrap_with_framework_drift(positions, cells, pbc, masses, symbols):
    positions=np.asarray(positions,float); cells=np.asarray(cells,float)
    pbc=np.asarray(pbc,bool)
    cell0=cells[0]
    dc=float(np.max(np.abs(cells-cell0)))
    if dc>0.01:
        raise ValueError('Cell changed substantially: this unwrap assumes NVT fixed cell; max delta %.5g A'%dc)
    frac=positions@np.linalg.inv(cell0)
    incremental=np.diff(frac,axis=0)
    fractional_alias_peak=float(np.max(np.abs(incremental[:,symbols=='Na',:][:,:,pbc]))) if np.any(pbc) else 0.0
    incremental[:,:,pbc]-=np.round(incremental[:,:,pbc])
    corrected_steps_max=float(np.max(np.abs(incremental[:,symbols=='Na',:][:,:,pbc]))) if np.any(pbc) else 0.0
    unwrap=np.concatenate([frac[:1],frac[:1]+np.cumsum(incremental,axis=0)],axis=0)@cell0
    framework=symbols!='Na'
    if not np.any(framework) or not np.any(symbols=='Na'):
        raise ValueError('Trajectory missing Na or framework atoms')
    weights=masses[framework]/np.sum(masses[framework])
    com=np.einsum('tij,i->tj',unwrap[:,framework,:],weights)
    drift=com-com[0]
    return unwrap-drift[:,None,:],dc,corrected_steps_max,fractional_alias_peak,drift


def ta_msd(traces,dt_ps):
    """Multiple-time-origin MSD, matching retained CHGNet-MD analysis method."""
    n=len(traces)
    maxlag=int(.8*(n-1)); stride=max(1,int(round(.1/dt_ps)))
    rows=[]
    for lag in range(stride,maxlag+1,stride):
        d=traces[lag:]-traces[:-lag]
        sq=np.einsum('tij,tij->ti',d,d)
        over_origins=np.mean(sq,axis=1)
        rows.append(dict(lag_frames=lag,lag_ps=lag*dt_ps,msd_A2=float(over_origins.mean()),
                         msd_std_over_origins_A2=float(over_origins.std(ddof=0)),n_time_origins=len(over_origins)))
    return pd.DataFrame(rows)


def analyze_ase_trajectory(filename):
    try:
        from ase.io.trajectory import Trajectory
    except ModuleNotFoundError as exc:
        raise RuntimeError('ASE is required only for the raw-frame pass. Activate your MD Python environment or pip install ase.') from exc
    tr=Trajectory(str(filename),'r')
    try:
        n=len(tr)
        if n<300: raise ValueError('Unexpectedly short trajectory: %s frames'%n)
        first=tr[0]
        symbols=np.asarray(first.get_chemical_symbols())
        mass=np.asarray(first.get_masses(),float)
        atom_count=len(symbols)
        pbc=np.asarray(first.pbc,bool)
        if not np.all(pbc):
            raise ValueError('Expected periodic 3D NASICON cell; encountered pbc='+str(pbc))
        pos=np.empty((n,atom_count,3),float)
        cells=np.empty((n,3,3),float)
        Ts=np.full(n,np.nan,float)
        for i,frame in enumerate(tr):
            if len(frame)!=atom_count or not np.array_equal(np.asarray(frame.numbers),np.asarray(first.numbers)):
                raise ValueError('Atom ordering or atom count changes at frame %d'%i)
            pos[i]=frame.positions
            cells[i]=frame.cell.array
            try: Ts[i]=frame.get_temperature()
            except (ValueError,AttributeError,RuntimeError,KeyError): pass
    finally:
        tr.close()
    dt_ps=.02 # 2 fs timestep x logged every 10 steps, pinned protocol
    equiv_start=int(round(5.0/dt_ps))
    expected=1251 # (5 ps+20 ps)/0.02 ps + initial frame
    if n!=expected:
        raise ValueError('Frame count %s != frozen protocol expected %s'%(n,expected))
    cor,dc,alias,raw_jump,framework_drift=unwrap_with_framework_drift(pos,cells,pbc,mass,symbols)
    na=symbols=='Na'; framework=symbols!='Na'; oxygen=symbols=='O'
    prod=cor[equiv_start:]
    tamsd=ta_msd(prod[:,na,:],dt_ps)
    main=tamsd[(tamsd.lag_ps>=4)&(tamsd.lag_ps<=14)]
    primary=regression(main.lag_ps,main.msd_A2)
    vals=[]
    for lo,hi in WINDOWS:
        sub=tamsd[(tamsd.lag_ps>=lo)&(tamsd.lag_ps<=hi)]
        fit=regression(sub.lag_ps,sub.msd_A2)
        vals.append(dict(window=f'{lo:g}-{hi:g}',**fit))
    vpos=np.array([v['D_cm2_s'] for v in vals if np.isfinite(v['D_cm2_s']) and v['D_cm2_s']>0])
    cv=float(vpos.std(ddof=0)/vpos.mean()) if len(vpos)>=2 else float('nan')
    assessment=[]
    if primary['slope_A2_ps']<=0: assessment.append('NONPOSITIVE_SLOPE')
    if primary['R2']<.8: assessment.append('LOW_FIT_R2')
    if np.isfinite(cv) and cv>.5: assessment.append('HIGH_WINDOW_SENSITIVITY')
    if tamsd.msd_A2.iloc[-1]<1: assessment.append('LOW_NA_MSD')
    times=np.arange(n)*dt_ps
    sq_na=np.sum((cor[:,na,:]-cor[equiv_start,na,:])**2,axis=2).mean(axis=1)
    sq_fw=np.sum((cor[:,framework,:]-cor[equiv_start,framework,:])**2,axis=2).mean(axis=1)
    sq_o=np.sum((cor[:,oxygen,:]-cor[equiv_start,oxygen,:])**2,axis=2).mean(axis=1)
    final_na_dist=np.linalg.norm(cor[-1,na,:]-cor[equiv_start,na,:],axis=1)
    single=pd.DataFrame({'time_ps':times,'temperature_K':Ts,'Na_MSD_A2':sq_na,
        'framework_MSD_A2':sq_fw,'oxygen_MSD_A2':sq_o,'production':times>=5})
    summary={'n_frames':n,'n_atoms':atom_count,'n_Na':int(na.sum()),'n_framework':int(framework.sum()),
        'recorded_dt_ps':dt_ps,'cell_max_change_A':dc,'Na_max_fractional_step_after_mic':alias,
        'Na_max_unwrapped_fractional_step_pre_mic':raw_jump,
        'max_framework_drift_A':float(np.linalg.norm(framework_drift,axis=1).max()),
        'mean_temperature_production_K':float(np.nanmean(Ts[equiv_start:])) if np.isfinite(Ts[equiv_start:]).any() else float('nan'),
        'temperature_frame_fraction_valid':float(np.isfinite(Ts[equiv_start:]).mean()),
        'Na_MSD_end_A2':float(sq_na[-1]),'framework_MSD_end_A2':float(sq_fw[-1]),
        'Na_TAMSD_max_lag_A2':float(tamsd.msd_A2.iloc[-1]),
        'Na_net_displacement_gt_2A_fraction':float(np.mean(final_na_dist>2.0)),
        'Na_net_displacement_gt_4A_fraction':float(np.mean(final_na_dist>4.0)),
        'D_window_CV':cv,
        'sampling_assessment':('PRELIMINARY_DIFFUSION_SIGNAL_USABLE' if not assessment else 'REVIEW_'+';'.join(assessment)),
        **{'primary_'+k:v for k,v in primary.items()}}
    return summary,tamsd,single,pd.DataFrame(vals)


def fit_arrhenius(temp, Ds):
    if np.any(~np.isfinite(temp)) or np.any(~np.isfinite(Ds)) or np.any(np.asarray(Ds)<=0):
        return {'Ea_eV':np.nan,'R2':np.nan,'reportable':False}
    x=1/np.asarray(temp,float);y=np.log(np.asarray(Ds,float))
    a,b=np.polyfit(x,y,1)
    denom=np.sum((y-y.mean())**2)
    r2=1-np.sum((y-(a*x+b))**2)/denom if denom>0 else np.nan
    ea=-a*K_B
    return {'Ea_eV':float(ea),'R2':float(r2),'reportable':bool(ea>0 and r2>=.9)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archives-root',type=Path,required=True,help='Directory holding the six original external archive containers')
    ap.add_argument('--manifest-dir',type=Path,default=Path(__file__).resolve().parents[3]/'transport/raw_trajectory_manifest/frozen_provenance')
    ap.add_argument('--out',type=Path,required=True,help='New output directory; do not overwrite published results')
    ap.add_argument('--skip-archive-sha',action='store_true',help='Only if full tar.gz hashes already verified at this location')
    args=ap.parse_args()
    root=args.archives_root.expanduser().resolve();manifest=args.manifest_dir.expanduser().resolve()
    aug=pd.read_csv(manifest/'AUGUST_TRAJECTORIES_SHA256.tsv',sep='\t')
    octo=pd.read_csv(manifest/'OCTOBER_TRAJECTORIES_SHA256.tsv',sep='\t')
    arc=pd.read_csv(manifest/'ARCHIVE_SHA256.tsv',sep='\t')
    repository=Path(__file__).resolve().parents[3]
    old=pd.read_csv(repository/'transport/analysis/raw_frame_replay/MD_45_RUN_EVIDENCE_MATRIX.csv')
    references=pd.read_csv(repository/'transport/analysis/trajectory_sensitivity/reference_tamsd_paths.csv')
    reference_map={(r.finalist,int(r.temperature_K),int(r.seed)):repository/r.repository_relative_path for r in references.itertuples(index=False)}
    old['seed']=old.seed.astype(int)
    aug=aug.loc[aug.role=='original_finalist'].copy()
    aug['seed_label']=20260810
    all_expected=pd.concat([aug[['archive','member_path','finalist','temperature_K','seed_label','member_sha256','uncompressed_bytes']],
         octo[['archive','member_path','finalist','temperature_K','seed_label','member_sha256','uncompressed_bytes']]],ignore_index=True)
    all_expected['temperature_K']=all_expected.temperature_K.astype(int)
    all_expected['seed_label']=all_expected.seed_label.astype(int)
    observed_grid={(r.finalist,int(r.temperature_K),int(r.seed_label)) for r in all_expected.itertuples(index=False)}
    expected_grid={(f,t,s) for f in ('F1','F2','F3','F4','F5') for t in EXPECTED_T for s in EXPECTED_SEEDS}
    if len(all_expected)!=45 or observed_grid!=expected_grid:
        raise ValueError('Trajectory member manifest is NOT the expected 45-run grid')
    paths={Path(r.location_relative_to_Projects_Mahdi).name:root/r.location_relative_to_Projects_Mahdi for r in arc.itertuples(index=False)}
    missing=[str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError('Recovered archives not visible here:\n'+'\n'.join(missing)+'\n'
           'Use --archives-root to select the external archive collection. The 45 extracted .traj members are already provided in raw_md/.')
    try: import ase
    except ImportError as exc:raise RuntimeError('This separate postprocessing environment needs ASE: python3 -m pip install ase numpy pandas') from exc
    out=args.out.expanduser().resolve();out.mkdir(parents=True,exist_ok=True)
    table=[];integrity=[]
    for a in arc.itertuples(index=False):
        archive_name=Path(a.location_relative_to_Projects_Mahdi).name
        p=paths[archive_name]
        if not args.skip_archive_sha:
            actual=file_sha256(p)
            if actual != a.archive_sha256:
                raise ValueError('Archive checksum mismatch: %s'%p)
            print('PASS archive SHA256',archive_name,flush=True)
        target={r.member_path:r for r in all_expected.loc[all_expected.archive==archive_name].itertuples(index=False)}
        found=set()
        with tarfile.open(p,'r|gz') as tf:
            for tar_member in tf:
                path=tar_member.name.removeprefix('./')
                if path not in target: continue
                if not tar_member.isfile():raise ValueError('Expected ASE trajectory member is not a file: '+path)
                ref=target[path]
                if path in found: raise ValueError('Duplicate archive path '+path)
                found.add(path)
                h=hashlib.sha256()
                handle=tf.extractfile(tar_member)
                with tempfile.TemporaryDirectory(prefix='nasicon_md_') as tmp:
                    local=Path(tmp)/'md.traj'
                    with local.open('wb') as fh:
                        for chunk in iter(lambda:handle.read(4*1024*1024),b''):
                            h.update(chunk);fh.write(chunk)
                    if h.hexdigest()!=ref.member_sha256 or local.stat().st_size!=ref.uncompressed_bytes:
                        raise ValueError('Trajectory member checksum or length mismatch: '+path)
                    print('PASS member',ref.finalist,ref.temperature_K,'seed',ref.seed_label,flush=True)
                    d,tamsd,ts,win=analyze_ase_trajectory(local)
                f,T,seed=ref.finalist,int(ref.temperature_K),int(ref.seed_label)
                run_ref=old[(old.finalist==f)&(old.target_temperature_K==T)&(old.seed==seed)]
                if len(run_ref)!=1:raise ValueError('No single reference run for '+str((f,T,seed)))
                oldr=run_ref.iloc[0]
                d['finalist']=f;d['temperature_K']=T;d['seed']=seed;d['campaign']=('August' if seed==20260810 else 'October')
                d['source_archive']=archive_name;d['member_path']=path;d['verified_member_sha256']=h.hexdigest()
                d['original_D_cm2_s']=float(oldr.D_Na_cm2_s)
                ref_msd=reference_map.get((f,T,seed), repository/'NO_ORIGINAL_SEED_REFERENCE')
                d['august_stored_TAMSD_match']='not_applicable'
                d['august_stored_TAMSD_max_abs_A2']=float('nan')
                if ref_msd.is_file():
                    known=pd.read_csv(ref_msd)
                    if len(known)!=len(tamsd) or not np.allclose(known.lag_ps,tamsd.lag_ps,rtol=0,atol=1e-8):
                        d['august_stored_TAMSD_match']='lag_grid_mismatch'
                    else:
                        delta=np.abs(known.msd_A2.to_numpy()-tamsd.msd_A2.to_numpy())
                        d['august_stored_TAMSD_max_abs_A2']=float(np.max(delta))
                        d['august_stored_TAMSD_match']=('yes' if np.allclose(known.msd_A2,tamsd.msd_A2,rtol=1e-5,atol=1e-6) else 'no')
                d['relative_D_difference']=(d['primary_D_cm2_s']-float(oldr.D_Na_cm2_s))/float(oldr.D_Na_cm2_s)
                d['original_D_window_CV']=float(oldr.D_window_CV)
                d['original_D_fit_R2']=float(oldr.D_fit_R2)
                d['reference_D_within_1pct']=bool(abs(d['relative_D_difference'])<=.01)
                d['reference_assessment_matches']=d['sampling_assessment']==oldr.sampling_assessment
                table.append(d)
                target_prefix=f'{f}_{T}K_seed{seed}'
                path_tamsd=out/'TAMSD'/f'{target_prefix}.csv'
                path_tamsd.parent.mkdir(parents=True,exist_ok=True)
                tamsd.to_csv(path_tamsd,index=False)
                (out/'FRAME_TIMESERIES').mkdir(exist_ok=True)
                ts.to_csv(out/'FRAME_TIMESERIES'/f'{target_prefix}.csv',index=False)
                (out/'FIT_WINDOWS').mkdir(exist_ok=True)
                win.to_csv(out/'FIT_WINDOWS'/f'{target_prefix}.csv',index=False)
                integrity.append({'archive':archive_name,'path':path,'finalist':f,'temperature_K':T,'seed':seed,
                    'sha256_pass':True,'uncompressed_bytes':ref.uncompressed_bytes})
        if found!=set(target):
            raise ValueError('Missing archive members: '+str(sorted(set(target)-found)))
    result=pd.DataFrame(table).sort_values(['finalist','seed','temperature_K'])
    if len(result)!=45:raise RuntimeError('Did not analyze all 45 independent ASE trajectories')
    result.to_csv(out/'RAW_FRAME_45_RECOMPUTED_DIFFUSIVITY.csv',index=False)
    pd.DataFrame(integrity).to_csv(out/'RAW_FRAME_INTEGRITY_45.csv',index=False)
    arr=[]
    for (f,seed),sub in result.groupby(['finalist','seed']):
        sub=sub.sort_values('temperature_K')
        ea=fit_arrhenius(sub.mean_temperature_production_K.to_numpy(),sub.primary_D_cm2_s.to_numpy())
        report=bool(ea['reportable'] and np.all(sub.sampling_assessment=='PRELIMINARY_DIFFUSION_SIGNAL_USABLE'))
        arr.append({'finalist':f,'seed':seed,'campaign':('August' if seed==20260810 else 'October'),
            'Ea_eV':ea['Ea_eV'],'R2':ea['R2'],'reportable':report,'all_D_preliminary_qc_pass':bool((sub.sampling_assessment=='PRELIMINARY_DIFFUSION_SIGNAL_USABLE').all())})
    pd.DataFrame(arr).to_csv(out/'RAW_FRAME_15_SEED_ARRHENIUS.csv',index=False)
    summary={'verified_45_members':len(result),'archive_count':len(arc),
       'median_absolute_relative_D_diff':float(np.median(np.abs(result.relative_D_difference))),
       'max_absolute_relative_D_diff':float(np.max(np.abs(result.relative_D_difference))),
       'D_matches_within_1pct':int(result.reference_D_within_1pct.sum()),
       'sampling_assessments_match':int(result.reference_assessment_matches.sum()),
       'august_stored_TAMSD_matches':int((result.august_stored_TAMSD_match=='yes').sum()),
       'august_TAMSD_references_available':int(result.august_stored_TAMSD_match.isin(['yes','no','lag_grid_mismatch']).sum()),
       'raw_frame_passes_completed':True,
       'scientific_warning':'Raw-frame identity and numerical agreement do not establish long-time MD convergence, experimental conductivity, or DFT stability'}
    (out/'RAW_FRAME_AUDIT_STATUS.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('\nFRAME LEVEL ANALYSIS COMPLETED:')
    print(json.dumps(summary,indent=2))
    if summary['D_matches_within_1pct']!=45 or summary['sampling_assessments_match']!=45 or (summary['august_TAMSD_references_available']>0 and summary['august_stored_TAMSD_matches']!=summary['august_TAMSD_references_available']):
        print('WARNING: Some numeric outputs differ from the archived derived results. Inspect rows before publication.')

if __name__=='__main__':main()
