#!/usr/bin/env python3
"""Recompute a descriptive finite-time sampling sensitivity audit from frozen MD replay outputs.

No molecular dynamics, force evaluation, DFT, or model training is run. Outputs do
not purport to establish long-time diffusion convergence or independent time origins.
"""
from pathlib import Path
import argparse, csv, hashlib, json, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FINALISTS = [f'F{i}' for i in range(1, 6)]
TEMPS = [600, 800, 1000]
SEEDS = [20260810, 20260811, 20260812]
WINDOWS = ['2-6', '4-8', '6-10', '8-12', '10-14']

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def run(replay_dir, output_dir):
    replay_dir = Path(replay_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(replay_dir/'RAW_FRAME_45_RECOMPUTED_DIFFUSIVITY.csv')
    arr = pd.read_csv(replay_dir/'RAW_FRAME_15_SEED_ARRHENIUS.csv')
    integ = pd.read_csv(replay_dir/'RAW_FRAME_INTEGRITY_45.csv')
    status = json.loads((replay_dir/'RAW_FRAME_AUDIT_STATUS.json').read_text())
    expected = {(f,t,s) for f in FINALISTS for t in TEMPS for s in SEEDS}
    def keys(df):return {(str(r.finalist), int(r.temperature_K), int(r.seed)) for r in df.itertuples(index=False)}
    assert len(data)==45 and len(integ)==45 and keys(data)==expected and keys(integ)==expected
    assert len(arr)==15 and set(zip(arr.finalist,arr.seed.astype(int)))=={(f,s) for f in FINALISTS for s in SEEDS}
    assert bool(status['raw_frame_passes_completed']) and status['verified_45_members']==45 and status['archive_count']==6
    assert data.reference_D_within_1pct.astype(str).str.lower().eq('true').all()
    assert data.reference_assessment_matches.astype(str).str.lower().eq('true').all()
    assert int(arr.reportable.sum())==7
    assert (data.n_frames==1251).all() and np.allclose(data.recorded_dt_ps,0.02)
    assert (data.sampling_assessment=='PRELIMINARY_DIFFUSION_SIGNAL_USABLE').all()
    assert (data.primary_D_cm2_s>0).all()
    assert integ.sha256_pass.astype(str).str.lower().eq('true').all()
    all_windows=[];n_orig_14=[];lag_max=[];prod_frames=[]
    for record in data.itertuples(index=False):
        stem=f'{record.finalist}_{record.temperature_K}K_seed{record.seed}'
        fits=pd.read_csv(replay_dir/'FIT_WINDOWS'/f'{stem}.csv')
        tamsd=pd.read_csv(replay_dir/'TAMSD'/f'{stem}.csv')
        frames=pd.read_csv(replay_dir/'FRAME_TIMESERIES'/f'{stem}.csv')
        assert set(fits.window)==set(WINDOWS) and len(fits)==5
        assert len(tamsd)==160 and len(frames)==1251
        assert int(frames.production.astype(str).str.lower().eq('true').sum())==1001
        assert np.isclose(float(tamsd.lag_ps.max()),16)
        assert np.isclose(float(frames.time_ps.max()),25)
        n_origin=int(tamsd.loc[np.isclose(tamsd.lag_ps,14),'n_time_origins'].iloc[0]);assert n_origin==301
        n_orig_14.append(n_origin)
        lag_max.append(tamsd.lag_ps.max())
        prod_frames.append(1001)
        base=tamsd[(tamsd.lag_ps>=4-1e-9)&(tamsd.lag_ps<=14+1e-9)]
        slope,_=np.polyfit(base.lag_ps,base.msd_A2,1)
        assert np.isclose(slope/6e4,record.primary_D_cm2_s,rtol=1e-11,atol=0)
        vals=[]
        for row in fits.itertuples(index=False):
            lo,hi=map(float,row.window.split('-'))
            samples=tamsd[(tamsd.lag_ps>=lo-1e-9)&(tamsd.lag_ps<=hi+1e-9)]
            a,b=np.polyfit(samples.lag_ps,samples.msd_A2,1)
            assert np.isclose(a/6e4,row.D_cm2_s,rtol=1e-11,atol=0)
            vals.append(float(row.D_cm2_s))
        vals=np.array(vals)
        cv=float(vals.std(ddof=0)/vals.mean())
        assert np.isclose(cv,record.D_window_CV,rtol=1e-11,atol=1e-12)
        entry={
            'finalist':record.finalist,'temperature_K':int(record.temperature_K),'seed':int(record.seed),
            'D_primary_cm2_s':float(record.primary_D_cm2_s),'primary_fit_R2':float(record.primary_R2),
            'lag_window_cv_population':cv,
            'D_five_window_min_cm2_s':float(vals.min()),'D_five_window_max_cm2_s':float(vals.max()),
            'five_window_max_minus_min_over_primary':float((vals.max()-vals.min())/record.primary_D_cm2_s),
            'short_vs_long_window_abs_diff_over_primary':float(abs(fits.set_index('window').loc['2-6','D_cm2_s']-fits.set_index('window').loc['10-14','D_cm2_s'])/record.primary_D_cm2_s),
            'number_lag_points_primary':len(base),'number_time_origins_at_14ps':n_origin,
            'qualitative_convergence':'NOT_ESTABLISHED_BY_20_PS_RECORD',
        }
        for row in fits.itertuples(index=False):entry['D_'+row.window.replace('-','_')+'_cm2_s']=float(row.D_cm2_s)
        all_windows.append(entry)
    W=pd.DataFrame(all_windows).sort_values(['finalist','temperature_K','seed']).reset_index(drop=True)
    W.to_csv(output_dir/'R03_ALL_45_WINDOW_SENSITIVITY.csv',index=False,float_format='%.16g')
    # Condition-level three-seed descriptive SD and CV; three seeds are the replication unit.
    C=data.groupby(['finalist','temperature_K']).primary_D_cm2_s.agg(['mean','std','min','max','count']).reset_index()
    C['sample_cv_3seeds']=C['std']/C['mean']
    assert (C['count']==3).all()
    C.rename(columns={'mean':'D_mean_cm2_s','std':'D_sample_sd_cm2_s','min':'D_min_cm2_s','max':'D_max_cm2_s','count':'n_independent_seed_series'},inplace=True)
    C.to_csv(output_dir/'R03_THREE_SEED_VARIATION_15_CONDITIONS.csv',index=False,float_format='%.16g')
    # Ranking is descriptive, not a significance test. Initial and replicate seeds are all retained.
    ranking=[]
    for seed,g in data.loc[data.temperature_K==800].groupby('seed'):
        ordered=g.sort_values('primary_D_cm2_s',ascending=False)
        for rank,row in enumerate(ordered.itertuples(index=False),start=1):
            ranking.append({'seed':int(seed),'rank_at_800K':rank,'finalist':row.finalist,'D800_cm2_s':float(row.primary_D_cm2_s)})
    R=pd.DataFrame(ranking).sort_values(['seed','rank_at_800K'])
    R.to_csv(output_dir/'R03_800K_SEED_RANK_SWITCHING.csv',index=False,float_format='%.16g')
    winners=R.loc[R.rank_at_800K==1].sort_values('seed')
    assert winners.finalist.tolist()==['F2','F1','F3']
    # All 5 alternative windows by 3-seed averaged D at 800K (fit windows share highly correlated times).
    alt=[]
    for window in WINDOWS:
        vals=W.loc[W.temperature_K==800].groupby('finalist')['D_'+window.replace('-','_')+'_cm2_s'].mean().sort_values(ascending=False)
        for rank,(finalist,dd) in enumerate(vals.items(),start=1):alt.append({'window':window,'rank':rank,'finalist':finalist,'D_mean_cm2_s':float(dd)})
    A=pd.DataFrame(alt)
    A.to_csv(output_dir/'R03_800K_FIVE_WINDOW_MEAN_RANKING.csv',index=False,float_format='%.16g')
    # Seed Arrhenius quality, D monotonicity across three temperatures.
    arows=[]
    for (f,seed),grp in data.groupby(['finalist','seed']):
        grp=grp.sort_values('temperature_K')
        vals=grp.primary_D_cm2_s.to_numpy(float)
        matches=arr[(arr.finalist==f)&(arr.seed==seed)]
        assert len(matches)==1
        arow=matches.iloc[0]
        arows.append({'finalist':f,'seed':int(seed),'D_monotonic_increase_600_800_1000':bool(np.all(np.diff(vals)>0)),
             'Ea_eV':float(arow.Ea_eV),'R2':float(arow.R2),'Ea_reporting_gate_pass':bool(arow.reportable)})
    E=pd.DataFrame(arows)
    E.to_csv(output_dir/'R03_ARRHENIUS_TEMPERATURE_SENSITIVITY.csv',index=False,float_format='%.16g')
    assert int((~E.D_monotonic_increase_600_800_1000).sum())==4
    assert (W.D_primary_cm2_s>0).all()
    summary={
     'audit_status':'PASS','scope':'retrospective finite-time sensitivity diagnostics, not proof of physical convergence',
     'source_files_sha256':{name:digest(replay_dir/name) for name in ['RAW_FRAME_45_RECOMPUTED_DIFFUSIVITY.csv','RAW_FRAME_15_SEED_ARRHENIUS.csv','RAW_FRAME_INTEGRITY_45.csv','RAW_FRAME_AUDIT_STATUS.json']},
     'trajectories':45,'finalists':5,'temperatures_K':TEMPS,'seeds_per_condition':3,
     'production_ps':20,'equilibration_ps':5,'frame_spacing_ps':0.02,'frames_per_trajectory':1251,
     'primary_TAMSD_fit_lag_ps':[4,14],'alternative_windows_ps':WINDOWS,
     'overlapping_fit_windows_independent_observations':False,
     'total_alternative_window_slopes':225,'all_primary_D_positive':True,
     'primary_fit_R2_median':float(W.primary_fit_R2.median()),
     'primary_fit_R2_ge_0_99':int((W.primary_fit_R2>=0.99).sum()),
     'lag_window_cv_median':float(W.lag_window_cv_population.median()),
     'lag_window_cv_max':float(W.lag_window_cv_population.max()),
     'runs_window_cv_gt_0_10':int((W.lag_window_cv_population>0.10).sum()),
     'runs_window_cv_gt_0_20':int((W.lag_window_cv_population>0.20).sum()),
     'window_spread_over_primary_median':float(W.five_window_max_minus_min_over_primary.median()),
     'runs_window_spread_over_primary_gt_0_20':int((W.five_window_max_minus_min_over_primary>0.20).sum()),
     'runs_window_spread_over_primary_gt_0_50':int((W.five_window_max_minus_min_over_primary>0.50).sum()),
     'window_spread_over_primary_max':float(W.five_window_max_minus_min_over_primary.max()),
     'non_monotonic_seed_temperature_series':int((~E.D_monotonic_increase_600_800_1000).sum()),
     'arrhenius_passing_seed_series':int(E.Ea_reporting_gate_pass.sum()),
     'arrhenius_total_seed_series':len(E),
     'runlevel_frozen_QC_preserved_all':bool((data.sampling_assessment=='PRELIMINARY_DIFFUSION_SIGNAL_USABLE').all()),
     'replay_45_agreement':bool(status['raw_frame_passes_completed']),
     'time_origins_at_14_ps':301,
     'time_origins_statistically_independent':False,
     'long_time_diffusion_converged':'NOT_ESTABLISHED',
     'winner_each_seed_800K':[{'seed':int(row.seed),'finalist':row.finalist} for row in winners.itertuples(index=False)],
     'D800_mean_cm2_s':{f:float(C[(C.finalist==f)&(C.temperature_K==800)].D_mean_cm2_s.iloc[0]) for f in FINALISTS},
     'D800_sample_CV':{f:float(C[(C.finalist==f)&(C.temperature_K==800)].sample_cv_3seeds.iloc[0]) for f in FINALISTS},
     'physical_simulations_performed':0,
    }
    assert summary['runs_window_cv_gt_0_10']==21 and summary['runs_window_cv_gt_0_20']==3
    assert summary['runs_window_spread_over_primary_gt_0_20']==29 and summary['runs_window_spread_over_primary_gt_0_50']==4
    # Generate Fig. S36 (R03). Paired panels show uncertainty diagnostics, not independent error bars across lag windows.
    fig,axs=plt.subplots(1,2,figsize=(10.1,3.75),dpi=170)
    fig.subplots_adjust(left=.09,right=.98,top=.78,bottom=.20,wspace=.34)
    ax=axs[0]
    sorted_cv=np.sort(W.lag_window_cv_population.to_numpy(float))*100
    ax.plot(np.arange(1,len(sorted_cv)+1),sorted_cv,marker='o',markersize=2.6,linewidth=1.25)
    ax.axhline(10,ls='--',linewidth=.9,color='gray')
    ax.axhline(20,ls=':',linewidth=.9,color='gray')
    ax.set_xlim(.3,45.7)
    ax.set_xlabel('Runs sorted by five-window CV (n = 45)')
    ax.set_ylabel('Within-trajectory lag-window CV (%)')
    ax.text(.02,.96,'(a)',transform=ax.transAxes,ha='left',va='top',fontweight='bold')
    ax.annotate(f'21 of 45 > 10%',xy=(.05,.73),xycoords='axes fraction',fontsize=9)
    ax=axs[1]
    xx=np.arange(1,6)
    seeds=SEEDS
    for j,seed in enumerate(seeds):
        sub=data[(data.seed==seed)&(data.temperature_K==800)].set_index('finalist').loc[FINALISTS]
        ax.scatter(xx+(j-1)*.10,sub.primary_D_cm2_s.to_numpy(float)*1e5,s=30,label=f'Seed {seed}')
    means=C.loc[C.temperature_K==800].set_index('finalist').loc[FINALISTS]
    ax.errorbar(xx,means.D_mean_cm2_s.to_numpy()*1e5,means.D_sample_sd_cm2_s.to_numpy()*1e5,
         fmt='D',color='black',capsize=3.2,markersize=4.2,label='Mean ± sample SD')
    ax.set_xticks(xx,FINALISTS)
    ax.set_ylabel(r'800 K Na tracer $D$ ($10^{-5}$ cm$^2$ s$^{-1}$)')
    ax.set_xlabel('Finalist (three seeds per finalist)')
    ax.text(.02,.96,'(b)',transform=ax.transAxes,ha='left',va='top',fontweight='bold')
    ax.legend(fontsize=7,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
    fig.savefig(output_dir/'FIG_S36_R03_MD_WINDOW_AND_SEED_SENSITIVITY.png',dpi=170)
    plt.close(fig)
    # per-finalist tabular scope for new SI table S36
    table=[]
    for f in FINALISTS:
        x=W[W.finalist==f];y=E[E.finalist==f];c=C[(C.finalist==f)&(C.temperature_K==800)].iloc[0]
        table.append({'finalist':f,'n_runs':len(x),'median_lag_window_cv_pct':round(float(100*x.lag_window_cv_population.median()),1),
            'n_runs_lag_cv_gt_10pct':int((x.lag_window_cv_population>.10).sum()),
            'n_runs_5window_spread_gt_20pct_primary':int((x.five_window_max_minus_min_over_primary>.2).sum()),
            'D800_seed_cv_pct':round(float(100*c.sample_cv_3seeds),1),
            'reportable_Ea_seed_series':int(y.Ea_reporting_gate_pass.sum()),
            'nonmonotonic_D_temperature_series':int((~y.D_monotonic_increase_600_800_1000).sum())})
    pd.DataFrame(table).to_csv(output_dir/'R03_TABLE_S36.csv',index=False)
    summary['figure']='FIG_S36_R03_MD_WINDOW_AND_SEED_SENSITIVITY.png'
    summary['table']='R03_TABLE_S36.csv'
    (output_dir/'R03_AUDIT_STATUS.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--replay-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(run(args.replay_dir,args.output_dir),indent=2))
