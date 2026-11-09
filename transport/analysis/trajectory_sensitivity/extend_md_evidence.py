#!/usr/bin/env python3
"""Read-only, deterministic extension of the available 45-run CHGNet-MD summaries.

This script NEVER reads ASE trajectories, never runs simulations, and explicitly
labels its conclusions as reanalysis of processed run-level records.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

K_B = 8.617333262145e-5
SEEDS = (20260810, 20260811, 20260812)
TEMPS = (600, 800, 1000)
FINALISTS = ('F1', 'F2', 'F3', 'F4', 'F5')


def fit_arrhenius(t, d):
    t, d = np.asarray(t, float), np.asarray(d, float)
    assert len(t) == 3 and np.all(t > 0) and np.all(d > 0)
    x, y = 1.0 / t, np.log(d)
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope * x + intercept)
    denom = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - np.sum(residual * residual) / denom if denom > 0 else np.nan
    return -K_B * slope, r2


def vector_arrhenius(t, d):
    x, y = 1.0 / t, np.log(d)
    xmean, ymean = x.mean(axis=1), y.mean(axis=1)
    dx, dy = x - xmean[:, None], y - ymean[:, None]
    slope = (dx * dy).sum(axis=1) / (dx * dx).sum(axis=1)
    pred = slope[:, None] * dx + ymean[:, None]
    den = (dy * dy).sum(axis=1)
    r2 = np.where(den > 0, 1.0 - ((y - pred) ** 2).sum(axis=1) / np.maximum(den, 1e-100), np.nan)
    return -K_B * slope, r2


def analyze(repo: Path, output: Path, draws: int):
    output.mkdir(parents=True, exist_ok=True)
    inp = repo / 'transport/analysis/raw_frame_replay/MD_45_RUN_EVIDENCE_MATRIX.csv'
    runs = pd.read_csv(inp)
    assert len(runs) == 45 and all(v in runs.columns for v in ('finalist', 'seed', 'target_temperature_K','D_Na_cm2_s'))
    runs['seed'] = runs.seed.astype(int)
    runs['target_temperature_K'] = runs.target_temperature_K.astype(int)
    keys = runs.set_index(['finalist','target_temperature_K','seed']).index
    assert keys.is_unique
    assert set(keys) == {(f, t, s) for f in FINALISTS for t in TEMPS for s in SEEDS}
    assert np.all(np.isfinite(runs.D_Na_cm2_s)) and (runs.D_Na_cm2_s > 0).all()
    assert (runs.sampling_assessment == 'PRELIMINARY_DIFFUSION_SIGNAL_USABLE').all()

    condition_rows = []
    for (f,t), group in runs.groupby(['finalist','target_temperature_K'], sort=True):
        a = group.D_Na_cm2_s.to_numpy(float)
        aug = float(group.loc[group.seed == 20260810,'D_Na_cm2_s'].iloc[0])
        oct_mean = group.loc[group.seed != 20260810, 'D_Na_cm2_s'].mean()
        condition_rows.append({'finalist':f,'temperature_K':t,'n_seeds':3,
            'mean_D_cm2_s':float(np.mean(a)), 'median_D_cm2_s':float(np.median(a)),
            'sample_sd_D_cm2_s':float(np.std(a,ddof=1)),
            'between_seed_sample_CV':float(np.std(a,ddof=1) / np.mean(a)),
            'min_D_cm2_s':float(a.min()),'max_D_cm2_s':float(a.max()),
            'max_min_ratio':float(a.max()/a.min()),
            'august_D_cm2_s':aug,'october_2seed_mean_D_cm2_s':oct_mean,
            'october_vs_august_pct':float((oct_mean/aug-1)*100)})
    cs = pd.DataFrame(condition_rows)
    cs.to_csv(output/'MD_45_SEED_VARIABILITY_BY_CONDITION.csv',index=False)

    original_arr = pd.read_csv(repo/'transport/analysis/group_and_transport_sensitivities/MD_ARRHENIUS_45_SUMMARY_VERIFICATION.csv')
    fit_rows = []
    for f in FINALISTS:
        fg = runs.loc[runs.finalist == f]
        for s in SEEDS:
            sg = fg.loc[fg.seed == s].sort_values('target_temperature_K')
            Ea,r2 = fit_arrhenius(sg.production_temperature_mean_K,sg.D_Na_cm2_s)
            ref = original_arr.loc[(original_arr.finalist == f)&(original_arr.seed == s)].iloc[0]
            assert abs(Ea-float(ref.Ea_eV)) < 1e-9 and abs(r2-float(ref.arrhenius_R2)) < 1e-9
            fit_rows.append({'finalist':f,'seed':s,'campaign': ('August' if s==20260810 else 'October'),
                'Ea_eV_recomputed':Ea,'R2_recomputed':r2,
                'reportable':bool(Ea>0 and r2>=.90),
                'strict_monotonic_D':bool(np.all(np.diff(sg.D_Na_cm2_s.to_numpy())>0))})
    fits = pd.DataFrame(fit_rows)
    fits.to_csv(output/'MD_15_SEED_ARRHENIUS_CHECK.csv',index=False)
    assert fits.reportable.sum() == 7
    assert (~fits.strict_monotonic_D).sum() == 4

    rng = np.random.default_rng(20261022)
    uncertainty, mean800_samples = [], {}
    for f in FINALISTS:
        df = runs.loc[runs.finalist == f]
        Tboot, Dboot = [], []
        for t in TEMPS:
            samples = df.loc[df.target_temperature_K == t].sort_values('seed')
            ids = rng.integers(0,3,size=(draws,3))
            Tb = samples.production_temperature_mean_K.to_numpy()[ids].mean(axis=1)
            Db = samples.D_Na_cm2_s.to_numpy()[ids].mean(axis=1)
            Tboot.append(Tb); Dboot.append(Db)
            if t == 800:
                mean800_samples[f] = Db
        Tboot,Dboot = np.column_stack(Tboot),np.column_stack(Dboot)
        Ea_boot, R2_boot = vector_arrhenius(Tboot,Dboot)
        actualD, actualT = [], []
        for t in TEMPS:
            dat = df.loc[df.target_temperature_K == t]
            actualD.append(dat.D_Na_cm2_s.mean())
            actualT.append(dat.production_temperature_mean_K.mean())
        Ea_mean,r2_mean = fit_arrhenius(actualT,actualD)
        qs = np.percentile(Ea_boot,[2.5,50,97.5])
        uncertainty.append({'finalist':f,'mean3seed_Ea_eV':Ea_mean,'mean3seed_R2':r2_mean,
            'seed_independent_resampling_B':draws,'Ea_resample_q025_eV':qs[0],
            'Ea_resample_median_eV':qs[1],'Ea_resample_q975_eV':qs[2],
            'resample_fraction_Ea_positive':float((Ea_boot>0).mean()),
            'resample_fraction_Ea_positive_and_R2_ge_0p90':float(((Ea_boot>0)&(R2_boot>=.9)).mean()),
            'num_direct_seed_fits_reportable':int(fits.loc[fits.finalist == f,'reportable'].sum()),
            'reference_status':'Sensitivity only; three seeds per condition; not an inferential confidence interval'})
    un = pd.DataFrame(uncertainty)
    un.to_csv(output/'MD_3SEED_EA_RESAMPLING_SENSITIVITY.csv',index=False)

    D = np.column_stack([mean800_samples[f] for f in FINALISTS])
    rank = np.argsort(np.argsort(-D,axis=1),axis=1) + 1
    ranks = []
    for j, f in enumerate(FINALISTS):
        raw = cs.loc[(cs.finalist==f)&(cs.temperature_K==800)].iloc[0]
        lo,med,hi = np.percentile(D[:,j],[2.5,50,97.5])
        ranks.append({'finalist':f,'observed_800K_mean_D_cm2_s':float(raw.mean_D_cm2_s),
            'observed_800K_sample_CV':float(raw.between_seed_sample_CV),
            'seed_resampling_800K_mean_D_q025':lo,
            'seed_resampling_800K_mean_D_median':med,
            'seed_resampling_800K_mean_D_q975':hi,
            'resampling_fraction_rank1_800K':float(np.mean(rank[:,j]==1)),
            'resampling_fraction_top2_800K':float(np.mean(rank[:,j]<=2)),
            'mean_resampled_rank_800K':float(np.mean(rank[:,j])),
            'interpretation':'Descriptive seed sensitivity, not probability of a true conductivity ranking'})
    rd = pd.DataFrame(ranks)
    rd.to_csv(output/'MD_800K_RANK_RESAMPLING_DIAGNOSTIC.csv',index=False)

    win = pd.read_csv(repo/'transport/analysis/group_and_transport_sensitivities/MD_AUGUST_TAMSD_RECOMPUTED_FIT_WINDOWS.csv')
    fw_rows = []
    for f in FINALISTS:
        for w in sorted(win.window.unique(), key=lambda s:float(s.split('-')[0])):
            dwin=win.loc[(win.finalist==f)&(win.window==w)].set_index('temperature_K').loc[list(TEMPS)]
            T=[runs.loc[(runs.finalist==f)&(runs.seed==20260810)&(runs.target_temperature_K==t),'production_temperature_mean_K'].iloc[0] for t in TEMPS]
            ea,r2=fit_arrhenius(T,dwin.D_cm2_s.values)
            fw_rows.append({'finalist':f,'window_ps':w,'Ea_window_eV':ea,'R2_window':r2,'source':'August Na TAMSD derived trace'})
    fw=pd.DataFrame(fw_rows)
    fw.to_csv(output/'MD_AUGUST_FIT_WINDOW_EA_SENSITIVITY.csv',index=False)

    # Verify no raw ASE trajectories were accidentally conflated with processed MSD.
    detected=list(repo.rglob('*.traj'))
    assert len(detected)==45, f'Expected 45 distributed ASE trajectories, found {len(detected)}'
    (output/'RAW_FRAME_AVAILABILITY.txt').write_text('45 ASE .traj files included in raw_md/trajectories/.\n'
        'The six original archive containers remain separately retained.\n'
        'This summary-only script does not decode atom coordinates.\n')
    summary={
        'conditions':len(cs),'runs':len(runs),'seed_fits':len(fits),'reportable_seed_fits':int(fits.reportable.sum()),
        'nonmonotonic_seed_series':int((~fits.strict_monotonic_D).sum()),
        'all_preliminary_run_flags_pass':bool((runs.sampling_assessment=='PRELIMINARY_DIFFUSION_SIGNAL_USABLE').all()),
        'raw_traj_inside_release':len(detected),'bootstrap_draws':draws,
        '800K_highest_mean_finalist':cs[cs.temperature_K==800].sort_values('mean_D_cm2_s',ascending=False).iloc[0].finalist,
        '800K_mean_D_max_over_min':float(cs[cs.temperature_K==800].mean_D_cm2_s.max()/cs[cs.temperature_K==800].mean_D_cm2_s.min())
    }
    import json
    (output/'AUDIT_STATUS.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('MD EXTENDED SUMMARY AUDIT PASSED:',summary)
    print('Condition summary [1e-5 cm2/s]:')
    for f in FINALISTS:
        d800=cs[(cs.finalist==f)&(cs.temperature_K==800)].iloc[0]
        e=un.loc[un.finalist==f].iloc[0]
        rankf=rd.loc[rd.finalist==f].iloc[0]
        print('%s D800 %.3f, CV %.1f%%, Ea_mean %.3f [%.3f, %.3f] (resampling 2.5-97.5%%), rank1 frequency %.1f%%' % (
            f,d800.mean_D_cm2_s/1e-5,d800.between_seed_sample_CV*100,e.mean3seed_Ea_eV,
            e.Ea_resample_q025_eV,e.Ea_resample_q975_eV,rankf.resampling_fraction_rank1_800K*100))
    return cs,un,rd,fw,fits,summary


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--draws',type=int,default=50000)
    x=ap.parse_args()
    analyze(x.repo,x.output,x.draws)

if __name__=='__main__':main()
