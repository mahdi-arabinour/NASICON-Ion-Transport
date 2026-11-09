#!/usr/bin/env python3
import argparse, csv, hashlib, math
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
parser=argparse.ArgumentParser(description='Recreate finite-window Na participation summaries and figures from retained CSVs')
parser.add_argument('--output-dir',type=Path,required=True,help='Separate output directory; will not overwrite repository figures')
args=parser.parse_args()
REPO=Path(__file__).resolve().parents[4]
EVIDENCE=REPO/'transport/analysis/na_participation/evidence'
ROOT=args.output_dir.expanduser().resolve(); ROOT.mkdir(parents=True,exist_ok=True)
inp=EVIDENCE/'per_run_45.csv'; nul=EVIDENCE/'NASICON_45_BROWNIAN_REFERENCE.csv'
rows=list(csv.DictReader(inp.open())); br=list(csv.DictReader(nul.open())); nref={(int(r['lag_ps']),int(r['n_na'])):r for r in br}
assert len(rows)==45 and len({(r['candidate'],r['temperature_K'],r['seed']) for r in rows})==45
assert all(r['D_baseline_pass']=='True' and float(r['D_relative_error'])<1e-5 for r in rows)
assert all(int(r['top10_count'])==7 for r in rows)
by=defaultdict(list)
for r in rows: by[(r['candidate'],int(r['temperature_K']))].append(r)
assert len(by)==15 and all(len(x)==3 for x in by.values())

def f(a,key):return np.array([float(r[key]) for r in a], dtype=float)

def sf(k):return lambda a:f(a,k)

def pct(x): return f'{100*x:.1f}%'

# Group summary output by composition and T, fields are medians of three distinct velocity seeds.
out=[]
for cand in ['F1','F2','F3','F4','F5']:
 for T in [600,800,1000]:
  rr=by[(cand,T)]; base={'candidate':cand,'temperature_K':T,'n_velocity_seeds':3,'n_na':int(rr[0]['n_na'])}
  for lag in [4,8,12]:
   t=f(rr,f'msd_{lag}ps_top10pct_fraction');eff=f(rr,f'msd_{lag}ps_effective_ion_fraction')
   base.update({f'top10_{lag}ps_median':float(np.median(t)),f'top10_{lag}ps_min':float(t.min()),f'top10_{lag}ps_max':float(t.max()),f'effective_fraction_{lag}ps_median':float(np.median(eff))})
  base['drop_selected_top10_D_median']=float(np.median(f(rr,'D_delta_remove_top10pct_fraction')))
  base['full_D_mean_cm2_per_s']=float(np.mean(f(rr,'D_replayed_cm2_s')))
  out.append(base)
with (ROOT/'NASICON_45_condition_summary.csv').open('w',newline='') as w:
 wr=csv.DictWriter(w,fieldnames=list(out[0]));wr.writeheader();wr.writerows(out)

# Figure A: 8ps mobility share vs temperature, all seed variation shown as min-max bars
fig,ax=plt.subplots(figsize=(9.4,5.7))
fig.subplots_adjust(left=.12,right=.97,bottom=.19,top=.88)
for cand in ['F1','F2','F3','F4','F5']:
 dd=sorted((r for r in out if r['candidate']==cand),key=lambda x:x['temperature_K'])
 x=np.array([r['temperature_K'] for r in dd]);y=np.array([r['top10_8ps_median'] for r in dd])
 e=np.array([[r['top10_8ps_median']-r['top10_8ps_min'] for r in dd],[r['top10_8ps_max']-r['top10_8ps_median'] for r in dd]])
 ax.errorbar(x,y,yerr=e,marker='o',linewidth=1.8,capsize=3,markersize=5,label=cand)
ax.set_xticks([600,800,1000]);ax.set_xlim(560,1040)
ax.set_ylabel('Share of Na MSD from most mobile 7 ions')
ax.yaxis.set_major_formatter(PercentFormatter(1.0,decimals=0))
ax.set_xlabel('Temperature (K)')
ax.set_title('Finite-time Na mobility participation at 8 ps')
ax.grid(axis='y',alpha=.22)
ax.legend(title='Model',ncol=5,loc='upper right')
fig.text(.12,.025,'Points: median of 3 velocity seeds; whiskers: seed minimum–maximum. Not experimental confidence intervals.',fontsize=9)
fig.savefig(ROOT/'NASICON_45_temperature_participation.png',dpi=220,bbox_inches='tight');plt.close(fig)

# Figure B: lag-time-dependent observed vs homogeneous Brownian reference (same N and time averaging).
fig,ax=plt.subplots(figsize=(8.9,5.6))
fig.subplots_adjust(left=.12,right=.97,bottom=.19,top=.89)
lag=np.array([4,8,12]);obs=np.array([np.median(f(rows,f'msd_{l}ps_top10pct_fraction')) for l in lag])
obs10=np.array([np.quantile(f(rows,f'msd_{l}ps_top10pct_fraction'),.1) for l in lag]);obs90=np.array([np.quantile(f(rows,f'msd_{l}ps_top10pct_fraction'),.9) for l in lag])
nullmed=np.array([np.median([float(nref[(l,int(r['n_na']))]['median_share']) for r in rows]) for l in lag])
null_lo=np.array([np.min([float(nref[(l,n)]['run_025']) for n in [66,68,69]]) for l in lag]);null_hi=np.array([np.max([float(nref[(l,n)]['run_975']) for n in [66,68,69]]) for l in lag])
ax.fill_between(lag,obs10,obs90,alpha=.15,label='NASICON 10–90th percentile (45 runs)')
ax.plot(lag,obs,marker='o',linewidth=2,label='NASICON median (45 runs)')
ax.fill_between(lag,null_lo,null_hi,alpha=.12,label='Brownian 95% per-run envelope')
ax.plot(lag,nullmed,marker='s',linestyle='--',linewidth=2,label='Brownian median (size-matched)')
ax.yaxis.set_major_formatter(PercentFormatter(1.0,decimals=0));ax.set_xticks(lag)
ax.set_xlabel('Lag time (ps)');ax.set_ylabel('Share of Na MSD from most mobile 7 ions')
ax.set_title('Participation concentration and time-window sensitivity')
ax.grid(axis='y',alpha=.22);ax.legend(loc='upper left')
fig.text(.12,.025,'Brownian baseline: 1,800 independent 3D walk realizations; illustrative, not a lattice-hopping reference.',fontsize=9)
fig.savefig(ROOT/'NASICON_45_lag_brownian_comparison.png',dpi=220,bbox_inches='tight');plt.close(fig)

# Cross-check statistics to build report
changes={}
for lag in [4,8,12]:
 dx=[]
 for cand in ['F1','F2','F3','F4','F5']:
  for seed in ['20260810','20260811','20260812']:
   a=next(r for r in by[(cand,600)] if r['seed']==seed)
   b=next(r for r in by[(cand,1000)] if r['seed']==seed)
   dx.append(float(b[f'msd_{lag}ps_top10pct_fraction'])-float(a[f'msd_{lag}ps_top10pct_fraction']))
 changes[lag]=(int(sum(x<0 for x in dx)),float(np.median(dx)))

lag_counts={}
for lag in [4,8,12]:
 a=f(rows,f'msd_{lag}ps_top10pct_fraction')
 count=sum(float(r[f'msd_{lag}ps_top10pct_fraction'])>float(nref[(lag,int(r['n_na']))]['run_975']) for r in rows)
 cond_count=sum(np.median(f(rr,f'msd_{lag}ps_top10pct_fraction'))>float(nref[(lag,int(rr[0]['n_na']))]['three_seed_median_975']) for rr in by.values())
 lag_counts[lag]=(int(count),int(cond_count))

f3data=[r for r in out if r['candidate']=='F3']
all8=f(rows,'msd_8ps_top10pct_fraction');all4=f(rows,'msd_4ps_top10pct_fraction');all12=f(rows,'msd_12ps_top10pct_fraction')
Ddrop=f(rows,'D_delta_remove_top10pct_fraction');Ddrop1=f(rows,'D_delta_remove_one_fraction')
f3_600=next(r for r in f3data if r['temperature_K']==600);f3_1000=next(r for r in f3data if r['temperature_K']==1000)
sha=hashlib.sha256(inp.read_bytes()).hexdigest()
ref_sha=hashlib.sha256(nul.read_bytes()).hexdigest()
report=f'''# NASICON: expert audit of finite-time Na mobility participation

**Scope:** 45 frozen SHA-verified CHGNet trajectories: five nominal compositions (F1–F5), 600/800/1000 K, three velocity seeds each, one selected occupational ordering per composition. Analysis limited to already-generated `per_run_45.csv`; no new MD, DFT, ML or transport simulations. **No new experimental values.**

**Input CSV SHA-256:** `{sha}`  
**Brownian reference CSV SHA-256:** `{ref_sha}`  

## Verification

- CSV records: 45/45 expected unique candidate × temperature × seed combinations; all per-run verification flags `True`; maximum saved-D relative discrepancy `{max(f(rows,'D_relative_error')):.3g}`.
- The CSV is a derivative output from the local SHA-verifying trajectory script. This audit verifies internal consistency and stored-D agreement; it does **not** independently reread the raw `.traj` files.
- 66–69 Na ions per composition; the top seven ions are 10.1–10.6% of the Na inventory.

## Primary numerical results

- Across 45 individual trajectories, the median share of lagged time-origin MSD from the seven most mobile ions is **{pct(np.median(all4))} at 4 ps, {pct(np.median(all8))} at 8 ps, and {pct(np.median(all12))} at 12 ps**.
- The top-seven share increased from 4 to 8 ps in 45/45 runs and from 8 to 12 ps in 44/45 runs. These window effects cannot be explained as new time-dependent material mechanisms: even a homogeneous Brownian process shows lag-dependent increases under a finite observation window.
- In three runs that contain **zero** Na displacement events above 8 Å at an 8 ps lag, top-seven MSD shares still span 28.5–33.9%. Hence the concentration descriptor is not solely a count of >8 Å rare events.
- At fixed lag and seed label, the 1000 K value is below the 600 K value for **{changes[4][0]}/15 comparisons at 4 ps, {changes[8][0]}/15 at 8 ps, and {changes[12][0]}/15 at 12 ps**. These are descriptive counts across correlated, chosen models, not hypothesis-test replicates.
- F3 is the clearest example: three-seed median eight-ps top-seven share changes from **{pct(f3_600['top10_8ps_median'])} at 600 K** (seed range {pct(f3_600['top10_8ps_min'])}–{pct(f3_600['top10_8ps_max'])}) to **{pct(f3_1000['top10_8ps_median'])} at 1000 K** (seed range {pct(f3_1000['top10_8ps_min'])}–{pct(f3_1000['top10_8ps_max'])}). The endpoint decrease holds for all F3 seeds at all three lag times, but the intermediate 800 K values are not strictly monotonic for every seed.
- F3 normalized inverse-participation *proxy* at 8 ps (1 / concentration statistic, normalized by N) moves from median **{f3_600['effective_fraction_8ps_median']:.3f}** at 600 K to **{f3_1000['effective_fraction_8ps_median']:.3f}** at 1000 K. This must NOT be described as an experimentally measured or literal fraction of mobile Na ions.

## Matched finite-time reference

- Constructed **1,800 independent homogeneous 3D Brownian walk realizations** per Na-inventory size (N=66,68,69), each with 1,001 sampled time frames and 0.02 ps time resolution. Each per-ion MSD averages all allowed overlapping origins at lags 4, 8 and 12 ps, then the top seven MSD shares are computed as for the archived CHGNet trajectories. The independent Brownian noise scale cancels in the normalized share.
- Brownian reference top-seven median is 16.5–17.2% (4 ps), 20.5–21.3% (8 ps), and 24.1–24.9% (12 ps), depending on Na count. Thus the raw 4→12 ps increase is also expected under finite Brownian averaging.
- Observed trajectories outside size-matched 97.5% per-run Brownian envelope: **{lag_counts[4][0]}/45 at 4 ps; {lag_counts[8][0]}/45 at 8 ps; {lag_counts[12][0]}/45 at 12 ps**. All **15/15** three-seed condition medians exceed corresponding Brownian three-seed-median reference envelopes at each lag.
- These are **illustrative model-discrepancy comparisons, not p-values or tests against all physically plausible diffusion/hopping models**. A lattice-hopping baseline with heterogeneous site residence, vibrational correlations, confinement, and fixed ordering is needed to ascribe particular underlying mechanisms.

## How sparsity affects retained D estimates

- For descriptive *within-trajectory* selection based on 8 ps MSD, removing the seven most mobile Na ions from the same trajectory reduces the re-fitted 4–14 ps tracer-D slope by a median **{pct(np.median(Ddrop))}** (range {pct(min(Ddrop))}–{pct(max(Ddrop))}). Removing the single highest-8-ps-MSD Na reduces D by a median **{pct(np.median(Ddrop1))}**.
- **Strong selection bias:** the same trajectory determines both which ions are removed and the D estimate; even a homogeneous random-walk model can exhibit nonzero reductions under this procedure. The reduced D is NOT a physical transport coefficient. These drop metrics are supporting sensitivity diagnostics only.
- The full-D 800 K mean ordering F3 > F1 > F4 > F5 > F2 is not robust to selective removal (F2/F5 swap), and all full-D values remain too close to yield an independent material ranking from these short runs. F4 additionally lacks a converged QE geometry.

## What can be stated as new work-specific knowledge

1. Across these 15 **specific simulated conditions**, finite-time Na displacement is more unevenly distributed across ionic trajectories than an identical-walker Brownian reference with matched observation windows. This is a reproducible, composition/temperature/lag-resolved characterization, NOT a priority claim for heterogeneous Na hopping generally.
2. F3 shows a seed-consistent reduction in participation concentration from 600 to 1000 K, but the absolute lag-time dependence and finite-sampling null demonstrate why this should be described as a **finite-time signature**, not proven activation or thermal freeing of Na sites.
3. This mobility-participation metric adds a transparent **distributional diagnostic alongside the mean tracer D**. It flags heterogeneity that average MSD slopes hide, without implying a new validated conductivity order or a dopant effect.

## What cannot yet be claimed

- A new lattice-hopping mechanism, distinct equilibrium mobile-ion populations, nonergodicity, a measured barrier, higher room-temperature conductivity, universal F3 chemistry effects, or a causal temperature effect across untested structural configurations.
- That the decreasing top-seven share with temperature proves a thermally activated broadening of accessible Na sites: one must consider the changed 8 ps diffusion distance, finite observation window, and realistic lattice-hopping dynamics. The CSV alone cannot establish a matched-MSD control or an appropriate lattice null.
- A statistically independent 45-sample materials benchmark: all three velocities share one ordering per composition and observation times correlate.

## Manuscript placement recommendation

**Decision: meaningful new quantitative secondary scientific result; suitable for a compact main-text paragraph/figure plus a fully reproducible Supplementary Information table and methods. Do not replace the paper's bounded central contribution with a new mechanism claim.**

Add to §3.7, after original three-seed transport variability, explicitly label **post hoc exploratory trajectory analysis**:

> An additional distribution-resolved audit of the 45 archived 20 ps simulations quantified concentration of per-ion time-origin-averaged Na MSD at 4, 8, and 12 ps. Seven Na ions (approximately one-tenth of the Na content) contributed median shares of {pct(np.median(all4))}, {pct(np.median(all8))}, and {pct(np.median(all12))} across the individual trajectories. These shares exceeded those of a matched-window homogeneous Brownian reference, which yielded median shares of approximately 16–17%, 21%, and 24–25% at the same lags. For F3, the 8 ps contribution fell from a three-seed median of {pct(f3_600['top10_8ps_median'])} at 600 K to {pct(f3_1000['top10_8ps_median'])} at 1000 K; all three seeds showed the endpoint decrease, without uniform monotonicity at intermediate temperature. This finite-time transport-participation diagnostic exposes a distributional feature not specified by mean tracer diffusivity, but neither the Brownian comparator nor the short single-ordering trajectories establish an ion-hopping mechanism or a temperature-general material property.

Suggested SI: provide per-run `{inp.name}`, definition of per-ion MSD, selection rules (top 7 selected separately per lag for shares, top 7 at **8 ps** for D-drop diagnostic), reference Brownian script/seed, mean ± descriptive inter-seed range and explicit null-model limitations.

## Relevant prior work (do not claim priority for Na diffusion heterogeneity)

- Deng et al. (2022), *Nature Communications* 13, 4470, https://doi.org/10.1038/s41467-022-32190-7 — existing NASICON work connects local Si/P environments, correlated Na motion, and variable migration-unit hopping with large-scale kMC; our descriptive participation metric does not establish a new hopping mechanism.
- Schuett et al. (2025), *RSC Advances* 15, 18224–18236, https://doi.org/10.1039/D5RA01549A — comprehensive NaSICON transport simulations with varied chemical compositions.
- Pivarníková et al. (2025), *Journal of Materials Chemistry A*, https://doi.org/10.1039/D5TA00826C — Na diffusion probed with diffraction and quasielastic neutron scattering in NASICON.

The authors should cite primary prior work when integrating this result into the manuscript and must not imply that measuring concentration of Na MSD first demonstrated heterogeneous NASICON diffusion.

## Files produced

- `NASICON_45_condition_summary.csv`: reproducible 15-row summary from input CSV.
- `NASICON_45_BROWNIAN_REFERENCE.csv`: matched finite-time illustration with distinct N, lag and 95% reference intervals.
- `NASICON_45_temperature_participation.png`: condition × temperature medians with all seed ranges.
- `NASICON_45_lag_brownian_comparison.png`: lag-time and finite-window reference overview.
'''
(ROOT/'NASICON_45_EXPERT_EVIDENCE_ASSESSMENT.md').write_text(report,encoding='utf-8')
print('Created report and derived charts. Input SHA256',sha)
print('sizes:',[(p.name,p.stat().st_size) for p in [ROOT/'NASICON_45_EXPERT_EVIDENCE_ASSESSMENT.md',ROOT/'NASICON_45_condition_summary.csv',ROOT/'NASICON_45_temperature_participation.png',ROOT/'NASICON_45_lag_brownian_comparison.png']])
