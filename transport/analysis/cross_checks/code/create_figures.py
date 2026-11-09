#!/usr/bin/env python3
"""Replot only archived R07 and R15 read-only descriptive statistics."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
def rows(n):
 with (ROOT/'results'/n).open(newline='') as f:return list(csv.DictReader(f))

def main():
    a=rows('R07_CONFIG_STATUS_AND_SPREAD.csv')
    lab=[f'C{i+1}' for i in range(len(a))]
    x=list(range(10))
    passn=[int(r['strict_converged_qc_pass']) for r in a]
    rev=[int(r['converged_qc_review']) for r in a]
    stop=[int(r['max_steps_qc_pass']) for r in a]
    spreads=[float(r['energy_spread_meV_atom']) for r in a]
    fig,ax=plt.subplots(1,2,figsize=(11.6,3.8),layout='constrained')
    ax[0].bar(x,passn,label='Converged + geometric QC pass')
    ax[0].bar(x,rev,bottom=passn,label='Converged; review flag')
    ax[0].bar(x,stop,bottom=[q+v for q,v in zip(passn,rev)],label='Reached max steps; geometric QC pass')
    ax[0].set_xticks(x,lab);ax[0].set_ylim(0,11);ax[0].set_ylabel('Orderings per composition')
    ax[0].legend(frameon=False,fontsize=7,loc='upper center',bbox_to_anchor=(0.5,-0.18))
    ax[0].set_title('Convergence and geometric-QC outcomes')
    ax[1].bar(x,spreads)
    ax[1].set_xticks(x,lab);ax[1].set_ylim(0,6.8)
    ax[1].set_ylabel('CHGNet energy spread (meV/atom)')
    ax[1].set_title('Strict-passing orderings only')
    fig.suptitle('Ten retained occupational configurations for each nominal chemistry',fontsize=11)
    fig.savefig(ROOT/'figures'/'FIG_S44_CONFIG_COVERAGE_AND_SPREAD.png',dpi=190,bbox_inches='tight')
    plt.close(fig)
    b=rows('R15_800K_TWO_SEED_DISPLACEMENT_AUDIT.csv')
    fig,ax=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    for i,(col,ttl) in enumerate([('fraction_displacement_gt4A','Displacement > 4 Å'),('fraction_displacement_gt6A','Displacement > 6 Å')]):
        for c,off in [('F2',-0.12),('F3',0.12)]:
            ss=[r for r in b if r['candidate']==c and r['lag_ps'] in ('8','12')]
            for j,seed in enumerate(('20260811','20260812')):
                rr=[r for r in ss if r['seed']==seed]
                ax[i].scatter([float(r['lag_ps'])+off+(j-0.5)*0.075 for r in rr],[float(r[col])*100 for r in rr],s=56,marker=('o' if c=='F2' else 's'),label=f'{c} seed {seed[-2:]}' if i==0 else None)
        ax[i].set_title(ttl);ax[i].set_xticks([8,12]);ax[i].set_xlabel('Displacement lag (ps)');ax[i].set_ylabel('Na displacement events (%)')
        ax[i].grid(axis='y',alpha=.18)
    h,l=ax[0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(0.5,-0.11),fontsize=8)
    fig.suptitle('F2/F3 comparison from two 20 ps trajectories each; overlapping origins are correlated',fontsize=10)
    fig.savefig(ROOT/'figures'/'FIG_S45_F2_F3_SEED_DISPLACEMENT_TAILS.png',dpi=190,bbox_inches='tight')
    plt.close(fig)
    print('PASS: two frozen-evidence figures written')
if __name__=='__main__':main()
