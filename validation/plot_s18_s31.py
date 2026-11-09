#!/usr/bin/env python3
"""Replot SI Figures S18/S31 from source-linked CSV data.

S18 is *not* a phase diagram: original source-incomplete phase-count art is
replaced by a traceable Materials Project candidate-lookup results.
S31 plots regenerated nested-validation means. Neither figure trains models,
starts calculations, downloads MP data, or changes source observations.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPO=Path(__file__).resolve().parents[1]

def rows(path):
 with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def plot_s18(out):
 p=REPO/'screening/selected_10/novelty/databases/materials_project/FINALIST_MP_LOOKUP_EVIDENCE.csv'
 a=rows(p)
 assert len(a)==5 and [v['finalist'] for v in a]==[f'F{i}' for i in range(1,6)]
 for v in a:
  assert int(v['exact_formula_hits'])==0
  assert v['candidate_energy_above_hull']=='NOT_EVALUATED'
 count=np.array([int(v['chemical_system_neighbor_entries']) for v in a])
 near=np.array([float(v['nearest_atomic_fraction_L2']) for v in a])
 names=[v['finalist'] for v in a]

 fig,axes=plt.subplots(1,2,figsize=(13.1,5.32),dpi=300)
 fig.subplots_adjust(left=.070,right=.985,top=.82,bottom=.25,wspace=.30)
 ax=axes[0];b=ax.bar(names,count,width=.56,color='#5c89e6')
 ax.set_ylim(0,8.1); ax.set_yticks([0,2,4,6,8]);ax.set_ylabel('Recorded chemical-system entries (n)')
 ax.set_title('a  Materials Project chemical-system search',loc='left',fontsize=14,pad=13)
 for bar,v in zip(b,count):ax.text(bar.get_x()+bar.get_width()/2,v+.12,str(v),ha='center',va='bottom',fontsize=10)
 ax2=axes[1];c=ax2.bar(names,near,width=.56,color='#55c89f')
 ax2.set_ylim(0,.09);ax2.set_yticks([0,.02,.04,.06,.08]);ax2.set_ylabel('Nearest-entry atomic-fraction L2 distance')
 ax2.set_title('b  Nearest recorded composition',loc='left',fontsize=14,pad=13)
 for bar,v in zip(c,near):ax2.text(bar.get_x()+bar.get_width()/2,v+.002,f'{v:.3f}',ha='center',va='bottom',fontsize=9)
 for ax in axes:
  ax.spines[['top','right']].set_visible(False)
  ax.tick_params(axis='both',labelsize=10)
 fig.suptitle('Materials Project lookup: five modeled NASICON finalists',fontsize=17,y=.97)
 fig.text(.5,.11,'No exact-formula matches among the five queried finalist compositions.',
  fontsize=10,ha='center')
 fig.text(.5,.062,'Database lookup only; neither a competing-phase analysis nor a candidate energy-above-hull calculation.',
  fontsize=10,ha='center',color='#555555')
 fig.savefig(out,dpi=300,metadata={'Software':'matplotlib'})
 plt.close(fig)

def plot_s31(out):
 p=REPO/'ml/results/total_conductivity/Figure_S31_plot_data.csv'
 a=rows(p);assert len(a)==8
 cs=[];ps=[];labels=[]
 for i in range(0,8,2):
  u=a[i:i+2]
  assert [v['blocking'] for v in u]==['chemistry','publication']
  labels.append(u[0]['bar_label'].replace('Coded 25 C','Coded 25°C').replace('Rebuilt total+25 C','Total + 25°C').replace('Rebuilt total','Total'))
  cs.append(float(u[0]['plotted_r2']));ps.append(float(u[1]['plotted_r2']))
 x=np.arange(4);w=.33
 fig,ax=plt.subplots(figsize=(9,5.22),dpi=200)
 fig.subplots_adjust(left=.10,right=.985,top=.895,bottom=.19)
 ax.bar(x-w/2,cs,width=w,color='#277ab4',label='Chemistry-grouped')
 ax.bar(x+w/2,ps,width=w,color='#ff7f0e',label='Publication-grouped (reference / midpoint)')
 for j,i in enumerate([5,7]):
  row=a[i];center=x[j+2]+w/2
  assert row['display_rule'].startswith('midpoint')
  u17=float(row['U2017_r2']);u19=float(row['U2019_r2'])
  assert abs((u17+u19)/2-float(row['plotted_r2']))<1e-12
  ax.hlines(y=u17,xmin=center-.11,xmax=center+.11,color='#176aa2',linewidth=2.4,zorder=7)
  ax.hlines(y=u19,xmin=center-.11,xmax=center+.11,color='#222222',linewidth=2.4,zorder=8)
 ax.plot([],[],color='#176aa2',lw=2.4,label='U2017 scenario tick (restricted subsets)')
 ax.plot([],[],color='#222222',lw=2.4,label='U2019 scenario tick (restricted subsets)')
 ax.set_ylim(-.12,.83)
 ax.axhline(0,lw=.7,color='#777777')
 ax.set_xticks(x,labels,rotation=9,ha='right')
 ax.set_ylabel('Five-repeat mean held-out R²')
 ax.set_title('Grouped validation across conductivity cohorts',fontsize=12)
 ax.legend(loc='upper right',fontsize=7.6,frameon=True)
 ax.tick_params(axis='both',labelsize=9)
 fig.savefig(out,dpi=200,metadata={'Software':'matplotlib'})
 plt.close(fig)

if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('--output-dir',type=Path,default=REPO/'figures')
 args=ap.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
 for n,func in [('Figure_S18.png',plot_s18),('Figure_S31.png',plot_s31)]:
  func(args.output_dir/n); print('WROTE',args.output_dir/n)
