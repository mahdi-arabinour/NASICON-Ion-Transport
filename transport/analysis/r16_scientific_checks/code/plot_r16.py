#!/usr/bin/env python3
"""Recreate SI Figure S42 using verified, already-saved R16 audit results."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
exposure=pd.read_csv(ROOT/'r16_20261025/evidence/R16_52_SCORE_ONLY_TRAINING_EXPOSURE.csv')
with_g=int(exposure.other52_predictions_trained_with_giant_55.sum())
without_g=int(exposure.other52_predictions_trained_without_giant_55.sum())
assert with_g+without_g==520
fig, ax=plt.subplots(figsize=(8.3,3.1),dpi=190)
fig.subplots_adjust(bottom=0.34,top=0.77)
ax.barh([0],[with_g],color='#3e6688',height=0.51,label='Training included 55-target component')
ax.barh([0],[without_g],left=[with_g],color='#a4b6c5',height=0.51,label='Training withheld 55-target component')
ax.text(with_g/2,0,f'{with_g} / 520  ({with_g/520:.1%})',va='center',ha='center',color='white',fontweight='bold',fontsize=12)
ax.text(with_g+without_g/2,0,f'{without_g}  ({without_g/520:.1%})',va='center',ha='center',fontsize=9)
ax.set_xlim(0,520)
ax.set_ylim(-0.58,0.72)
ax.set_yticks([])

ax.set_title('R16: removing a component from scoring does not remove it from training',fontweight='bold',fontsize=11,pad=12)
ax.spines[['top','right','left']].set_visible(False)
fig.legend(loc='lower center',bbox_to_anchor=(0.5,0.12),ncol=2,frameon=False,fontsize=8.4)
fig.text(0.5,0.035,'Same 52 targets recur across 10 split repeats; these are not independent samples.',ha='center',fontsize=8,color='#4f5b64')
# Fixed bottom margin reserves space for a nonoverlapping legend and footnote.
out=ROOT/'r16_20261025/figures/FIG_S42_R16_SCORE_ONLY_TRAINING_EXPOSURE.png'
fig.savefig(out,dpi=190,bbox_inches='tight')
plt.close(fig)
print('wrote',out)
