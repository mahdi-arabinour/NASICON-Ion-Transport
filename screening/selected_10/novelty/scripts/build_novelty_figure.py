#!/usr/bin/env python3
"""Regenerate the novelty landscape from screening/selected_10/novelty/PRIOR_ART_MATRIX.csv."""
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[3]
df=pd.read_csv(ROOT/'screening/selected_10/novelty/PRIOR_ART_MATRIX.csv')
ratings={'Low':0.6,'Low-Moderate':1.1,'Moderate':1.7,'Moderate-High':2.2,'High':2.7,'Very high':3.0}
cols=['prior_art_proximity','compositional_differentiation','mechanistic_value']
arr=np.array([[ratings[x] for x in df.loc[i,cols]] for i in range(len(df))])
fig,ax=plt.subplots(figsize=(7.4,5.6)); im=ax.imshow(arr,aspect='auto',vmin=0,vmax=3,cmap='viridis')
ax.set_xticks(range(3),['Prior-art\nproximity','Compositional\ndifferentiation','Mechanistic\nvalue'])
ax.set_yticks(range(len(df)),[f"{i+1}  {c}" for i,c in enumerate(df.composition)])
for i in range(len(df)):
    for j,c in enumerate(cols):
        ax.text(j,i,df.loc[i,c],ha='center',va='center',fontsize=7,color='white' if arr[i,j]>1.7 else 'black')
ax.set_title('Candidate novelty landscape: proximity is not the same as scientific value')
cb=fig.colorbar(im,ax=ax,pad=0.02,shrink=0.8); cb.set_label('Ordinal literature assessment')
fig.tight_layout(); out=ROOT/'screening/selected_10/novelty/figures'; out.mkdir(parents=True,exist_ok=True)
for ext in ['png','pdf','svg']: fig.savefig(out/f'novelty_landscape.{ext}',dpi=600 if ext=='png' else None,bbox_inches='tight')
