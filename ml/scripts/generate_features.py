#!/usr/bin/env python3
from pathlib import Path
import sys
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "scripts"))
from chemistry import parse_formula, composition_to_features
from modeling import FEATURES

def add_features(df):
    feats=pd.DataFrame([composition_to_features(parse_formula(x)) for x in df['composition']],index=df.index)
    return pd.concat([df,feats],axis=1)

if __name__=='__main__':
    src=ROOT/'data/curated/analysis_dataset.csv'; out=ROOT/'ml/results/grouped_validation/analysis_features.csv'
    add_features(pd.read_csv(src)).to_csv(out,index=False)
    print(out)
