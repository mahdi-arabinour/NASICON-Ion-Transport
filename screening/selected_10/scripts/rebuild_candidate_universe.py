#!/usr/bin/env python3
"""Generate and verify the complete 38,325-formula charge-balanced NASICON design grid.

No unverified exclusions: enumerate every permitted composition exactly once.

Candidate IDs are the first sixteen hex digits of SHA256(printable_formula).
"""
from pathlib import Path
from itertools import combinations_with_replacement
import hashlib, argparse
import pandas as pd
ROOT=Path(__file__).resolve().parents[3]
ORIGINAL=ROOT/'screening/composition_space/candidate_universe.csv'
HOSTS=('Ge','Hf','Sn','Ti','Zr')
DOPANTS=('Al','Ca','Ga','In','Mg','Sc','Sr','Y','Zn')
TRIVALENTS={'Al','Ga','In','Sc','Y'}

def fmt(e,v):
    if v==0: return ''
    return e+( '' if abs(v-1)<0.000001 else f'{v:g}')


def composition_string(na, metal, silicon, phosphorus):
    return fmt('Na',na)+''.join(fmt(k,metal[k]) for k in sorted(metal)) + fmt('Si',silicon) + fmt('P',phosphorus)+'O12'


def composition_key(na, metal, silicon, phosphorus):
    d={'Na':na,'O':12,'P':phosphorus,'Si':silicon} | metal
    return '|'.join(f'{k}:{v:g}' for k,v in sorted(d.items()) if v>0)


def grid():
    for a,b in combinations_with_replacement(HOSTS,2):
        fractions=(1.0,) if a==b else (0.125,0.25,0.375,0.5,0.625,0.75,0.875)
        for r in fractions:
            for dop,amt in [('none',0.)]+[(k,amount) for k in DOPANTS for amount in (0.05,0.10,0.15,0.20)]:
                metal={a:round((2-amt)*r,4)}
                if a!=b:
                    metal[b]=round((2-amt)*(1-r),4)
                if dop!='none':
                    metal[dop]=amt
                for ix in range(15):
                    si=round(ix*.2,4); p=round(3-si,4)
                    charge=sum(v*(3 if el in TRIVALENTS else 2 if el in ('Ca','Mg','Sr','Zn') else 4) for el,v in metal.items())
                    na=round(24-charge-4*si-5*p,4)
                    if na<1 or na>3.8:continue
                    form=composition_string(na,metal,si,p)
                    key=composition_key(na,metal,si,p)
                    yield dict(candidate_id='NASICON_C_'+hashlib.sha256(form.encode()).hexdigest()[:16].upper(),composition=form,composition_key=key,host_a=a,host_b=b,host_pattern='pure_host' if a==b else 'mixed_host',dopant=dop,dopant_fraction=amt,si=si,na=na)



def build_universe():
    generated = pd.DataFrame(grid())
    assert len(generated) == 38325, f'Unexpected number of valid formulas: {len(generated)}'
    assert generated.composition_key.nunique() == len(generated), 'Duplicate composition keys'
    assert generated.composition.nunique() == len(generated), 'Duplicate human-readable formulas'
    assert generated.candidate_id.nunique() == len(generated), 'Candidate hash collision'
    train = pd.read_csv(ROOT/'data/curated/analysis_dataset.csv')
    assert len(train) == 107 and train.composition_key.nunique() == 107
    generated['in_122_training_data'] = generated.composition_key.isin(set(train.composition_key))
    assert int(generated.in_122_training_data.sum()) == 34, 'Training overlap changed; revisit discovery eligibility'
    cols=['candidate_id','composition','composition_key','in_122_training_data','host_a','host_b','host_pattern','dopant','dopant_fraction']
    return generated[cols].sort_values('composition').reset_index(drop=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true', help='Check current universe against exhaustive model')
    parser.add_argument('--output', type=Path, help='Write a regenerated universe to a CSV path')
    args=parser.parse_args()
    if args.verify_only and args.output:
        parser.error('--verify-only and --output cannot be combined')
    actual=build_universe()
    print('PASS: nominal design grid = 75 host choices x 37 dopant choices x 15 Si fractions = 41,625')
    print('PASS: charge neutrality and sodium 1.0-3.8 result in 38,325 unique formulas')
    print('PASS: 34 composition targets already represented in training measurements; 38,291 unseen formulas')
    if args.verify_only:
        frozen=pd.read_csv(ORIGINAL)
        pd.testing.assert_frame_equal(actual,frozen,check_dtype=False,check_exact=False,rtol=0,atol=1e-8)
        print('PASS: saved candidate universe equals exhaustive, reproducible design grid')
    else:
        dest=args.output or ORIGINAL
        dest.parent.mkdir(parents=True,exist_ok=True)
        actual.to_csv(dest,index=False)
        print('WROTE',dest,'with',len(actual),'formulas')

if __name__=='__main__':
    main()
