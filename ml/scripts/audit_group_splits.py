#!/usr/bin/env python3
"""Record train/test group sizes for the five-repeat nested validation design."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'ml/scripts'))
from modeling import SEED, groups_for_scheme

train = pd.read_csv(ROOT / 'data/curated/analysis_dataset.csv')
schemes = ('chemistry_grouped', 'publication_grouped', 'chemistry_publication_connected')
y = train.log10_sigma.to_numpy(float)
fold_rows = []
group_rows = []

for scheme in schemes:
    groups = groups_for_scheme(train, scheme)
    counts = pd.Series(groups).value_counts()
    group_rows.append({
        'scheme': scheme,
        'n_targets': len(train),
        'n_groups': len(counts),
        'largest_group_targets': int(counts.max()),
        'largest_group_target_fraction': float(counts.max() / len(train)),
        'singleton_groups': int((counts == 1).sum()),
    })
    for repeat in range(5):
        splitter = GroupKFold(
            n_splits=min(5, len(counts)), shuffle=True, random_state=SEED + repeat
        )
        encountered = set()
        for fold, (tr, te) in enumerate(splitter.split(train, y, groups)):
            train_groups = set(groups[tr])
            test_groups = set(groups[te])
            assert train_groups.isdisjoint(test_groups)
            assert not (encountered & set(te))
            encountered.update(te)
            fold_rows.append({
                'scheme': scheme,
                'repeat': repeat,
                'fold': fold,
                'training_targets': len(tr),
                'held_out_targets': len(te),
                'training_groups': len(train_groups),
                'held_out_groups': len(test_groups),
                'largest_held_out_group': int(pd.Series(groups[te]).value_counts().max()),
            })
        assert len(encountered) == len(train)

out = ROOT / 'ml/results/nested_cv'
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(group_rows).to_csv(out / 'group_split_summary.csv', index=False)
pd.DataFrame(fold_rows).to_csv(out / 'group_split_folds.csv', index=False)
print(pd.DataFrame(group_rows).to_string(index=False))
print('GROUP_SPLIT_AUDIT: PASS')
