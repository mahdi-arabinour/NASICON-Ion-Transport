"""Checks for stored rank-tie and grouped-fold diagnostics."""

from pathlib import Path
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def test_tie_audit_keeps_historical_primary_panel():
    report = json.loads((ROOT / 'ml/results/model_comparison/rank_tie_audit_summary.json').read_text())
    assert all(report[f'primary_ensemble_top{k}']['membership_unchanged'] for k in (10, 50, 100))
    assert report['investigated_candidates']['primary_median_ranks_unchanged']
    assert report['investigated_candidates']['original_top50_members'] == 9
    assert report['investigated_candidates']['tie_aware_top50_members'] == 9
    selected = pd.read_csv(ROOT / 'ml/results/model_comparison/rank_tie_audit_selected_candidates.csv')
    assert len(selected) == 10
    assert selected['candidate_id'].is_unique
    assert (selected.preferred_original_median_rank == selected.preferred_tie_aware_median_rank).all()


def test_group_split_counts_and_fold_coverage():
    summary = pd.read_csv(ROOT / 'ml/results/nested_cv/group_split_summary.csv').set_index('scheme')
    expected = {
        'chemistry_grouped': (40, 15),
        'publication_grouped': (34, 22),
        'chemistry_publication_connected': (19, 55),
    }
    for name, (n_groups, largest) in expected.items():
        assert summary.loc[name, 'n_groups'] == n_groups
        assert summary.loc[name, 'largest_group_targets'] == largest
    folds = pd.read_csv(ROOT / 'ml/results/nested_cv/group_split_folds.csv')
    assert len(folds) == 75
    for _, group in folds.groupby(['scheme', 'repeat']):
        assert len(group) == 5
        assert group.held_out_targets.sum() == 107
        assert ((group.held_out_targets + group.training_targets) == 107).all()
        assert (group.held_out_groups >= 1).all()
