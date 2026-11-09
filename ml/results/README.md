# Machine-learning results (current 122-release)

All active `ml/results/` tables in the revised repository are regenerated using 107 composition targets derived from 122 experimental measurements, without changing the 10-feature model family, hyperparameter search, seed, grouped splits, or evaluation script settings. `screening/predictions/candidate_predictions.csv` stores new predictions/ranks for all 38,325 chemical formulas. Figure scripts regenerate the figures from these result tables.

The full nested 5-repeat grouped model comparison is in `nested_cv/model_benchmark_nested_summary.csv`; the 10-repeat fixed-parameter group comparison is in `model_comparison/model_comparison_summary.csv`. The two evaluations estimate different protocols and their values must not be swapped.

The permutation test uses a reduced-tree diagnostic separately coded in `ml/scripts/run_grouped_permutation.py`; it is **not** the full nested model and must not be treated as a full model-performance estimate. `null_test.json` reports the exact permutation convention and observed result.
