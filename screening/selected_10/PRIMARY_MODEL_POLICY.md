# Primary screening model, cohort and ranking policy

- Training: 122 conductivity source records, aggregated into 107 nominal-composition targets.
- Design: 38,325 generated nominal formulas from the reproducible charge-balancing grid.
- Discovery pool: 38,291 unique nominal formulas after flagging 34 overlaps with training targets.
- **Primary predictive model: 50:50 ExtraTrees/XGBoost ensemble.** This model has the highest reported mean grouped R2 for chemistry, publication, and chemistry/publication-connected validation. This was determined from grouped validation, not from compatibility with previously modeled structures.
- Ranking: ascending median of ten seeded **full-grid ensemble ranks**, with descending ten-seed mean ensemble-predicted log10 conductivity breaking tied medians. The primary top 50 and top 100 are taken among training-unseen formulas only. A median *rank value* need not equal the row's discovery-pool *position*.
- Outcome: nine of the ten physically investigated formulas appear in the **primary ensemble top 50**, and all ten within its top 100. The Ca0.10/Hf composition is primary ensemble position 72 (median full-grid rank 74.5). It is kept for Ca-concentration and framework comparisons, not reclassified as primary top50.
- Sensitivity: ExtraTrees alone places all ten in its independent top50. The results of both models remain visible.
- Scientific boundary: the model ranks existing and proposed nominal formulas; it does not predict stability or experimentally prove performance. No prospective ensemble-based algorithm is claimed to have uniquely selected these ten compositions, which were already represented by completed CHGNet and DFT work.

### Primary versus secondary output-field names

In `candidate_predictions.csv`, the 50:50 primary ensemble has explicit `preferred_*` names; redundant unqualified aliases have been removed. The explicit `et_*` fields report the ExtraTrees-only sensitivity model. The human-reviewed 20-candidate table uses explicit `et_pred_mean` and `et_rank_median` columns for ExtraTrees. The new DFT status mapping comes from `dft/finalist_dft_status.csv`, not from any model prediction.
