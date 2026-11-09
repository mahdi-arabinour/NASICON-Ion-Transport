# ML results — active 122-measurement NASICON release

## Inputs and unchanged computational method

**122 individual records** are the sole active conductivity source. These are aggregated by `median(log10 conductivity)` into **107 unique canonical targets**. The ML pipeline uses **10 chemistry-derived features**, ExtraTrees/XGBoost hyperparameter candidates, random seed `314159`, chemistry/publication/connected grouped folds, and ten-seed full-candidate scoring. The separately generated chemical design universe contains **38,325** charge-balanced formulas. CHGNet, MD, and DFT outputs form a separate retained atomistic evidence layer.

## Primary leakage-resistant nested model assessment

These are the 5-repeat nested outer grouped-validation results for the **equal-weight (50/50) ExtraTrees + XGBoost** predictor. XGBoost hyperparameter choice is nested inside each outer training fold.

| Grouped scheme | R² (mean ± repeat SD) | MAE (log10 units) | RMSE (log10 units) |
|---|---:|---:|---:|
| chemistry_grouped | 0.5905 ± 0.1057 | 0.3031 | 0.4058 |
| chemistry_publication_connected | 0.5942 ± 0.0229 | 0.3062 | 0.4063 |
| publication_grouped | 0.4902 ± 0.2173 | 0.3216 | 0.4488 |

The ten-repeat fixed-parameter, six-family model-comparison and additional grouped results are separately in `ml/results/model_comparison/`. The ten-repeat evaluation is **not interchangeable** with the nested scores in this table. Smaller subgroup sizes and publication held-outs remain unstable; standard deviations of repeats are not confidence intervals.

## Recomputed 38,325-formula screening

Full output: `screening/predictions/candidate_predictions.csv` (38,325 rows). This includes ExtraTrees and XGBoost mean predictions and ten-seed ranks, their 50/50 mean/rank, neighbor-distance applicability-domain fields, and training-range flags. `screening/composition_space/candidate_universe.csv` defines the chemical formulas and candidate IDs.

**Ten atomistically investigated candidates under the 122 model:** the cross-validated ensemble is the primary predictor (9/10 in its discovery-pool top 50; 10/10 top 100). ExtraTrees-only ranks are secondary (10/10 top 50). All ten lie inside the applicability domain. The active shortlist data and the candidate-specific chemistry rationales are in `screening/selected_10/selected_candidates_scored.csv` and `screening/selected_10/SELECTION_RATIONALE.md`.

## Cross-validation extensions and uncertainty

- Exact-25°C and explicit-total target-definition subset results: `ml/results/sensitivity/target_sensitivity_summary.csv`.
- Repeated model screen, compact-vs-expanded descriptors, five-repeat nested hyperparameter selection, secondary random split: `ml/results/model_comparison/` and `ml/results/nested_cv/`.
- Chemistry-family-disjoint split-conformal calibration: `ml/results/conformal/`.
- Nominal 80%/90% conformal interval held-out coverage: 0.9449 / 0.9449 across ten repeats; these conservative intervals do not prove calibration outside the studied families.
- Recomputed reproducible 100-permutation reduced-tree grouped null diagnostic: observed R²=0.5298, empirical p=0.0099. **Reduced 30-tree models** used for that separate signal test, not for main nested R².

## Ten-candidate chemical comparison set

Nine of the ten atomistically investigated compositions score within the primary ensemble top 50 of 38,291 training-unseen formulas and all ten in its top 100. The Ca0.10/Hf comparison case has ensemble discovery position 72 (full-grid median rank 74.5); ExtraTrees-only ordering places all ten within its own top 50. All ten lie inside the calculated applicability domain. The ten-material chemistry-informed set spans matched In/Ga pairs, Ca concentration pairs in Zr and Hf hosts, Y/Sr controls, and a Zn-containing host comparison. The choice of ten balances predicted transport promise, descriptor-domain support, chemical contrasts, and computational tractability; it is not asserted as an algorithmically unique numeric top-ten solution.

## Literature-source status and measurement limitations

- All 122 measurements are author-verified A1 records. Equal-conductivity observations from different processing conditions remain separate experimental records where the recorded specimens differ.
- The two 0.96 mS/cm observations `NASICON_RAW_0273` and `NASICON_RAW_0275` are separately retained author-verified source records. `NASICON_RAW_0252` keeps its original DOI and its recorded corroborating source note; `NASICON_RAW_0268` keeps its recorded original DOI. No original DOI is reassigned by this cleanup.
- Near-room-temperature setpoints and conductivity components vary across the source studies. Figure-derived measurements are identified where applicable; digitization precision is a methodological limitation and does not alter their A1 source status.

## Checkpoint and file-integrity verification

- Structure, CHGNet, MD, DFT, mechanism, validation, and environment outputs are retained as independent calculation records.
- The 38,325-candidate design space is complete under the specified nominal formula-generation rules; 34 previously measured composition matches are flagged, leaving 38,291 discovery-eligible formulas.
- The source measurement file contains exactly 122 unique record IDs and supplies all accepted ML input observations.
- The candidate scoring table contains only 122-model predictions and ranks; the atomistic results are separate model-independent simulations.

The associated manuscript and Supplementary Information describe the current 122-observation-model analysis and retained atomistic evidence; corresponding figures and source files are retained in `figures/` and `validation/`.
