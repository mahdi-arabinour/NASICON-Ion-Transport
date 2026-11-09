# Conductivity-component and temperature sensitivity

## Definitions

- **Full cohort:** 122 literature conductivity observations aggregated to 107 nominal compositions; mixed reported conductivity components.
- **Total-conductivity cohort:** 66 source-classified total conductivity observations representing 58 compositions. Fifty-eight records are explicitly labeled total, with eight additionally reconciled using source tables (record IDs RAW_0269, 0270, 0272, 0268, 0289, 0290, 0291 and 0293). These author-source classifications are documented in `data/curated/total_conductivity/source_component_classification.csv`.
- **Total at exactly 25 °C:** 54 observations representing 49 compositions.
- **All conductivity components at exactly 25 °C:** 104 observations representing 92 compositions.

All four analytical cohorts derive from `data/literature/source_references.csv`. Group-attribution scenarios U2017 and U2019 vary the publication assignment for RAW_0268 only; they do not modify the conductivity or add observations. The 92-target publication grouping is based on the original ledger DOIs as specified in the source files.

## Numerical records

- `nested_folds_main.csv`, `nested_oof_main_225fold_9630oof.csv`, `nested_metrics_main.csv`, `nested_summary_main.csv`: 225 nested outer folds, 9,630 out-of-fold predictions and 135 model-repeat summaries for the principal cohort/grouping combinations.
- `coded_25C_*`: the separately evaluated 92-target exactly-25 °C full-endpoint cohort.
- `total_58_full_grid_predictions.csv`, `total_58_selected_10_rank_sensitivity.csv`: selected-candidate sensitivity under the total-conductivity model on the unchanged 38,325-formula universe.
- `Figure_S31_plot_data.csv`: numerical values and publication DOI scenario ticks used for Figure S31.
- `FROZEN_SOURCE_HASHES.csv`: checksums of the current release files containing source-locator amendments.
- `FROZEN_SOURCE_HASHES_PRE_AMENDMENT.csv`: historical byte hashes recorded before the source-locator amendments.
- `validation/FROZEN_SCIENTIFIC_COLUMN_HASHES.json`: independently recorded fingerprints of the unchanged scientific input fields and model DOI groupings.
- `validation/table_s25_checks.csv` and `validation/table_s28_checks.csv`: read-only checks of manuscript table values against the independent results.

## Reproduction

`ml/scripts/rebuild_total_conductivity.py` implements five-repeat nested grouped validation using the ten nominal composition descriptors, ExtraTrees and grouped inner-tuned XGBoost, with a 50/50 ensemble. Detailed calculation options are in `--help`.

```sh
python3 -B validation/verify_total_conductivity.py
sh reproduce.sh supplementary
```

For CPU-only full regeneration of these cohorts (requires the model dependencies and may require considerable CPU time), write to an external output directory rather than changing deposited files:

```sh
OUT=/tmp/nasicon_total_models
python3 ml/scripts/rebuild_total_conductivity.py --repo . --out "$OUT" --mode nested --cohorts full_107 --schemes chemistry_grouped publication_grouped chemistry_publication_connected --repeats 5 --resume
python3 ml/scripts/rebuild_total_conductivity.py --repo . --out "$OUT" --mode nested --cohorts total_58 total_25C_49 total_58_U2019 total_25C_49_U2019 --schemes chemistry_grouped publication_grouped --repeats 5 --resume
python3 ml/scripts/rebuild_total_conductivity.py --repo . --out "$OUT" --mode nested --cohorts exact_25C_ledger --schemes chemistry_grouped publication_grouped --repeats 5 --resume
python3 ml/scripts/rebuild_total_conductivity.py --repo . --out "$OUT" --mode rank --cohorts total_58
```

The 58-target publication-grouped R² scores are approximately 0.050 (U2017) and 0.048 (U2019). These are retrospective holdout metrics, **not** a prospective validation of experimental total conductivity. An R² difference between cohorts with different membership, chemistry and source coverage cannot be attributed solely to the conductivity-component definition.
