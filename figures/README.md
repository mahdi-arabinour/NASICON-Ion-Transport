# Figures

The `figures/` directory contains the ten figures from the main manuscript (`Figure_01.png`–`Figure_10.png`) and 44 figures from the Supplementary Information (`Figure_S01.png`–`Figure_S44.png`). Each file is numbered to match the corresponding manuscript caption.

Figure S18 reports Materials Project chemical-system lookup counts and the distances to nearest recorded compositions, not competing-phase energies or candidate phase stability. Figure S31 compares grouped cross-validation results for the source-defined conductivity cohorts. Both are generated from the retained data using `validation/plot_s18_s31.py` and checked by `validation/verify_supplementary_reconciliation.py`.

Figure S38 shows training exposure in a scored-only, post-selection model diagnostic (439/520 predictions with the large component in training). Its underlying image and analysis inputs are retained in `ml/results/` and `transport/analysis/`. Figures S39–S44 present the remaining grouped-validation, structural-QC and finite-time-transport diagnostics. Full figure identities, data relationships and checksums are listed in `validation/FIGURE_EDITION_MANIFEST.csv`.

Figures are research visualizations and do not substitute for experimental ceramic conductivity or establish equilibrium phase stability.
