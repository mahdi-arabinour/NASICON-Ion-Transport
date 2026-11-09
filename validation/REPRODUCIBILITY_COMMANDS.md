# Reproducibility guide

The canonical observation ledger is `data/literature/source_references.csv`. The DOI attribution crosswalk and composition-level cohorts are derived from that ledger. All commands below are run from the repository root.

## Read-only checks

```sh
sh reproduce.sh preflight
sh reproduce.sh supplementary
python3 -B validation/verify_total_conductivity.py
python3 -B transport/analysis/f1_f2_cross_layer/analyze.py --verify
python3 -B dft/run_portable_dft.py validate
```

The preflight checks the complete source-file SHA-256 inventory, dataset sizes, candidate/structure/finalist identity, original trajectories, and recorded QE statuses. Supplementary checks reconcile Tables S25 and S28 with source data, rerender Figures S18 and S31, and verify bar geometry against checksum-verified publication images. PNG byte equality is not portable across Matplotlib/FreeType environments. The total-target checker validates cohort membership and nested grouped-model numerical outputs. The matched F1/F2 checker verifies ten paired structures, two accepted QE geometries and six 800 K trajectories. QE `validate` checks metadata but does not run QE or require the third-party UPF files.

## Available source/analysis implementations

| Question | Authoritative files / code |
|---|---|
| Original literature values and source attributions | `data/literature/source_references.csv`, `source_attribution_crosswalk.csv` |
| Curated response and original grouping | `data/curated/analysis_dataset.csv`, `ml/results/grouped_validation/analysis_features.csv` |
| Grouped nested ML evaluation | `ml/scripts/run_model_benchmark.py`, saved `ml/results/nested_cv/` |
| Total-only and exactly-25 °C sensitivity | `ml/scripts/rebuild_total_conductivity.py`, `ml/results/total_conductivity/` |
| Formula universe and shortlist | `screening/composition_space/candidate_universe.csv`, `screening/predictions/candidate_predictions.csv`, `screening/selected_10/selected_candidates.csv` |
| Original ordering and CHGNet relaxations | `structures/explicit_100/`, `chgnet/static/` |
| Original ASE trajectories and transport replay | `raw_md/trajectories/`, `transport/analysis/trajectory_sensitivity/reanalyze_45_raw_traj.py` |
| Na-displacement and finite-time controls | `transport/analysis/na_participation/`, `transport/analysis/mechanism/` |
| Selected QE evidence and geometry | `dft/qe_evidence/`, `dft/calculation_manifest.csv`, `validation/scientific_checks/structural_strengthening/authoritative_qe_cifs/` |
| Publication figures and their evidence tables | `figures/`, `validation/FIGURE_EDITION_MANIFEST.csv` |

All executable data references use paths relative to the repository root. The 45 `.traj` files are stored under `raw_md/trajectories/F*/{600,800,1000}K/seed_*/md.traj`. Their original SHA-256 values are recorded in the trajectory manifest. Additional source-provenance records use `NOT_DISTRIBUTED:<filename>` where an upstream force calculation or environment-specific file is absent; this is not a runnable input path. The Q.E. output records remain byte-identical evidence.

The saved source/analysis code is made available to examine the study. The default verification suite never starts expensive calculations or retrains the ML model. Re-running production analysis implementations requires an appropriately configured scientific environment and should be done in a separate working copy.
