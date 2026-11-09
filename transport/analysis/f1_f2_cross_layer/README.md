# Matched In/Ga geometry and three-seed transport: read-only analysis

This is an evidence-level cross-check of the selected F1 (In) and F2 (Ga) chemistries. It does not create a new candidate ranking, conduct a relaxation or MD simulation, estimate ceramic conductivity, or infer site preference or a migration mechanism.

Run from the repository root:

    python3 transport/analysis/f1_f2_cross_layer/analyze.py --verify

To regenerate the three small result tables (CPU only):

    python3 transport/analysis/f1_f2_cross_layer/analyze.py

## Frozen inputs and authoritative roles

- `structures/explicit_100/cif/`: 10 starting orderings per chemistry. All 10 F1/F2 pairs are identical after relabeling the single In/Ga framework-M dopant. They retain 409 atoms, the same starting cell and identical non-dopant positions.
- `chgnet/static/results/relaxation_summary.csv`: the original 100-relaxation manifest with input hashes, status and relaxed CIF paths. All 20 F1/F2 orderings were `CONVERGED_QC_PASS`.
- `structures/explicit_100/chgnet_relaxed/cif/`: the 20 archived *CHGNet-relaxed* CIFs. No new relaxations are performed. Relative CHGNet energies are compared only within a formula.
- `validation/scientific_checks/structural_strengthening/authoritative_qe_cifs/`: the accepted original `F1_QE_final_authoritative.cif` and `F2_QE_final_authoritative.cif` for ORD04 only. These are not additional DFT orderings.
- `transport/results/replicate_md_45_run_combined.csv`, `replicate_md_3seed_condition_stats.csv`: stored frozen 800 K tracer-D estimates for the original ORD04 cell and three different velocity seeds per chemistry.
- `raw_md/trajectories/`: six relevant original 800 K `.traj` files are present and SHA-256 hashed in the small run-level output. Their frames are **not** independently reanalyzed by this script.

## Methods and limitations

The script uses `gemmi` and `scipy` to select each dopant's six nearest periodic oxygen images in the archived CIF, compute their mean distance and normalized Baur bond-distance dispersion, and take the convex-hull volume of the six oxygen centers. **The six-nearest-O shell is a geometric definition, not a universal claim that every dopant is octahedrally coordinated.** Under the original 2.65 Å M–O QC cutoff, three of the ten CHGNet Ga configurations have only five oxygen neighbors, while all ten In configurations have six. In those three Ga cases the sixth oxygen lies beyond 2.65 Å (2.71–2.74 Å). The two accepted ORD04 QE structures each have six-nearest-O data reported independently in the manuscript.

The Ga shell has (a) a shorter six-nearest-O mean distance, (b) greater six-bond Baur dispersion and (c) a smaller six-neighbor geometric hull in each of the ten initially matched CHGNet-relaxed pairs. These observations are conditional on the parent framework and ten finite occupational orderings, not configurationally converged or DFT-validated beyond ORD04.

At 800 K, the original seed-20260810 Na tracer D favors F2, whereas the simple arithmetic mean of the three archived velocity-seed D values favors F1. Between-seed variation is large, and the three seeds share one structural ordering per formula. This is **not** statistical proof of a chemistry effect, migration-barrier difference or quantitative experimental total-conductivity ranking.

## Outputs

- `results/paired_CHGNet_orderings.csv`: ten matched pairs, original CIF references and checksums, mean O-shell distance, Baur index, six-O volume, cutoff coordination and paired differences.
- `results/800K_MD_three_seeds.csv`: six archived per-seed D and fitting fields, with source raw-trajectory paths and SHA-256 hashes.
- `results/F1_F2_cross_layer_summary.csv`: publication-scale summary of the ten CHGNet orderings, two accepted ORD04 QE geometries, original seed and three-seed MD values.

The `--verify` option checks that regenerating the three CSVs from frozen inputs yields identical bytes. It does not certify force-field transferability, transport convergence or the external literature novelty of the comparison.
