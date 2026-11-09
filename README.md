# NASICON: source-aware conductivity screening and atomistic analysis

This repository contains the numerical data, analysis code, atomic structures, processed molecular-dynamics results, Quantum ESPRESSO evidence and figures supporting the accompanying NASICON research manuscript. The ML-guided composition shortlist is an **exploratory prioritization result**, not a set of experimentally validated high-conductivity electrolytes.

## Data sources and derived datasets

| Material | Canonical location | Scope |
|---|---|---|
| Literature measurements | `data/literature/source_references.csv` | **One primary observation ledger:** 122 source-reviewed conductivity records |
| Publication attribution | `data/literature/source_attribution_crosswalk.csv` | Reconciles the original source DOIs with model-grouping DOIs; does not replace the measurements |
| Main model targets | `data/curated/analysis_dataset.csv` | 107 nominal compositions, aggregated from the 122 observations; conductivity endpoints are mixed |
| Endpoint/temperature sensitivity | `data/curated/total_conductivity/` | 66 total-conductivity observations / 58 target compositions; exactly-25 °C subset: 54 observations / 49 targets; independent exactly-25 °C all-endpoint cohort: 104 observations / 92 targets |
| ML outputs | `ml/results/` | Grouped nested validation, 38,325-formula prediction evidence, cohort sensitivity and candidate ranks |
| Screening | `screening/composition_space/`, `screening/predictions/`, `screening/selected_10/` | 38,325 charge-balanced formulas, 38,291 training-unseen; ten deliberately selected from eligible top 100 |
| Structures | `structures/explicit_100/`, `structures/finalists_5/` | Ten occupational orderings per studied chemistry; five finalists |
| Dynamics | `transport/` (GitHub); `raw_md/trajectories/` (companion Zenodo archive) | **45 original ASE `.traj` files**: F1–F5 × 600/800/1000 K × three velocity seeds; associated finite-time transport analyses |
| Quantum ESPRESSO | `dft/qe_evidence/` | Accepted structural relaxations for F1, F2, F3 and F5; F4 did not converge |
| Manuscript artwork | `figures/` | Ten main and 44 supplementary PNGs, including data-replayable Figures S18 and S31 |

**Corrected direct-source citation:** `NASICON_RAW_0252` (Na3Sc2(PO4)3, 9.2e-05 S/cm) is directly sourced from He et al., *Advanced Energy Materials* (2025), DOI `10.1002/aenm.202403877` (Results section 2.4, Figure 5e). Its 1981 `doi` field is preserved strictly as a historical ledger/model grouping label, **not** the publication to cite for this point. See `data/literature/verified_direct_source_amendments.csv` and `data/literature/SOURCE_ATTRIBUTION_GUIDE.md`. The 2025 source reports EIS **total conductivity at room temperature**; the archived 23 C and generic endpoint/classification remain frozen, so the original restricted-cohort results are **not recomputed or relabeled**.

**Historical source-locator follow-up completed at the source-identification level:** the 2021 publisher abstract supplies direct numeric points for `NASICON_RAW_0275/0276`. The 2019 Lu Figure 3a identifies the three `NASICON_RAW_0300/0301/0302` Ca curves; their archived values are graph-consistent **approximations, not independently reproduced exact printed source values**. Although the Lu figure labels total conductivity, the original generic endpoint flags, total-cohort exclusions and all saved model outputs remain frozen. See `data/literature/verified_numeric_locator_evidence.csv` and `validation/SOURCE_LOCATOR_EVIDENCE.md`.

The 58-, 49- and 92-target files are **derived analytical cohorts, not additional primary literature datasets**. Grouped ML R² values evaluate held-out performance under specified source/group partitions; they do not demonstrate prospective total-conductivity accuracy on new experimental specimens. The F1/F2 matched In/Ga structures quantify selected-model oxygen-shell geometry; no dopant-site preference or transport mechanism is established.

## Repository organization

- `data/` — primary literature ledger, DOI attribution and aggregated target tables
- `ml/` — modeling implementations, validation folds, out-of-fold predictions and source-aware sensitivity analyses
- `screening/` — formula universe, screened predictions, ten selected compositions and bounded prior-art context
- `structures/` — input/relaxed orderings, occupational maps, structural QC, five finalists
- `chgnet/` — static CHGNet relaxation and stored MD campaigns
- `raw_md/` — original ASE trajectories and provenance manifests, distributed separately through the companion Zenodo archive
- `transport/` — tracer diffusion, seed/window tests, Na-participation, force checks and framework analyses
- `dft/` — path-normalized QE inputs, unmodified outputs, calculation index and validation tools
- `figures/` — manuscript-facing images
- `validation/` — reproducibility checks, manuscript figure provenance and supplementary table checks
- `tests/` — offline integrity/unit tests

## Original MD trajectories (companion Zenodo archive)

The 45 original ASE trajectories and four provenance/documentation files are packaged separately in `NASICON_MD_45_TRAJECTORIES_ZENODO.zip`. A Zenodo DOI will be added after the deposit is approved and published.

Download the archive and extract it from the GitHub repository root:

```sh
unzip -q /path/to/NASICON_MD_45_TRAJECTORIES_ZENODO.zip -d .
```

This restores `raw_md/`. The complete repository preflight requires these files and will not pass on the GitHub-only distribution. The archived scientific results remain unchanged.

## Offline verification (no simulations or model fitting)

From the repository root:

```sh
sh reproduce.sh preflight
sh reproduce.sh supplementary
python3 -B validation/verify_total_conductivity.py
python3 -B transport/analysis/f1_f2_cross_layer/analyze.py --verify
```

`preflight` checks source/target counts, identity joins, MD file SHA-256 values, the complete file inventory and other frozen numerical invariants. `supplementary` reconciles SI Tables S25/S28 and regenerates Figures S18/S31 (requires the numerical/plot packages in `requirements.txt`). The latter two commands verify the total-conductivity cohorts and F1/F2 source-linked comparison. None runs CHGNet relaxation, molecular dynamics, DFT, NEB or new measurements.

Further analysis entrypoints and their limits are listed in `validation/REPRODUCIBILITY_COMMANDS.md`. Source references, methods and algorithmic artifacts remain in the repository for peer review.

## Interpretation and availability

- The main 107-target ML response mixes literature-reported conductivity components and processing conditions. The 58-target total-conductivity publication-grouped R² is approximately 0.050 (U2017) or 0.048 (U2019): this does **not** establish quantitative transfer to new publications.
- The 20 ps production trajectories yield finite-time Na tracer-displacement statistics, not measured pellet conductivity or converged long-time mobility. Three velocity seeds do not sample independent occupational arrangements.
- The matched F1/F2 In/Ga comparison retains all ten CHGNet orderings and one accepted DFT model per composition. Ga's local-shell contraction and distortion do not demonstrate a dopant-wide or experimentally verified effect.
- Figure S18 reports only a documented Materials Project database search, **not** a competing-phase convex hull or phase stability.
- The ten source-identical SSSP PBE pseudopotential files are included in `dft/frozen_inputs/pseudopotentials/`; their SHA-256 and catalog MD5 hashes are verified. Repeating the QE calculations still requires the documented software and settings. Third-party licenses and public-release limits are in `LICENSES.md`.

This package has not been publicly deposited, and redistribution/author approvals and some pointwise source-locator details remain to be finalized. See `LICENSES.md` and `validation/RELEASE_STATUS.md`. A passing static verification is not an experimental validation or public-release authorization.
