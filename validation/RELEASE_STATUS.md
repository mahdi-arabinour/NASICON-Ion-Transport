# Scientific scope and release requirements

## Verified repository contents

The primary literature ledger contains 122 records aggregated into 107 nominal-composition ML targets. The total-conductivity and 25 °C cohorts are derived tables, not alternate primary ledgers. The 38,325-formula screening contains 38,291 training-unseen formulas, ten investigator-selected chemistries, and five atomistic finalists. The archive contains 100 structural orderings, 45 original ASE MD trajectories and four accepted Quantum ESPRESSO finalist relaxations; F4 did not converge.

Offline checksum, source-identity, numerical-summary and figure-replay tests can be run from the root with `sh reproduce.sh preflight` and `sh reproduce.sh supplementary`. They do not reproduce full ML training, CHGNet relaxation, MD dynamics or QE calculation trajectories.

## Scientific and release limitations

- The six-row historical source follow-up is now documented as **three direct text-located measurements** (RAW_0252, RAW_0275, RAW_0276) and **three primary-figure curve-consistent Ca points without exact pointwise source-coordinate reproduction** (RAW_0300, RAW_0301, RAW_0302). See `validation/source_locator_followup.csv` and `data/literature/verified_numeric_locator_evidence.csv`. RAW_0252 and RAW_0275 have historical numerical temperature labels (23.0 and 25.0 C) not explicitly stated as such by the corresponding source text; the original endpoint and cohort flags are preserved. All author A1 labels remain unchanged, and no digitization of the Lu curves is asserted.
- The 45 ASE `.traj` files are included with original source SHA-256 evidence; some event-level matching intermediates and separate archive containers are not. These containers are not required merely to read the extracted trajectory frames.
- Ten source-identical third-party pseudopotential binaries are included in `dft/frozen_inputs/pseudopotentials/` and checked against their archived SHA-256 and catalog MD5 digests. Independent QE reruns still require an appropriate QE environment; third-party attribution and original licenses apply.
- The bounded Materials Project candidate lookup cannot establish thermodynamic phase stability or global chemical novelty.
- The release maintainer reports approval from all four listed authors and the relevant institution for public deposit of the assembled package. No general reuse license for author-owned materials or public accession is declared. Third-party redistribution requirements and source-privacy obligations remain separately applicable.

Computational screening ranks and finite-time transport estimates should not be interpreted as measured ceramic total conductivity, a new migration-barrier calculation or phase-stability certification.
