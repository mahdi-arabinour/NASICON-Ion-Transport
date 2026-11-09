# Database audit status

Audit date: 2026-08-09.

This repository reports a bounded novelty audit. A database non-hit means that no exact candidate composition was identified by the completed query protocol; it is not proof of absolute absence from the scientific record.

## Completed searches used as evidence

- **Materials Project** — authenticated search completed for all ten candidates; no exact formula hits and no structural matches were identified under the implemented matching protocol.
- **JARVIS OPTIMADE** — completed; no exact candidate composition hits were returned.
- **Materials Project OPTIMADE** — completed as an independent public-endpoint check.
- **NOMAD** — native query path validated with positive controls and completed for all ten candidates; no exact candidate composition hits were identified.
- **AFLOW** — public query path passed a generic positive control and completed for all ten candidates; no exact candidate composition hits were identified.
- **Crystallography Open Database (COD)** — query path validated with positive controls and completed for all ten candidates; no exact candidate composition hits were identified.

COD positive controls recovered 38 exact Al2O3 compositions from 58 Al-O system records. The NASICON control query recovered 13 Na-Zr-Si-P-O system records, demonstrating retrieval in the relevant chemical system.

## Unresolved provider

- **OQMD** — not used as negative evidence because intermittent HTTP 502 server errors prevented a consistent candidate-wide audit. Successful and failed endpoint checks were both observed, so no candidate-wide OQMD non-hit claim is made.

The machine-readable per-candidate status is in `DATABASE_SUMMARY.csv`. Provider-specific raw query metadata and result tables are retained in their respective subdirectories.
