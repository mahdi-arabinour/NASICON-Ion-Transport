# Materials-database novelty audit

This directory contains machine-readable and human-readable outputs supporting the bounded candidate novelty audit.

`DATABASE_SUMMARY.csv` is the canonical per-candidate summary. `DATABASE_STATUS.md` defines which providers completed successfully and which results are admissible as negative evidence.

Authenticated Materials Project outputs are included from the completed audit; reproducing that live query requires the reproducer's own `MP_API_KEY`. No API key is stored in this repository.

The audit distinguishes completed searches from provider/query errors. Only a completed no-hit search is treated as a database non-hit. Database absence is never interpreted as proof that a composition has never been reported.

Empty provider-specific hit/neighbor tables are omitted from the released snapshot when they contain no records; `candidate_summary.csv` and `DATABASE_SUMMARY.csv` retain the authoritative no-hit status. Re-running a query may regenerate those empty tables.
