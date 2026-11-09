# Comprehensive novelty and prior-art analysis

Search cutoff: 2026-08-08.

This analysis evaluates novelty using multiple evidence layers rather than exact-formula absence alone. It distinguishes scientific publication novelty, database novelty, patent prior art, quantitative compositional proximity, mechanistic novelty, and workflow novelty.

## Principal conclusions

1. No exact-formula web-indexed publication hit was identified for any of the ten selected compositions in the bounded search.
2. Exact-formula absence is not treated as proof of global novelty.
3. Several design elements are established prior art: Ga/In/Y/Ca/Sr/Zn substitution, Hf framework substitution, and Si-rich Na/P compensation.
4. A broad NASICON patent family explicitly enumerates Zn as a divalent Zr-site dopant, Ga and Y as trivalent dopants, and Hf as a tetravalent dopant. Patent overlap therefore weakens any claim based only on dopant identity.
5. The Zn-Hf candidate remains mechanistically valuable because it tests framework transferability of a highly conductive published Zn-Zr/Si-rich composition.
6. The Ga and In candidates test dilute trivalent substitution in an established high-Si/high-Na regime and provide a chemically coherent size-trend comparison.
7. The Zn0.15-Zr and Hf-Ca candidates are best treated as close-control/optimization candidates rather than broad new-chemistry claims.
8. ML-guided NASICON discovery itself is established in the literature. The defensible workflow contribution is the combination of source-audited experimental data, leakage-resistant grouped validation, uncertainty/domain analysis, prospective explicit-ordering screening, and subsequent atomistic validation.

## Database coverage and credential-dependent checks

Public web-indexed searches were performed for exact formulas and close analogues, alongside literature and patent searches. Public database coverage is documented for Materials Project, OQMD, JARVIS, AFLOW, and NOMAD, with OPTIMADE used where supported. This repository does not claim authenticated database absence until the exact-query scripts are run against those services.

Database checks are reported with explicit execution status; credentials are never stored in the repository.

## Interpretation policy

Use wording such as:

> No exact-formula hit was identified in the bounded literature/web-index search through 2026-08-08.

Do not write:

> This material has never been reported.

The latter cannot be established from bounded indexing alone.

## Candidate disposition

No candidate is excluded on novelty grounds alone at this stage. All retained candidates receive the same structural-relaxation treatment. Novelty and mechanistic value are then combined with structural quality, model evidence, applicability domain, and chemical diversity when selecting candidates for more expensive first-principles calculations.

## Live database completion

Live-service-dependent database checks are separated from the completed literature, patent, and composition analyses. Running `bash scripts/run_novelty_database_audit.sh` refreshes the public database observations available through the repository scripts.

A provider error or an unrun database is never interpreted as a novelty non-hit.
